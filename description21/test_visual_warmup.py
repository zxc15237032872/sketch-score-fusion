"""CPU checks for the real visual modules, gradient connection and preserved heads."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from checkpoint_selection import ATTRIBUTES
from feedback_diagnostics import module_state_digest
from followup_variants import frozen_graph_complement_digest, graph_only_gradient_metrics
from visual_warmup import SGINTagWarmup, build_query_cache, tag_query, tag_to_graph_gradient_audit


class TinySGIN(nn.Module):
    def __init__(self):
        super().__init__()
        self.attr_names = list(ATTRIBUTES)
        self.backbone = nn.Sequential(nn.Conv2d(1, 4, 1), nn.BatchNorm2d(4), nn.AdaptiveAvgPool2d(7))
        self.projection = nn.Linear(4, 8)
        self.dropout = nn.Dropout(.3)
        self.aag = nn.Sequential(nn.Linear(8, 8), nn.Tanh(), nn.Linear(8, 8))
        self.attr_heads = nn.ModuleDict({n: nn.Linear(8, 4) for n in self.attr_names})
        self.total_head = nn.Linear(8, 1)

    def encode_image(self, images):
        f4 = self.backbone(images)
        seed = self.dropout(self.projection(f4.mean((2, 3))))
        return f4, self.aag(seed[:, None].expand(-1, 6, -1))

    def score_nodes(self, nodes):
        return self.total_head(nodes[:, 0]), {n: self.attr_heads[n](nodes[:, i + 1])
                                              for i, n in enumerate(self.attr_names)}


class VisualWarmupTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.cache = {'catalog': [('构图', str(i)) for i in range(25)],
                      'embeddings': torch.randn(25, 3, 6), 'attention_mask': torch.ones(25, 3, dtype=torch.long)}
        self.model = SGINTagWarmup(TinySGIN(), self.cache, d_sgin=8, d_f4=4, heads=2, attention_dim=4)
        self.image = torch.randn(1, 1, 16, 16)

    def test_native_heads_and_original_forward_are_preserved(self):
        self.model.eval()
        output = self.model(self.image)
        _, nodes = self.model.sgin.encode_image(self.image)
        total, attrs = self.model.sgin.score_nodes(nodes)
        expected = torch.stack([attrs[n] for n in ATTRIBUTES], 1)
        torch.testing.assert_close(output['total'], total.reshape(-1), rtol=0, atol=0)
        torch.testing.assert_close(output['attribute_logits'], expected, rtol=0, atol=0)
        self.assertEqual(output['attribute_logits'].shape, (1, 5, 4))
        self.assertEqual(output['tag_logits'].shape, (25,))

    def test_tag_bce_alone_updates_graph_and_preserves_frozen_complement(self):
        frozen = frozen_graph_complement_digest(self.model)
        graph = module_state_digest(self.model.sgin.aag)
        output = self.model(self.image)
        target = torch.arange(25).remainder(2).float()
        bce = F.binary_cross_entropy_with_logits(output['tag_logits'], target)
        proof = tag_to_graph_gradient_audit(self.model, bce)
        self.assertGreater(proof['tag_only_sgin_graph_gradient_norm'], 0)
        bce.backward()
        graph_only_gradient_metrics(self.model)
        self.assertIsNotNone(self.model.evidence_router.gate[-1].weight.grad)
        self.assertIsNotNone(self.model.tag_defect_head[-1].weight.grad)
        optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=1e-3)
        optimizer.step()
        self.assertEqual(frozen_graph_complement_digest(self.model), frozen)
        self.assertNotEqual(module_state_digest(self.model.sgin.aag), graph)

    def test_bn_stats_fixed_but_training_dropout_retained(self):
        self.model.train()
        self.assertFalse(self.model.sgin.backbone[1].training)
        self.assertTrue(self.model.sgin.dropout.training)
        frozen = frozen_graph_complement_digest(self.model)
        self.model(self.image)
        self.assertEqual(frozen_graph_complement_digest(self.model), frozen)

    def test_no_language_model_parameters_and_queries_are_fixed(self):
        self.assertFalse(any('vlm' in n or 'lora' in n or 'feedback' in n for n, _ in self.model.named_parameters()))
        self.assertFalse(self.model.query_embeddings.requires_grad)
        self.assertEqual(list(self.model.forward.__annotations__), [])

    def test_tag_order_only_permutes_classification_outputs(self):
        self.model.eval()
        original = self.model(self.image)
        permutation = torch.randperm(25)
        self.model.query_embeddings.copy_(self.model.query_embeddings[permutation])
        self.model.query_attention_mask.copy_(self.model.query_attention_mask[permutation])
        changed = self.model(self.image)
        torch.testing.assert_close(changed['tag_logits'], original['tag_logits'][permutation])
        torch.testing.assert_close(changed['total'], original['total'], rtol=0, atol=0)

    def test_all_native_parameters_outside_aag_are_frozen(self):
        for name, parameter in self.model.sgin.named_parameters():
            self.assertEqual(parameter.requires_grad, name.startswith('aag.'))

    def test_static_query_cache_reads_selected_word_rows_without_language_model(self):
        from safetensors.torch import save_file
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            table = torch.randn(9, 6)
            save_file({'model.embed_tokens.weight': table}, directory / 'part.safetensors')
            (directory / 'model.safetensors.index.json').write_text(json.dumps(
                {'weight_map': {'model.embed_tokens.weight': 'part.safetensors'}}))
            ids = torch.tensor([[0, 2, 1], [2, 3, 4]])
            class Tokenizer:
                def __call__(self, *args, **kwargs):
                    return {'input_ids': ids, 'attention_mask': torch.tensor([[0, 1, 1], [1, 1, 1]])}
            with patch('transformers.AutoTokenizer.from_pretrained', return_value=Tokenizer()):
                cache = build_query_cache(directory, [('构图', 'A'), ('结构', 'B')])
            torch.testing.assert_close(cache['embeddings'], table[ids].bfloat16().float(), rtol=0, atol=0)
            self.assertFalse(cache['qwen_transformer_loaded'])
            self.assertEqual(cache['qwen_transformer_forward_calls'], 0)

    def test_query_wording_matches_current_interface(self):
        from train_two_pass_grounded import prepare_tag_microbatch
        plan = {'dimensions': ['构图'], 'tags': ['顶天'], 'prompts': ['unused'],
                'target_texts': ['not an input'], 'image_indices': torch.tensor([0]),
                'has_defects': torch.tensor([1.])}
        evidence = {'pass1_texts': ['unused'], 'f4': torch.zeros(1, 4, 7, 7),
                    'graph_nodes': torch.zeros(1, 6, 8), 'sgin_scores': torch.ones(1, 5)}
        prepared = prepare_tag_microbatch(plan, evidence, 0, 1, torch.device('cpu'), None, False)
        self.assertEqual(tag_query('构图', '顶天'), prepared['tag_query'][0])

    def test_shared_visual_features_match_original_repeated_tag_route(self):
        self.model.eval()
        output = self.model(self.image)
        f4, graph = self.model.sgin.encode_image(self.image)
        f4 = f4.expand(25, -1, -1, -1)
        patches = self.model.patch_projector(f4.flatten(2).transpose(1, 2))
        patches = self.model.patch_context(patches + self.model.patch_position_embeddings)
        routed = self.model.evidence_router(graph.expand(25, -1, -1), patches,
            self.model.query_embeddings, output['attributes'].detach().expand(25, -1),
            self.model.query_attention_mask)
        expected = self.model.tag_defect_head(routed.fused_evidence).squeeze(-1)
        torch.testing.assert_close(output['tag_logits'], expected)


if __name__ == '__main__':
    unittest.main()
