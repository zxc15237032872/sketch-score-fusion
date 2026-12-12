"""Checks against author code and the original SGIN training objective."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace

from PIL import Image
import torch
from torch.nn import functional as F

import train_two_pass_grounded as T
from grounded_two_pass_framework import DummyTokenizer
from pass1_grounding import GroundingRecord
from query_bridges import (QFormerGraphFeedback, QFormerVisualPrompt,
                           build_qformer, original_sgin_objective)
from sgin_qwen_framework import SGINQwenCollaborativeFramework
from test_research_pipeline import CausalVLM, ChatBuilder
from test_sgin_qwen import SmallSGIN
from feedback_diagnostics import sgin_state_digest

torch.set_num_threads(1)


class QFormerPipelineTests(unittest.TestCase):
    def test_frozen_eval_policy_survives_mode_transitions(self):
        model = self.model(freeze_sgin=True, sgin_frozen_eval=True)
        model.sgin.dropout = torch.nn.Dropout(.3)
        for _ in range(2):
            model.eval(); model.train()
            self.assertTrue(model.training)
            self.assertFalse(model.sgin.training)
            self.assertFalse(model.sgin.dropout.training)
            self.assertTrue(model.feedback.training)
            self.assertTrue(model.soft_prompt_adapter.training)
            self.assertFalse(model.initial_sgin.training)
        original = self.model(freeze_sgin=True).train()
        self.assertTrue(original.sgin.training)
        self.assertFalse(original.sgin.bn.training)

    def test_counterfactual_cache_replays_and_keeps_graph_and_weights_fixed(self):
        from semantic_counterfactuals import run_counterfactuals, align_bag
        model = self.model(freeze_sgin=True).eval()
        torch.nn.init.normal_(model.feedback.output_projection.weight, std=.02)
        samples = [{'image_name': f'image{i}.png', 'image_key': f'image{i}',
                    'gt_scores': torch.tensor([2., 3., 4., 3., 2.]), 'gt_total_score': torch.tensor(82. + i),
                    'tag_rows': [{'dimension': 'structure', 'tag': f'tag{j}', 'prompt': 'question',
                                  'target_text': 'answer', 'has_defect': float(j % 2)} for j in range(3)]}
                   for i in range(2)]
        class Batches(list):
            pass
        batches = Batches(T.collate_two_pass_images([s]) for s in samples)
        batches.dataset = SimpleNamespace(samples=samples)
        records = {f'image{i}': GroundingRecord(text='summary', regions=()) for i in range(2)}
        cache = []
        T.evaluate_epoch(model, batches, records, {}, torch.device('cpu'), 2, 0, 0, 2,
                         diagnostic_cache=cache)
        reordered = {**cache[1], 'tag_names': cache[1]['tag_names'][::-1],
                     'tag_features': cache[1]['tag_features'].flip(0)}
        torch.testing.assert_close(align_bag(reordered, cache[0]['tag_names']), cache[1]['tag_features'])
        cache[1] = reordered
        digest = sgin_state_digest(model)
        summary, rows = run_counterfactuals(model, cache, torch.device('cpu'))
        self.assertEqual(len(rows), 8)
        self.assertTrue(summary['matched_replay_verified'])
        self.assertEqual(sgin_state_digest(model), digest)
        self.assertTrue(all(d['image_key'] != d['donor_image_key'] for d in summary['donors']))
        # A zero feedback projection makes every language intervention equivalent.
        with torch.no_grad():
            model.feedback.output_projection.weight.zero_()
        for item in cache:
            output = model.predict_image_outputs(item['graph_nodes'][None],
                                                {'score_nodes': item['graph_nodes'][None]})
            item['matched_total'] = float(output['total'][0])
            item['matched_ordinal'] = output['ordinal_attributes'][0].tolist()
        _, neutral = run_counterfactuals(model, cache, torch.device('cpu'))
        for i in range(2):
            self.assertEqual(len({r['total_pred'] for r in neutral if r['image_key'] == f'image{i}'}), 1)

    def test_frozen_sgin_full_qformer_replay_updates_only_interaction(self):
        model = self.model(freeze_sgin=True)
        torch.nn.init.normal_(model.feedback.output_projection.weight, std=.02)
        sample = {'image_name': 'image0.png', 'image_key': 'image0',
                  'gt_scores': torch.tensor([2., 3., 4., 3., 2.]), 'gt_total_score': torch.tensor(82.),
                  'tag_rows': [{'dimension': 'structure', 'tag': 'tag0', 'prompt': 'question',
                                'target_text': 'answer', 'has_defect': 1.}]}
        digest = sgin_state_digest(model)
        before = model.feedback.output_projection.weight.detach().clone()
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.001)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
        stats, steps = T.train_epoch(model, [T.collate_two_pass_images([sample])],
            {'image0': GroundingRecord(text='summary', regions=())}, {}, optimizer, scheduler,
            torch.device('cpu'), 2, 0, 1, {'tag0': 1.}, 'replay', 67, verify_replay=True)
        self.assertEqual(steps, 1)
        self.assertEqual(sgin_state_digest(model), digest)
        self.assertTrue(all(p.grad is None for p in model.sgin.parameters()))
        self.assertFalse(torch.equal(before, model.feedback.output_projection.weight))

    def setUp(self):
        torch.manual_seed(83)
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for i in range(2):
            Image.new('L', (25, 25), color=35 + i * 70).save(self.root / f'image{i}.png')

    def model(self, **options):
        return SGINQwenCollaborativeFramework(
            sgin_model=SmallSGIN(), image_dir=self.root, vlm_model=CausalVLM(),
            tokenizer=DummyTokenizer(), d_sgin=8, d_vl=12, d_f4=16,
            num_prefix_tokens=2, adapter_hidden_dim=16, mil_attention_dim=8,
            set_hidden_dim=16, set_num_heads=4, set_num_inds=4,
            interaction_mode='qformer', qformer_hidden_dim=32, qformer_layers=4,
            qformer_heads=4, qformer_dropout=.1,
            pass2_text_batch_builder=ChatBuilder(), **options)

    def test_complete_upstream_source_changed_only_import_locations(self):
        root = Path(__file__).parent / 'third_party/lavis_qformer'
        manifest = json.loads((root / 'UPSTREAM.json').read_text())
        for name, entry in manifest['files'].items():
            self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(), entry['local_sha256'])
        local = (root / 'Qformer.py').read_bytes()
        adapted = (b'from transformers.modeling_utils import PreTrainedModel\n'
                   b'from transformers.pytorch_utils import (\n')
        original = local.replace(adapted, b'from transformers.modeling_utils import (\n    PreTrainedModel,\n')
        self.assertEqual(hashlib.sha256(original).hexdigest(), manifest['files']['Qformer.py']['upstream_sha256'])
        model = build_qformer(hidden_dim=32, heads=4)
        self.assertEqual(len(model.encoder.layer), 12)
        self.assertEqual(sum(layer.has_cross_attention for layer in model.encoder.layer), 6)
        self.assertTrue(all(hasattr(layer, 'intermediate_query') and hasattr(layer, 'output_query')
                            for layer in model.encoder.layer))

    def test_loss_matches_actual_first_point_function_and_its_gradients(self):
        path = Path(__file__).parent / 'SGIN/train_eval.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'cumulative_link_loss')
        namespace = {'torch': torch, 'F': F}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), namespace)
        logits = torch.randn(3, 5, 4, requires_grad=True)
        totals = torch.tensor([72.1, 83.2, 95.3], requires_grad=True)
        targets = torch.tensor([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1], [2, 3, 4, 5, 1]])
        gt_total = torch.tensor([75., 80., 90.])
        actual, _, _ = original_sgin_objective(logits, totals, targets, gt_total)
        expected = sum(namespace['cumulative_link_loss'](logits[:, i], targets[:, i] - 1)
                       for i in range(5)) + .02 * F.mse_loss(totals, gt_total)
        torch.testing.assert_close(actual, expected)
        actual_grad = torch.autograd.grad(actual, (logits, totals), retain_graph=True)
        expected_grad = torch.autograd.grad(expected, (logits, totals))
        for left, right in zip(actual_grad, expected_grad):
            torch.testing.assert_close(left, right)

    def test_graph_queries_are_permutation_invariant_and_image_isolated(self):
        model = QFormerGraphFeedback(8, 12, hidden_dim=32, layers=4, heads=4, dropout=0.).eval()
        torch.nn.init.normal_(model.output_projection.weight, std=.03)
        features, nodes = torch.randn(8, 12), torch.randn(2, 6, 8)
        indices = torch.tensor([0, 1, 1, 0, 1, 1, 0, 1])
        output, delta, weights = model(features, indices, nodes)
        permutation = torch.tensor([7, 2, 3, 5, 0, 1, 6, 4])
        reordered, _, changed_weights = model(features[permutation], indices[permutation], nodes)
        torch.testing.assert_close(output, reordered, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(weights[permutation], changed_weights, atol=1e-6, rtol=1e-5)
        tampered = features.clone()
        tampered[indices == 1] += torch.randn_like(tampered[indices == 1]) * 100
        independent, _, _ = model(tampered, indices, nodes)
        torch.testing.assert_close(output[0], independent[0])
        for i in range(2):
            torch.testing.assert_close(weights[indices == i].sum(0), torch.ones(6))
        scale = nodes.square().mean(-1, keepdim=True).add(1e-6).sqrt()
        self.assertTrue((delta.abs() <= .1 * scale + 1e-6).all())

    def test_visual_queries_read_patches_graph_scores_and_tag_condition(self):
        bridge = QFormerVisualPrompt(8, 12, 3, hidden_dim=32, layers=4, heads=4, dropout=0.)
        condition = torch.randn(2, 8, requires_grad=True)
        scores = torch.randn(2, 5, requires_grad=True)
        graph = torch.randn(2, 6, 8, requires_grad=True)
        patches = torch.randn(2, 49, 8, requires_grad=True)
        output = bridge(condition, scores, graph_nodes=graph, patch_features=patches)
        self.assertEqual(tuple(output.shape), (2, 3, 12))
        (output * torch.randn_like(output)).sum().backward()
        for tensor in (condition, scores, graph, patches):
            self.assertGreater(tensor.grad.abs().sum().item(), 0.)
        for layer in bridge.qformer.encoder.layer:
            self.assertIsNotNone(layer.intermediate_query.dense.weight.grad)

    def test_qformer_keeps_initial_score_and_answers_out_of_inference(self):
        model = self.model().eval()
        evidence = model.prepare_sgin_evidence(['image0.png'], torch.device('cpu'))
        inputs = dict(T1_text=['summary'], tag_query=['tag'], secondary_prompt=['question'],
                      sgin_f4=evidence['f4'], graph_nodes=evidence['graph_nodes'],
                      sgin_scores=evidence['sgin_scores'])
        for target in (['original answer'], ['different longer reference'], None):
            output = model.forward_pass2(**inputs, target_text=target)
            nodes, _ = model.aggregate_tag_features(output.tag_feature, torch.zeros(1, dtype=torch.long),
                                                      1, score_evidence=evidence)
            _, total = model.predict_image_scores(nodes, evidence)
            torch.testing.assert_close(total, evidence['base_total'])
        torch.nn.init.normal_(model.feedback.output_projection.weight, std=.03)
        results = []
        for target in (['original answer'], ['different reference'], None):
            feature = model.forward_pass2(**inputs, target_text=target).tag_feature
            nodes, _ = model.aggregate_tag_features(feature, torch.zeros(1, dtype=torch.long),
                                                     1, score_evidence=evidence)
            results.append(model.predict_image_scores(nodes, evidence)[1])
        torch.testing.assert_close(results[0], results[1])
        torch.testing.assert_close(results[0], results[2])

    def test_joint_replay_updates_both_official_bridges_and_native_score_head(self):
        model = self.model()
        torch.nn.init.normal_(model.feedback.output_projection.weight, std=.02)
        samples = [{"image_name": f'image{i}.png', "image_key": f'image{i}',
                    "gt_scores": torch.tensor([2., 3., 4., 3., 2.]), "gt_total_score": torch.tensor(82. + i),
                    "tag_rows": [{"dimension": "结构", "tag": f'tag{j}', "prompt": 'question' * (j + 1),
                                  "target_text": 'answer' * (j + 1), "has_defect": float(j % 2)}
                                 for j in range(3)]} for i in range(2)]
        batches = [T.collate_two_pass_images([s]) for s in samples]
        records = {f'image{i}': GroundingRecord(text='summary', regions=()) for i in range(2)}
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=.001)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
        losses, steps = T.train_epoch(model, batches, records, {}, optimizer, scheduler,
                                      torch.device('cpu'), 1, 2, 1,
                                      {f'tag{i}': 1. for i in range(3)}, 'replay', 0, verify_replay=True)
        self.assertEqual(steps, 2)
        self.assertTrue(torch.isfinite(torch.tensor(losses['loss_total'])))
        for parameter in (model.sgin.total_head.weight, model.sgin.backbone.weight,
                          model.feedback.qformer.encoder.layer[0].crossattention.self.key.weight,
                          model.soft_prompt_adapter.qformer.encoder.layer[0].crossattention.self.key.weight):
            self.assertIsNotNone(parameter.grad)
            self.assertGreater(parameter.grad.abs().sum().item(), 0)

    def test_validation_reports_matched_baselines_and_image_records(self):
        model = self.model().eval()
        samples = [{"image_name": f'image{i}.png', "image_key": f'image{i}',
                    "gt_scores": torch.tensor([2., 3., 4., 3., 2.]), "gt_total_score": torch.tensor(82. + i),
                    "tag_rows": [{"dimension": "结构", "tag": f'tag{j}', "prompt": 'question',
                                  "target_text": 'answer', "has_defect": float(j % 2)}
                                 for j in range(3)]} for i in range(2)]
        class Batches(list):
            pass
        batches = Batches(T.collate_two_pass_images([s]) for s in samples)
        batches.dataset = SimpleNamespace(samples=samples)
        records = {f'image{i}': GroundingRecord(text='summary', regions=()) for i in range(2)}
        scores = []
        metrics, texts = T.evaluate_epoch(model, batches, records, {}, torch.device('cpu'),
                                           2, 0, 0, 2, prediction_records=scores)
        self.assertEqual(len(scores), 2)
        self.assertEqual(metrics['Val_Images'], 2)
        self.assertEqual(metrics['Val_TagRows'], 6)
        self.assertEqual(texts, [])
        self.assertAlmostEqual(metrics['Val_Image_Total_RMSE'], metrics['Val_SGIN_Initial_Total_RMSE'])
        self.assertEqual(metrics['Val_SGIN_RMSE_Improvement'], 0)
        self.assertIn('Val_SGIN_Ordinal_Attr_composition_QWK', metrics)
        from SGIN.tools.metrics_tool import calculate_metrics_attribute
        reference_qwk = [calculate_metrics_attribute(
            [row['attributes_ordinal'][i] for row in scores],
            [row['attributes_gt'][i] for row in scores])['QWK'] for i in range(5)]
        self.assertAlmostEqual(metrics['Val_Avg_Attr_QWK'], sum(reference_qwk) / 5)
        for record in scores:
            self.assertEqual(record['score_source'], 'sgin.attr_heads+sgin.total_head')
            self.assertAlmostEqual(record['total_pred'], record['initial_sgin_total'])


if __name__ == '__main__':
    unittest.main()
