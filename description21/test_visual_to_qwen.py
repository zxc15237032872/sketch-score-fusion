"""CPU checks of stage transfer, native scores and retained Adam moments."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from grounded_two_pass_framework import DummyTokenizer
from sgin_qwen_framework import SGINQwenCollaborativeFramework
from test_visual_warmup import TinySGIN
from test_research_pipeline import CausalVLM, ChatBuilder
from training_protocol import optimizer_parameter_groups
from training_resume import capture_training_state
from types import SimpleNamespace
from visual_warmup import SGINTagWarmup, tag_query
from visual_to_qwen import transfer_visual, migrate_optimizer


class NativeSGIN(TinySGIN):
    def __init__(self):
        super().__init__()
        self.aag = nn.Sequential(nn.Linear(8, 8), nn.Tanh(), nn.Linear(8, 8),
                                 nn.Tanh(), nn.Linear(8, 8), nn.Tanh(), nn.Linear(8, 8))

    def forward(self, image):
        return self.score_nodes(self.encode_image(image)[1])


class VisualToQwenTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1); torch.manual_seed(42)
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        vlm = CausalVLM(); tokenizer = DummyTokenizer()
        catalog = [('构图', str(i)) for i in range(25)]
        tokens = tokenizer([tag_query(*x) for x in catalog], padding=True, return_tensors='pt')
        cache = {'catalog': catalog, 'embeddings': vlm.get_input_embeddings()(tokens['input_ids']).detach(),
                 'attention_mask': tokens['attention_mask']}
        self.visual = SGINTagWarmup(NativeSGIN(), cache, d_sgin=8, d_f4=4, attention_dim=4)
        old = torch.optim.AdamW([
            {'params': [p for n,p in self.visual.named_parameters() if not n.startswith('sgin.')],
             'lr': 8e-5, 'weight_decay': .01},
            {'params': list(self.visual.sgin.aag.parameters()), 'lr': 1e-5, 'weight_decay': 2e-5}])
        for group in old.param_groups:
            for parameter in group['params']:parameter.grad = torch.randn_like(parameter)
        old.step(); old.zero_grad(set_to_none=True)
        scheduler = torch.optim.lr_scheduler.LambdaLR(old, lambda _: 1.)
        self.bundle = {'checkpoint': self.directory, 'epoch': 4,
            'model': {'model_state': copy.deepcopy(self.visual.state_dict()), 'catalog': catalog, 'metrics': {}},
            'trainer': capture_training_state(self.visual, old, scheduler, 4, 268)}
        torch.save(self.bundle['model'], self.directory/'sgin_tag_warmup.pt')
        self.model = SGINQwenCollaborativeFramework(sgin_model=NativeSGIN(), image_dir=self.directory,
            vlm_model=vlm, tokenizer=tokenizer, d_sgin=8, d_vl=12, d_f4=4, num_prefix_tokens=3,
            mil_attention_dim=4, qformer_hidden_dim=32, qformer_layers=2, qformer_heads=4,
            qformer_dropout=0., freeze_sgin=True, pass2_text_batch_builder=ChatBuilder())
        self.tokenizer = tokenizer
        self.patcher = patch('visual_to_qwen.parent_bundle', return_value=self.bundle)
        self.patcher.start(); self.addCleanup(self.patcher.stop)

    def transfer(self):
        return transfer_visual(self.model, self.directory, self.tokenizer)

    @torch.no_grad()
    def test_exact_visual_modules_and_zero_feedback_preserve_native_scores(self):
        report = self.transfer()
        self.assertTrue(report['query_embeddings_equal'])
        self.visual.eval(); self.model.eval()
        image = torch.randn(1,1,16,16)
        original = self.visual(image)
        f4, nodes = self.model.sgin.encode_image(image)
        refined, _, _ = self.model.feedback(torch.randn(25,12), torch.zeros(25,dtype=torch.long), nodes)
        torch.testing.assert_close(refined, nodes, rtol=0, atol=0)
        total, attrs = self.model.sgin.score_nodes(refined)
        torch.testing.assert_close(total.flatten(), original['total'], rtol=0, atol=0)
        torch.testing.assert_close(torch.stack([attrs[n] for n in self.model.sgin.attr_names],1),
                                   original['attribute_logits'], rtol=1e-6, atol=1e-7)
        for key,value in self.visual.sgin.state_dict().items():
            torch.testing.assert_close(value, self.model.initial_sgin.state_dict()[key], rtol=0, atol=0)
        for name in ('patch_projector','patch_context','evidence_router','tag_defect_head'):
            left, right = getattr(self.visual,name).state_dict(), getattr(self.model,name).state_dict()
            for key in left:torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)

    def test_missing_visual_tensor_is_rejected(self):
        del self.bundle['model']['model_state']['tag_defect_head.1.bias']
        with self.assertRaisesRegex(ValueError, 'key mismatch'):self.transfer()

    def test_changed_query_vectors_are_rejected(self):
        self.bundle['model']['model_state']['query_embeddings'][0,0,0] += 1
        with self.assertRaisesRegex(ValueError, 'word vectors'):self.transfer()

    def optimizer(self):
        args = SimpleNamespace(scoring_model='sgin',lr=8e-5,sgin_lr=1e-5,
                               weight_decay=.01,sgin_weight_decay=2e-5)
        return torch.optim.AdamW(optimizer_parameter_groups(self.model,args))

    def test_all_59_moments_retained_and_new_bridge_is_fresh(self):
        self.transfer(); optimizer = self.optimizer()
        report = migrate_optimizer(self.model, optimizer, self.directory)
        self.assertEqual(report['restored_visual_optimizer_states'], 59)
        self.assertEqual(len(optimizer.state),59)
        names = dict(self.model.named_parameters())
        old = self.bundle['trainer']
        for group, group_names in zip(old['optimizer']['param_groups'],old['optimizer_parameter_names']):
            for index,name in zip(group['params'],group_names):
                for key,value in old['optimizer']['state'][index].items():
                    torch.testing.assert_close(optimizer.state[names[name]][key],value,rtol=0,atol=0)
        self.assertNotIn(self.model.feedback.output_projection.weight,optimizer.state)
        self.assertTrue(all(not p.requires_grad for p in self.model.sgin.parameters()))

    def test_changed_optimizer_hyperparameters_rejected(self):
        self.transfer(); optimizer=self.optimizer();optimizer.param_groups[0]['lr']=.1
        with self.assertRaisesRegex(ValueError,'hyperparameter'):migrate_optimizer(self.model,optimizer,self.directory)


if __name__ == '__main__':unittest.main()
