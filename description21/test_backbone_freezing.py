"""Tiny CPU unit models verify parameter scope, optimizer state and audits."""
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from PIL import Image
import torch
from torch import nn

from feedback_diagnostics import (begin_backbone_freeze_audit, backbone_gradient_metrics,
                                  module_state_digest, update_backbone_freeze_audit)
from grounded_two_pass_framework import DummyTokenizer
from sgin_qwen_framework import SGINQwenCollaborativeFramework
from test_research_pipeline import CausalVLM, ChatBuilder
from test_sgin_qwen import SmallSGIN
from training_protocol import optimizer_parameter_groups
from training_resume import capture_training_state, restore_optimizer_scheduler


class SmallGraphSGIN(SmallSGIN):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Conv2d(1, 16, 1), nn.BatchNorm2d(16))
        self.aag = nn.Linear(8, 8)

    def encode_image(self, image):
        f4, nodes = super().encode_image(image)
        return f4, self.aag(nodes)


class BackboneFreezeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        Image.new('L', (24, 24), color=96).save(self.root / 'image.png')

    def model(self, **options):
        return SGINQwenCollaborativeFramework(
            sgin_model=SmallGraphSGIN(), image_dir=self.root, vlm_model=CausalVLM(),
            tokenizer=DummyTokenizer(), d_sgin=8, d_vl=12, d_f4=16,
            num_prefix_tokens=2, adapter_hidden_dim=16, mil_attention_dim=8,
            set_hidden_dim=16, set_num_heads=4, set_num_inds=4,
            interaction_mode='residual', pass2_text_batch_builder=ChatBuilder(), **options)

    def test_constructor_freezes_only_backbone_and_keeps_nonbackbone_dropout(self):
        model = self.model(freeze_sgin_backbone=True).train()
        self.assertTrue(all(not p.requires_grad for p in model.sgin.backbone.parameters()))
        self.assertTrue(all(p.requires_grad for name, p in model.sgin.named_parameters()
                            if not name.startswith('backbone.')))
        self.assertTrue(model.sgin.training)
        self.assertFalse(model.sgin.backbone[1].training)
        for options in ({'freeze_sgin': True}, {'sgin_frozen_eval': True}):
            with self.assertRaises(ValueError):
                self.model(freeze_sgin_backbone=True, **options)

    def test_full_parent_adam_state_and_groups_survive_partial_freeze(self):
        model = self.model()
        args = SimpleNamespace(scoring_model='sgin', lr=.001, sgin_lr=.001,
                               weight_decay=.1, sgin_weight_decay=.1)
        optimizer = torch.optim.AdamW(optimizer_parameter_groups(model, args))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
        for group in optimizer.param_groups:
            for p in group['params']: p.grad = torch.ones_like(p)
        optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
        captured = copy.deepcopy(capture_training_state(model, optimizer, scheduler, 1, 67))
        model.freeze_sgin_backbone = True; model.sgin.backbone.requires_grad_(False)
        restored = torch.optim.AdamW(optimizer_parameter_groups(model, args))
        schedule = torch.optim.lr_scheduler.LambdaLR(restored, lambda _: 1.)
        restore_optimizer_scheduler({'trainer': captured}, restored, schedule, model)
        self.assertEqual(len(restored.state), len(optimizer.state))
        self.assertEqual([len(g['params']) for g in restored.param_groups],
                         [len(g['params']) for g in optimizer.param_groups])
        audit = begin_backbone_freeze_audit(model, '/original/epoch1/last')
        model.train()
        evidence = model.prepare_sgin_evidence(['image.png'], torch.device('cpu'))
        features = torch.randn(2, 12, requires_grad=True)
        loss, *_ = model.compute_image_score_loss(features, torch.zeros(2, dtype=torch.long), 1,
            torch.tensor([[2., 3., 4., 3., 2.]]), torch.tensor([82.]), score_evidence=evidence)
        loss.backward()
        metrics = backbone_gradient_metrics(model)
        self.assertEqual(metrics['sgin_backbone_gradient_tensors'], 0)
        self.assertGreater(metrics['sgin_graph_gradient_tensors'], 0)
        self.assertGreater(metrics['sgin_score_head_gradient_tensors'], 0)
        restored.step()
        row = update_backbone_freeze_audit(model, audit, 2)
        self.assertTrue(row['unchanged'])
        self.assertTrue(row['graph_changed'])
        self.assertTrue(row['attribute_heads_changed'])
        self.assertTrue(row['total_head_changed'])

    def test_backbone_buffer_mutation_and_wrong_gradient_scope_are_detected(self):
        model = self.model(freeze_sgin_backbone=True)
        audit = begin_backbone_freeze_audit(model, '/parent')
        with self.assertRaises(RuntimeError): backbone_gradient_metrics(model)
        model.sgin.backbone[1].running_mean.add_(1)
        with self.assertRaises(RuntimeError): update_backbone_freeze_audit(model, audit, 2)
        self.assertFalse(audit['epochs'][-1]['unchanged'])


if __name__ == '__main__':
    unittest.main()
