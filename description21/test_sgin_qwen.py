"""Regression tests for score ownership, live SGIN updates and language feedback."""
from __future__ import annotations

import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

import train_two_pass_grounded as T
from grounded_two_pass_framework import DummyTokenizer
from pass1_grounding import GroundingRecord
from sgin_qwen_framework import LanguageGraphFeedback, SGINQwenCollaborativeFramework
from sgin_teacher import ATTR_ORDER
from training_protocol import optimizer_parameter_groups
from training_resume import capture_training_state, restore_optimizer_scheduler
from feedback_diagnostics import sgin_state_digest, feedback_summary
from test_research_pipeline import CausalVLM, ChatBuilder

torch.set_num_threads(1)


class SmallSGIN(nn.Module):
    """Same native-head interface as SGIN, with a tiny visual graph for CPU tests."""
    def __init__(self):
        super().__init__()
        self.attr_names = list(ATTR_ORDER)
        self.backbone = nn.Conv2d(1, 16, 1)
        self.project = nn.Linear(16, 8)
        self.bn = nn.BatchNorm1d(8)
        self.nodes = nn.Parameter(torch.randn(1, 6, 8))
        self.attr_heads = nn.ModuleDict({name: nn.Linear(8, 4) for name in ATTR_ORDER})
        self.total_head = nn.Linear(8, 1)
        nn.init.constant_(self.total_head.bias, 80.)

    def encode_image(self, image):
        f4 = self.backbone(F.adaptive_avg_pool2d(image, (7, 7)))
        vector = self.bn(self.project(f4.mean((2, 3))))
        return f4, vector[:, None] + self.nodes

    def score_nodes(self, nodes):
        return self.total_head(nodes[:, 0]), {
            name: self.attr_heads[name](nodes[:, i + 1]) for i, name in enumerate(ATTR_ORDER)}

    def forward(self, image):
        return self.score_nodes(self.encode_image(image)[1])


class SGINQwenTests(unittest.TestCase):
    def test_freezing_preserves_adam_groups_and_scores_receive_bridge_gradients(self):
        model = self.model()
        torch.nn.init.normal_(model.feedback.projection[-1].weight, std=.02)
        args = SimpleNamespace(scoring_model='sgin', lr=.001, sgin_lr=.001,
                               weight_decay=.1, sgin_weight_decay=.1)
        opt = torch.optim.AdamW(optimizer_parameter_groups(model, args))
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.)
        for group in opt.param_groups:
            for p in group['params']:p.grad = torch.ones_like(p)
        opt.step(); scheduler.step(); opt.zero_grad(set_to_none=True)
        state = copy.deepcopy(capture_training_state(model, opt, scheduler, 1, 67))
        model.freeze_sgin = True; model.sgin.requires_grad_(False)
        other = torch.optim.AdamW(optimizer_parameter_groups(model, args))
        other_scheduler = torch.optim.lr_scheduler.LambdaLR(other, lambda _: 1.)
        restore_optimizer_scheduler({'trainer': state}, other, other_scheduler, model)
        self.assertEqual(len(other.state), len(opt.state))
        before = sgin_state_digest(model)
        model.train()
        evidence = model.prepare_sgin_evidence(['image0.png'], torch.device('cpu'))
        features = torch.randn(2, 12, requires_grad=True)
        loss, *_ = model.compute_image_score_loss(features, torch.zeros(2, dtype=torch.long), 1,
            torch.tensor([[2., 3., 4., 3., 2.]]), torch.tensor([82.]), score_evidence=evidence)
        loss.backward()
        self.assertTrue(all(p.grad is None for p in model.sgin.parameters()))
        self.assertGreater(float(features.grad.abs().sum()), 0)
        bridge_before = model.feedback.projection[-1].weight.detach().clone()
        other.step()
        self.assertEqual(sgin_state_digest(model), before)
        self.assertFalse(torch.equal(bridge_before, model.feedback.projection[-1].weight))

    def test_feedback_diagnostics_distinguish_constant_and_image_specific_changes(self):
        rows = [{'total_pred': 80. + i + delta, 'unconditioned_sgin_total': 80. + i}
                for i, delta in enumerate([-.1, -.1, -.1])]
        result = feedback_summary(rows, [[1., 0.], [1., 0.], [0., 1.]])['metrics']
        self.assertAlmostEqual(result['Val_Feedback_Total_Delta_Std'], 0.)
        self.assertAlmostEqual(result['Val_Language_Image_Cosine_Mean'], 1 / 3)
        rows[0]['total_pred'] += 1.
        self.assertGreater(feedback_summary(rows)['metrics']['Val_Feedback_Total_Delta_Std'], .4)

    def test_text_weight_scales_only_language_gradient(self):
        model = self.model(lambda_text=.2)
        self.assertEqual(model.loss_module.lambda_text, .2)
        text = torch.tensor(2., requires_grad=True)
        logits = torch.tensor([-.4, .6], requires_grad=True)
        target = torch.tensor([0., 1.])
        reduced, components = model.loss_module.tag_objective(text, logits, target, None)
        reduced_grad = torch.autograd.grad(reduced, (text, logits), retain_graph=True)
        model.loss_module.lambda_text = 1.
        original, _ = model.loss_module.tag_objective(text, logits, target, None)
        original_grad = torch.autograd.grad(original, (text, logits))
        torch.testing.assert_close(reduced_grad[0], .2 * original_grad[0])
        torch.testing.assert_close(reduced_grad[1], original_grad[1], rtol=0, atol=0)
        torch.testing.assert_close(components['loss_text'], text.detach())
        torch.testing.assert_close(components['loss_text_weighted'], .2 * text.detach())

    def setUp(self):
        torch.manual_seed(23)
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for index in range(2):
            Image.new('L', (24, 24), color=30 + 100 * index).save(self.root / f'image{index}.png')

    def model(self, **options):
        options.setdefault('interaction_mode', 'residual')
        return SGINQwenCollaborativeFramework(
            sgin_model=SmallSGIN(), image_dir=self.root, vlm_model=options.pop('vlm_model', CausalVLM()),
            tokenizer=DummyTokenizer(), d_sgin=8, d_vl=options.pop('d_vl', 12), d_f4=16,
            num_prefix_tokens=2, adapter_hidden_dim=16, mil_attention_dim=8,
            set_hidden_dim=16, set_num_heads=4, set_num_inds=4,
            pass2_text_batch_builder=ChatBuilder(), **options)

    def test_zero_feedback_preserves_original_sgin_heads_and_outputs(self):
        model = self.model().eval()
        evidence = model.prepare_sgin_evidence(['image0.png'], torch.device('cpu'))
        attrs, total = model.predict_image_scores(torch.randn(1, 6, 12), evidence)
        torch.testing.assert_close(attrs, evidence['base_attrs'])
        torch.testing.assert_close(total, evidence['base_total'])
        torch.testing.assert_close(total, evidence['initial_total'])
        self.assertFalse(hasattr(model, 'score_head'))
        self.assertFalse(hasattr(model, 'total_score_head'))
        # Changing the native SGIN head must directly change the final output.
        with torch.no_grad():
            model.sgin.total_head.bias.add_(7)
        _, changed = model.predict_image_scores(torch.randn(1, 6, 12), evidence)
        torch.testing.assert_close(changed, total + 7)

    def test_feedback_precedes_native_heads_and_receives_score_gradient(self):
        model = self.model().train()
        nn.init.normal_(model.feedback.projection[-1].weight, std=.03)
        evidence = model.prepare_sgin_evidence(['image0.png'], torch.device('cpu'))
        features = torch.randn(3, 12, requires_grad=True)
        loss, _, attrs, total, _ = model.compute_image_score_loss(
            features, torch.zeros(3, dtype=torch.long), 1,
            torch.ones(1, 5) * 3, torch.tensor([85.]), score_evidence=evidence)
        loss.backward()
        for parameter in (model.sgin.total_head.weight, model.sgin.attr_heads[ATTR_ORDER[0]].weight,
                          model.sgin.backbone.weight, model.feedback.projection[-1].weight):
            self.assertIsNotNone(parameter.grad)
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        self.assertGreater(features.grad.abs().sum().item(), 0)
        self.assertEqual(tuple(attrs.shape), (1, 5))
        self.assertEqual(tuple(total.shape), (1,))
        self.assertTrue(all(p.grad is None for p in model.initial_sgin.parameters()))
        self.assertFalse(evidence['f4'].requires_grad)
        self.assertTrue(evidence['score_nodes'].requires_grad)

    def test_native_score_heads_remain_fp32_under_bfloat16_autocast(self):
        model = self.model().eval()
        evidence = model.prepare_sgin_evidence(['image0.png'], torch.device('cpu'))
        with torch.no_grad():
            model.sgin.total_head.weight.zero_()
            model.sgin.total_head.bias.fill_(80.12345)
        with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
            _, total = model.predict_image_scores(torch.randn(1, 6, 12), evidence)
        self.assertEqual(total.dtype, torch.float32)
        self.assertAlmostEqual(total.item(), 80.12345, places=4)

    def test_slot_mapping_and_bounded_feedback(self):
        feedback = LanguageGraphFeedback(12, 8)
        nn.init.normal_(feedback.projection[-1].weight)
        nodes = torch.randn(2, 6, 8)
        slots = torch.randn(2, 6, 12)
        changed, delta = feedback(slots, nodes)
        scale = nodes.square().mean(-1, keepdim=True).add(1e-6).sqrt()
        self.assertTrue((delta.abs() <= .1 * scale + 1e-6).all())
        expected = .1 * scale * feedback.projection(slots[:, [5, 0, 1, 2, 3, 4]]).tanh()
        torch.testing.assert_close(changed, nodes + expected)

    def test_feedback_disabled_reproduces_sgin_despite_language_changes(self):
        model = self.model(language_feedback=False).eval()
        nn.init.normal_(model.feedback.projection[-1].weight)
        evidence = model.prepare_sgin_evidence(['image0.png'], torch.device('cpu'))
        first = model.predict_image_scores(torch.randn(1, 6, 12), evidence)
        second = model.predict_image_scores(torch.randn(1, 6, 12) * 100, evidence)
        torch.testing.assert_close(first[0], second[0])
        torch.testing.assert_close(first[1], evidence['base_total'])

    def samples(self):
        return [{"image_name": f"image{i}.png", "image_key": f"image{i}",
                 "gt_scores": torch.tensor([2., 3., 4., 3., 2.]),
                 "gt_total_score": torch.tensor(82. + i),
                 "tag_rows": [{"dimension": "结构", "tag": f"tag{j}",
                               "prompt": "question" * (j + 1), "target_text": "answer" * (j + 1),
                               "has_defect": float(j % 2)} for j in range(3)]} for i in range(2)]

    def test_real_image_training_loop_replay_and_frozen_initial_baseline(self):
        model = self.model()
        nn.init.normal_(model.feedback.projection[-1].weight, std=.02)
        before = copy.deepcopy(model.sgin.state_dict())
        reference = copy.deepcopy(model.initial_sgin.state_dict())
        records = {f'image{i}': GroundingRecord(text='summary', regions=()) for i in range(2)}
        batches = [T.collate_two_pass_images([sample]) for sample in self.samples()]
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=.001)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
        stats, steps = T.train_epoch(model, batches, records, {}, optimizer, scheduler,
                                    torch.device('cpu'), 1, 2, 1,
                                    {f'tag{i}': 1. for i in range(3)}, 'replay', 0,
                                    verify_replay=True)
        self.assertEqual(steps, 2)
        self.assertTrue(torch.isfinite(torch.tensor(stats['loss_total'])))
        self.assertFalse(torch.equal(before['total_head.weight'], model.sgin.total_head.weight))
        self.assertFalse(torch.equal(before['backbone.weight'], model.sgin.backbone.weight))
        self.assertGreater(model.vlm_model.proj.weight.grad.abs().sum().item(), 0)
        for key, value in reference.items():
            torch.testing.assert_close(value, model.initial_sgin.state_dict()[key])
        self.assertFalse(model.sgin.bn.training)

    def test_reference_answers_do_not_enter_final_score(self):
        model = self.model().eval()
        nn.init.normal_(model.feedback.projection[-1].weight, std=.02)
        evidence = model.prepare_sgin_evidence(['image0.png'], torch.device('cpu'))
        inputs = dict(T1_text=['summary'], tag_query=['tag'], secondary_prompt=['question'],
                      sgin_f4=evidence['f4'], graph_nodes=evidence['graph_nodes'],
                      sgin_scores=evidence['sgin_scores'])
        features = [model.forward_pass2(**inputs, target_text=answer).tag_feature
                    for answer in (['positive'], ['completely different target'], None)]
        scores = [model.predict_image_scores(model.aggregate_tag_features(
            f, torch.zeros(1, dtype=torch.long), 1)[0], evidence) for f in features]
        for attrs, total in scores[1:]:
            torch.testing.assert_close(attrs, scores[0][0])
            torch.testing.assert_close(total, scores[0][1])

    def test_real_qwen_lora_and_complete_sgin_checkpoint_roundtrip(self):
        from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
        from peft import LoraConfig, get_peft_model
        config = Qwen2_5_VLConfig(
            vocab_size=257, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2,
            rope_scaling={"type": "mrope", "mrope_section": [1, 1, 2]},
            vision_config={"depth": 1, "hidden_size": 32, "intermediate_size": 64,
                           "num_heads": 4, "out_hidden_size": 32},
            image_token_id=5, video_token_id=6, vision_start_token_id=7,
            vision_end_token_id=8, pad_token_id=0, eos_token_id=1)
        vlm = get_peft_model(Qwen2_5_VLForConditionalGeneration(config), LoraConfig(
            r=2, lora_alpha=4, target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM'))
        vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model = self.model(vlm_model=vlm, d_vl=32, interaction_mode='qformer',
                           qformer_hidden_dim=32, qformer_layers=2, qformer_heads=4)
        evidence = model.prepare_sgin_evidence(['image0.png'], torch.device('cpu'))
        output = model.forward_pass2(
            T1_text=['summary'], tag_query=['tag'], secondary_prompt=['question'],
            sgin_f4=evidence['f4'], graph_nodes=evidence['graph_nodes'],
            sgin_scores=evidence['sgin_scores'], target_text=['answer'], has_defect=torch.ones(1))
        image_loss, *_ = model.compute_image_score_loss(
            output.tag_feature, torch.zeros(1, dtype=torch.long), 1,
            torch.ones(1, 5) * 3, torch.tensor([85.]), score_evidence=evidence)
        (output.loss + image_loss).backward()
        self.assertGreater(model.sgin.total_head.weight.grad.abs().sum().item(), 0)
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for n, p in model.named_parameters() if 'lora_B' in n))
        options = dict(fold=0, lora_rank=2, d_sgin=8, d_f4=16, mil_attention_dim=8,
                       adapter_hidden_dim=16, num_prefix_tokens=2, patch_context='set_transformer',
                       tag_aggregator='set_transformer', set_hidden_dim=16, set_num_heads=4,
                       set_num_inds=4, scoring_model='sgin', disable_language_feedback=False,
                       sgin_feedback_strength=.1, interaction_mode='qformer', qformer_hidden_dim=32,
                       qformer_layers=2, qformer_heads=4, qformer_cross_attention_freq=2,
                       qformer_dropout=.1, disable_visual_bridge=False)
        args = SimpleNamespace(**options)
        optimizer = torch.optim.SGD(model.parameters(), lr=.001)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
        snapshot = copy.deepcopy(model.state_dict())
        checkpoint = self.root / 'checkpoint'
        T.save_checkpoint(str(checkpoint), model, SimpleNamespace(save_pretrained=lambda _: None),
                          optimizer, scheduler, 1, {}, args)
        with torch.no_grad():
            for parameter in model.parameters():
                if parameter.requires_grad:
                    parameter.zero_()
        T.load_checkpoint_for_evaluation(model, str(checkpoint), args)
        for name, value in snapshot.items():
            torch.testing.assert_close(model.state_dict()[name], value, msg=name)
        with self.assertRaises(ValueError):
            T.load_checkpoint_for_evaluation(model, str(checkpoint), SimpleNamespace(
                **{**options, 'disable_language_feedback': True}))


if __name__ == '__main__':
    unittest.main()
