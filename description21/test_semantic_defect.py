"""Synthetic CPU checks: supervision path, leakage, state migration and metrics."""
import copy
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import test_qformer_pipeline as fixtures
from semantic_defect import (ARCH_SUFFIX, classification_metrics, make_semantic_defect_head,
                             prior_probabilities, validate_custom_state_migration)
from training_protocol import optimizer_parameter_groups
from training_resume import capture_training_state, restore_optimizer_scheduler

torch.set_num_threads(1)


class SemanticDefectTests(unittest.TestCase):
    def fixture(self):
        f = fixtures.QFormerPipelineTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        return f

    def inputs(self):
        return dict(T1_text=['summary', 'summary'], tag_query=['tag0', 'tag1'],
                    secondary_prompt=['question', 'question'],
                    sgin_f4=torch.randn(2, 16, 7, 7), graph_nodes=torch.randn(2, 6, 8),
                    sgin_scores=torch.ones(2, 5) * 3)

    def test_new_head_does_not_change_old_parameters_or_rng(self):
        f = self.fixture()
        torch.manual_seed(42)
        old = f.model()
        state = torch.get_rng_state()
        torch.manual_seed(42)
        new = f.model(lambda_semantic_tag=.15)
        torch.testing.assert_close(torch.get_rng_state(), state, rtol=0, atol=0)
        for name, value in old.state_dict().items():
            torch.testing.assert_close(value, new.state_dict()[name], rtol=0, atol=0)
        self.assertIsNone(old.semantic_defect_head)
        self.assertEqual(new.architecture, old.architecture + ARCH_SUFFIX)

    def test_answer_and_truth_do_not_change_feedback_or_semantic_predictions(self):
        model = self.fixture().model(lambda_semantic_tag=.15, freeze_sgin=True).eval()
        inputs = self.inputs()
        with torch.no_grad():
            a = model.forward_pass2(**inputs, target_text=['a', 'long answer'], has_defect=torch.tensor([0., 1.]))
            b = model.forward_pass2(**inputs, target_text=['different longer answer', 'b'], has_defect=torch.tensor([1., 0.]))
            c = model.forward_pass2(**inputs)
        torch.testing.assert_close(a.tag_feature, b.tag_feature)
        torch.testing.assert_close(a.semantic_tag_logits, b.semantic_tag_logits)
        torch.testing.assert_close(a.semantic_tag_logits, c.semantic_tag_logits)
        self.assertIsNone(c.loss)

    def test_semantic_bce_reaches_qwen_and_b_bridge_but_not_visual_classifier(self):
        model = self.fixture().model(lambda_semantic_tag=.15, freeze_sgin=True).eval()
        out = model.forward_pass2(**self.inputs())
        F.binary_cross_entropy_with_logits(out.semantic_tag_logits, torch.tensor([0., 1.])).backward()
        self.assertGreater(float(model.vlm_model.proj.weight.grad.abs().sum()), 0)
        self.assertGreater(float(model.soft_prompt_adapter.output_projection.weight.grad.abs().sum()), 0)
        self.assertTrue(all(p.grad is None for p in model.tag_defect_head.parameters()))
        self.assertTrue(all(p.grad is None for p in model.sgin.parameters()))
        self.assertTrue(all(p.grad is not None for p in model.semantic_defect_head.parameters()))

    def test_fixed_budget_loss_matches_manual_and_gradients(self):
        model = self.fixture().model(lambda_tag=.15, lambda_semantic_tag=.15)
        visual = torch.tensor([1., -1.], requires_grad=True)
        semantic = torch.tensor([-.5, .8], requires_grad=True)
        y, weights = torch.tensor([0., 1.]), torch.tensor([2., 3.])
        loss, components = model.loss_module.tag_objective(torch.tensor(.4), visual, y, weights, semantic)
        expected = .4 + .15 * F.binary_cross_entropy_with_logits(visual, y, pos_weight=weights)
        expected = expected + .15 * F.binary_cross_entropy_with_logits(semantic, y, pos_weight=weights)
        torch.testing.assert_close(loss, expected)
        actual = torch.autograd.grad(loss, (visual, semantic), retain_graph=True)
        reference = torch.autograd.grad(expected, (visual, semantic))
        for a, b in zip(actual, reference): torch.testing.assert_close(a, b)
        self.assertIn('loss_semantic_tag_bce_weighted', components)

    def test_model_migration_allows_only_new_semantic_head(self):
        f = self.fixture()
        old, new = f.model(), f.model(lambda_semantic_tag=.15)
        state = {k: v for k, v in old.state_dict().items() if not k.startswith('vlm_model.')}
        saved = {'architecture': old.architecture, 'custom_state': state, 'args': {}}
        report = validate_custom_state_migration(new, saved, True)
        self.assertEqual(len(report['new_parameter_names']), 4)
        with self.assertRaises(ValueError): validate_custom_state_migration(new, saved)
        saved['custom_state'] = {k: v for k, v in state.items() if k != 'feedback.output_projection.weight'}
        with self.assertRaises(ValueError): validate_custom_state_migration(new, saved, True)

    def test_named_adam_migration_preserves_moments_and_next_existing_update(self):
        old = nn.Module()
        old.projection = nn.Linear(2, 2)
        old.sgin = nn.Linear(2, 1)
        args = SimpleNamespace(scoring_model='sgin', lr=.003, sgin_lr=.001,
                               weight_decay=.01, sgin_weight_decay=.02)
        opt = torch.optim.AdamW(optimizer_parameter_groups(old, args))
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.)
        for p in old.parameters(): p.grad = torch.ones_like(p)
        opt.step(); scheduler.step(); opt.zero_grad(set_to_none=True)
        state = capture_training_state(old, opt, scheduler, 1, 67)
        new = copy.deepcopy(old)
        new.semantic_defect_head = make_semantic_defect_head(2, 42)
        restored = torch.optim.AdamW(optimizer_parameter_groups(new, args))
        other_schedule = torch.optim.lr_scheduler.LambdaLR(restored, lambda _: 1.)
        restore_optimizer_scheduler({'trainer': state, 'option_changes': {'lambda_semantic_tag': {}}},
                                    restored, other_schedule, new)
        self.assertEqual(other_schedule.state_dict(), scheduler.state_dict())
        self.assertEqual(len(restored.state), len(opt.state))
        new_parameters = dict(new.named_parameters())
        for name, p in old.named_parameters():
            q = new_parameters[name]
            for key in ('step', 'exp_avg', 'exp_avg_sq'):
                torch.testing.assert_close(restored.state[q][key], opt.state[p][key], atol=0, rtol=0)
            p.grad = torch.ones_like(p) * .3
            q.grad = p.grad.clone()
        self.assertTrue(all(p not in restored.state for p in new.semantic_defect_head.parameters()))
        # Original and migrated states must be independent for this comparison.
        restored.load_state_dict(copy.deepcopy(restored.state_dict()))
        opt.step(); restored.step()
        for name, p in old.named_parameters():
            torch.testing.assert_close(p, new_parameters[name], atol=0, rtol=0)

    def test_metrics_count_misses_all_tags_and_training_only_prior(self):
        result = classification_metrics(np.array([3., -3., -3., 3.]), np.array([1., 1., 0., 0.]),
                                        ['a', 'a', 'b', 'b'])
        self.assertAlmostEqual(result['Val_Semantic_Tag_F1'], .5)
        self.assertEqual(result['Val_Semantic_Tag_Rows'], 4)
        self.assertAlmostEqual(result['Val_Semantic_Tag_Macro_F1'], 1 / 3)
        self.assertEqual(prior_probabilities([{'tag': 'a', 'positive_count': 1, 'support': 2}]), {'a': .5})

    def test_replay_trains_new_head_and_keeps_sgin_frozen(self):
        model = self.fixture().model(lambda_tag=.15, lambda_semantic_tag=.15, freeze_sgin=True)
        sample = {'image_name': 'image0.png', 'image_key': 'image0',
                  'gt_scores': torch.tensor([2., 3., 4., 3., 2.]), 'gt_total_score': torch.tensor(82.),
                  'tag_rows': [{'dimension': 'structure', 'tag': f'tag{j}', 'prompt': 'question',
                                'target_text': 'answer', 'has_defect': float(j % 2)} for j in range(2)]}
        digest = fixtures.sgin_state_digest(model)
        before = model.semantic_defect_head[1].weight.detach().clone()
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.001)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
        stats, steps = fixtures.T.train_epoch(model, [fixtures.T.collate_two_pass_images([sample])],
            {'image0': fixtures.GroundingRecord(text='summary', regions=())}, {}, optimizer, scheduler,
            torch.device('cpu'), 2, 0, 1, {'tag0': 1., 'tag1': 1.}, 'replay', 67, verify_replay=True)
        self.assertEqual(steps, 1)
        self.assertEqual(fixtures.sgin_state_digest(model), digest)
        self.assertFalse(torch.equal(before, model.semantic_defect_head[1].weight))
        self.assertIn('loss_semantic_tag_bce', stats)
        model.semantic_tag_priors = {'tag0': .3, 'tag1': .7}
        rows = []
        class Batches(list):
            pass
        batches = Batches([fixtures.T.collate_two_pass_images([sample])])
        batches.dataset = SimpleNamespace(samples=[sample])
        metrics, _ = fixtures.T.evaluate_epoch(model, batches,
            {'image0': fixtures.GroundingRecord(text='summary', regions=())}, {},
            torch.device('cpu'), 1, 0, 0, 2, classification_records=rows)
        self.assertEqual(len(rows), 2)
        self.assertEqual(metrics['Val_Tag_F1'], metrics['Val_Visual_Tag_F1'])
        self.assertIn('Val_Semantic_Tag_Macro_AP', metrics)
        self.assertIn('Val_TrainPrior_Tag_F1', metrics)


if __name__ == '__main__':
    unittest.main()
