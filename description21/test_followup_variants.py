"""Synthetic CPU tests of attribute routing, original-state migration and GCN scope."""
import copy
from types import SimpleNamespace
import unittest

import torch

import test_qformer_pipeline as fixtures
import test_backbone_freezing as graph_fixtures
from followup_variants import (begin_graph_only_audit, graph_only_gradient_metrics,
                               update_graph_only_audit)
from semantic_defect import validate_custom_state_migration
from training_protocol import optimizer_parameter_groups
from training_resume import capture_training_state, restore_optimizer_scheduler

torch.set_num_threads(1)


class FollowupVariantTests(unittest.TestCase):
    def fixture(self):
        f = fixtures.QFormerPipelineTests(); f.setUp(); self.addCleanup(f.doCleanups)
        return f

    def test_gated_bridge_keeps_full_qformer_and_routes_each_attribute(self):
        model = self.fixture().model(lambda_semantic_tag=.15, attribute_gated_feedback=True, freeze_sgin=True).eval()
        bridge = model.feedback
        torch.nn.init.normal_(bridge.output_projection.weight, std=.03)
        h = torch.randn(4, 12, requires_grad=True); g = torch.randn(1, 6, 8)
        dims = ['构图', '质感', '明暗', '结构']
        out, delta, weights = bridge(h, torch.zeros(4, dtype=torch.long), g, dims)
        torch.testing.assert_close(out[:, 1], g[:, 1], rtol=0, atol=0)
        self.assertTrue(torch.equal(delta[:, 1], torch.zeros_like(delta[:, 1])))
        for j in range(4):
            wrong = torch.arange(4) != j
            self.assertTrue(torch.equal(weights[wrong, j + 2], torch.zeros(3)))
        self.assertTrue((weights[:, 0] > 0).all())
        permutation = torch.tensor([3, 1, 0, 2])
        shuffled, _, _ = bridge(h[permutation], torch.zeros(4, dtype=torch.long), g,
                                [dims[i] for i in permutation])
        torch.testing.assert_close(out, shuffled, atol=1e-6, rtol=1e-5)
        out.square().sum().backward()
        self.assertTrue(all(p.grad is not None for p in bridge.attribute_gate.parameters()))
        self.assertGreater(float(bridge.attribute_gate[1].weight.grad.abs().sum()), 0)

    def test_missing_dimension_has_zero_finite_feedback(self):
        model = self.fixture().model(lambda_semantic_tag=.15, attribute_gated_feedback=True).eval()
        torch.nn.init.normal_(model.feedback.output_projection.weight, std=.03)
        g = torch.randn(1, 6, 8)
        out, delta, _ = model.feedback(torch.randn(2, 12), torch.zeros(2, dtype=torch.long), g, ['构图', '构图'])
        self.assertTrue(torch.isfinite(out).all())
        torch.testing.assert_close(delta[:, [1, 3, 4, 5]], torch.zeros(1, 4, 8), rtol=0, atol=0)
        with self.assertRaises(ValueError):
            model.feedback(torch.randn(2, 12), torch.zeros(2, dtype=torch.long), g, ['构图', 'unknown'])

    def test_new_modules_leave_all_old_initialization_and_rng_unchanged(self):
        f = self.fixture()
        torch.manual_seed(42); old = f.model(); rng = torch.get_rng_state()
        torch.manual_seed(42); new = f.model(lambda_semantic_tag=.15, attribute_gated_feedback=True)
        torch.testing.assert_close(rng, torch.get_rng_state(), rtol=0, atol=0)
        for name, value in old.state_dict().items():
            torch.testing.assert_close(value, new.state_dict()[name], rtol=0, atol=0)
        saved = {'architecture': old.architecture, 'custom_state': {k: v for k, v in old.state_dict().items()
                if not k.startswith('vlm_model.')}, 'args': {}}
        report = validate_custom_state_migration(new, saved, True)
        self.assertEqual(len(report['new_parameter_names']), 8)

    def test_gated_optimizer_restores_every_old_state_only_eight_new_tensors_fresh(self):
        f = self.fixture(); old = f.model()
        args = SimpleNamespace(scoring_model='sgin', lr=.003, sgin_lr=.001, weight_decay=.01, sgin_weight_decay=.02)
        opt = torch.optim.AdamW(optimizer_parameter_groups(old, args))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.)
        for group in opt.param_groups:
            for p in group['params']: p.grad = torch.ones_like(p)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        saved = capture_training_state(old, opt, sched, 1, 67)
        new = f.model(lambda_semantic_tag=.15, attribute_gated_feedback=True, freeze_sgin=True)
        new.load_state_dict(old.state_dict(), strict=False)
        other = torch.optim.AdamW(optimizer_parameter_groups(new, args))
        other_sched = torch.optim.lr_scheduler.LambdaLR(other, lambda _: 1.)
        restore_optimizer_scheduler({'trainer': saved, 'option_changes': {'lambda_semantic_tag': {}}}, other, other_sched, new)
        self.assertEqual(len(other.state), len(opt.state))
        self.assertEqual(len(new.semantic_optimizer_migration['fresh_parameter_names']), 8)
        mapping = dict(new.named_parameters())
        for name, p in old.named_parameters():
            if p in opt.state:
                torch.testing.assert_close(opt.state[p]['exp_avg'], other.state[mapping[name]]['exp_avg'], rtol=0, atol=0)

    def test_graph_only_preserves_optimizer_states_and_all_frozen_tensors(self):
        f = graph_fixtures.BackboneFreezeTests(); f.setUp(); self.addCleanup(f.doCleanups)
        old = f.model()
        args = SimpleNamespace(scoring_model='sgin', lr=.001, sgin_lr=.001, weight_decay=.01, sgin_weight_decay=.02)
        opt = torch.optim.AdamW(optimizer_parameter_groups(old, args))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.)
        for group in opt.param_groups:
            for p in group['params']: p.grad = torch.ones_like(p)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        saved = capture_training_state(old, opt, sched, 1, 67)
        model = f.model(sgin_graph_only=True); model.load_state_dict(old.state_dict())
        other = torch.optim.AdamW(optimizer_parameter_groups(model, args))
        other_sched = torch.optim.lr_scheduler.LambdaLR(other, lambda _: 1.)
        restore_optimizer_scheduler({'trainer': saved}, other, other_sched, model)
        self.assertEqual(len(other.state), len(opt.state))
        self.assertTrue(all(n.startswith('aag.') for n, p in model.sgin.named_parameters() if p.requires_grad))
        audit = begin_graph_only_audit(model, '/original/last')
        model.train(); evidence = model.prepare_sgin_evidence(['image.png'], torch.device('cpu'))
        loss, *_ = model.compute_image_score_loss(torch.randn(2, 12), torch.zeros(2, dtype=torch.long),
            1, torch.tensor([[2., 3., 4., 3., 2.]]), torch.tensor([82.]), score_evidence=evidence)
        loss.backward()
        self.assertEqual(graph_only_gradient_metrics(model)['sgin_frozen_complement_gradient_tensors'], 0)
        other.step(); row = update_graph_only_audit(model, audit, 2)
        self.assertTrue(row['unchanged']); self.assertTrue(row['graph_changed'])
        with torch.no_grad(): model.sgin.total_head.bias.add_(1)
        with self.assertRaises(RuntimeError): update_graph_only_audit(model, audit, 2)

    def test_gated_validation_cache_replays_without_labels_in_inputs(self):
        f = self.fixture(); model = f.model(lambda_semantic_tag=.15, attribute_gated_feedback=True, freeze_sgin=True)
        torch.nn.init.normal_(model.feedback.output_projection.weight, std=.02)
        dims = ['构图', '质感', '明暗', '结构']
        samples = [{'image_name': f'image{i}.png', 'image_key': f'image{i}',
                    'gt_scores': torch.tensor([2., 3., 4., 3., 2.]), 'gt_total_score': torch.tensor(82. + i),
                    'tag_rows': [{'dimension': d, 'tag': f'tag{j}', 'prompt': 'question',
                                  'target_text': 'answer', 'has_defect': float(j % 2)} for j, d in enumerate(dims)]}
                   for i in range(2)]
        class Batches(list): pass
        batches = Batches(fixtures.T.collate_two_pass_images([s]) for s in samples)
        batches.dataset = SimpleNamespace(samples=samples)
        records = {f'image{i}': fixtures.GroundingRecord(text='summary', regions=()) for i in range(2)}
        cache, rows = [], []
        metrics, _ = fixtures.T.evaluate_epoch(model, batches, records, {}, torch.device('cpu'),
            2, 0, 0, 2, prediction_records=rows, diagnostic_cache=cache)
        self.assertEqual(metrics['Val_Attribute_Gate/artistic_infectivity'], 0)
        self.assertEqual(cache[0]['tag_dimensions'], dims)
        from semantic_counterfactuals import run_counterfactuals
        summary, _ = run_counterfactuals(model, cache, torch.device('cpu'))
        self.assertTrue(summary['matched_replay_verified'])


if __name__ == '__main__': unittest.main()
