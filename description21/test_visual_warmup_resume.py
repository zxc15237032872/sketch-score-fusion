"""Stateful CPU continuation checks; no real-data training or language model."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from test_visual_warmup import TinySGIN
from training_resume import capture_training_state, restore_training_randomness
from visual_warmup import ARCHITECTURE, SGINTagWarmup
from visual_warmup_resume import load_bundle, restore_model_optimizer, point_checkpoint


class VisualResumeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cache = {'catalog': [('构图', str(i)) for i in range(25)],
                      'embeddings': torch.randn(25, 3, 6), 'attention_mask': torch.ones(25, 3, dtype=torch.long)}

    def create(self):
        model = SGINTagWarmup(TinySGIN(), self.cache, d_sgin=8, d_f4=4, heads=2, attention_dim=4)
        optimizer = torch.optim.AdamW([
            {'params': [p for n, p in model.named_parameters() if not n.startswith('sgin.')], 'lr': 8e-5},
            {'params': list(model.sgin.aag.parameters()), 'lr': 1e-5}])
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
        return model, optimizer, scheduler

    def step(self, model, optimizer, scheduler):
        optimizer.zero_grad(set_to_none=True)
        out = model(torch.randn(1, 1, 16, 16))
        loss = F.binary_cross_entropy_with_logits(out['tag_logits'], torch.arange(25).remainder(2).float())
        loss.backward(); optimizer.step(); scheduler.step()

    def save(self, model, optimizer, scheduler, generator):
        path = self.root / 'last'; path.mkdir()
        torch.save({'architecture': ARCHITECTURE, 'model_state': model.state_dict(), 'catalog': model.catalog,
                    'args': {}, 'epoch': 1}, path / 'sgin_tag_warmup.pt')
        torch.save(capture_training_state(model, optimizer, scheduler, 1, 67, generator,
                   total_steps=67, warmup_steps=0), path / 'trainer_state.pt')
        (self.root / 'epoch_metrics.json').write_text(json.dumps([{'epoch': 1}]))
        return path

    def test_next_update_and_loader_permutation_equal_uninterrupted_execution(self):
        model, optimizer, scheduler = self.create()
        for _ in range(67):self.step(model, optimizer, scheduler)
        generator = torch.Generator().manual_seed(42)
        torch.randperm(37, generator=generator)
        path = self.save(model, optimizer, scheduler, generator)
        expected_order = torch.randperm(37, generator=generator)
        self.step(model, optimizer, scheduler)
        expected = {n: t.clone() for n, t in model.state_dict().items()}
        restored, opt, sched = self.create()
        bundle = load_bundle(path)
        report = restore_model_optimizer(bundle, restored, opt, sched, restored.catalog, self.cache)
        new_generator = torch.Generator().manual_seed(123)
        restore_training_randomness(bundle, SimpleNamespace(generator=new_generator), 42, 0)
        torch.testing.assert_close(torch.randperm(37, generator=new_generator), expected_order, rtol=0, atol=0)
        self.step(restored, opt, sched)
        for n, value in restored.state_dict().items():
            torch.testing.assert_close(value, expected[n], rtol=0, atol=0)
        self.assertEqual(report['restored_optimizer_states'], len(optimizer.state))
        self.assertEqual(sched.last_epoch, scheduler.last_epoch)

    def test_parameter_reordering_is_rejected(self):
        model, optimizer, scheduler = self.create(); self.step(model, optimizer, scheduler)
        path = self.save(model, optimizer, scheduler, torch.Generator())
        bundle = load_bundle(path)
        optimizer.param_groups[0]['params'].reverse()
        with self.assertRaisesRegex(ValueError, 'order'):
            restore_model_optimizer(bundle, model, optimizer, scheduler, model.catalog, self.cache)

    def test_missing_random_state_is_not_silently_reseeded(self):
        model, optimizer, scheduler = self.create()
        path = self.save(model, optimizer, scheduler, torch.Generator())
        state = torch.load(path / 'trainer_state.pt', weights_only=False)
        state.pop('rng_state'); torch.save(state, path / 'trainer_state.pt')
        with self.assertRaises(ValueError):load_bundle(path)

    def test_full_epoch_archives_remain_unchanged_when_last_moves(self):
        first = self.root / 'epoch1'; first.mkdir(); (first / 'weight').write_text('one')
        second = self.root / 'epoch2'; second.mkdir(); (second / 'weight').write_text('two')
        point_checkpoint(self.root / 'last', first)
        point_checkpoint(self.root / 'last', second)
        self.assertEqual((first / 'weight').read_text(), 'one')
        self.assertEqual((self.root / 'last/weight').read_text(), 'two')


if __name__ == '__main__':unittest.main()
