"""Resume invariants using tiny CPU states, without loading the real models."""
import copy
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from training_resume import (capture_training_state, restore_optimizer_scheduler,
                             restore_training_randomness, seed_resume_outputs,
                             validate_resume_options)


class TrainingResumeTests(unittest.TestCase):
    def test_per_epoch_archive_and_inherited_tag_predictions_are_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);source=root/'old/last';source.mkdir(parents=True)
            (source/'weights.bin').write_bytes(b'joint-epoch1')
            (source.parent/'val_tag_predictions_epoch1.jsonl').write_text('{}\n')
            target=root/'new';target.mkdir()
            row={'epoch':1,'Val_Avg_Attr_QWK':.8,'Val_Image_Total_SROCC':.9}
            seed_resume_outputs({'checkpoint':source,'best_checkpoint':source,'epoch':1,
                                 'history':[row],'best_metrics':row},target,archive_each_epoch=True)
            self.assertEqual((target/'epoch1/weights.bin').read_bytes(),b'joint-epoch1')
            self.assertEqual((target/'val_tag_predictions_epoch1.jsonl').read_text(),'{}\n')
            (target/'best/weights.bin').write_bytes(b'new-joint')
            self.assertEqual((target/'epoch1/weights.bin').read_bytes(),b'joint-epoch1')

    def test_mode_and_text_scope_forks_preserve_other_options(self):
        saved = {'seed': 42, 'lr': .001, 'epochs': 1, 'per_defect_csv': '002.csv'}
        mode = {**saved, 'epochs': 2, 'freeze_sgin': True, 'sgin_frozen_eval': True, 'fork_frozen_eval': True}
        self.assertEqual(set(validate_resume_options(saved, mode)), {'freeze_sgin', 'sgin_frozen_eval'})
        self.assertEqual(set(validate_resume_options({**saved, 'freeze_sgin': True}, mode)), {'sgin_frozen_eval'})
        scope = {**saved, 'epochs': 2, 'per_defect_csv': '003.csv', 'fork_text_scope': True}
        self.assertEqual(set(validate_resume_options(saved, scope)), {'per_defect_csv'})
        for options in (mode, scope):
            for changes in ({'lr': .002}, {'lambda_text': .2}, {'fork_text_loss': True}):
                with self.subTest(options=options, changes=changes), self.assertRaises(ValueError):
                    validate_resume_options(saved, {**options, **changes})
        with self.assertRaises(ValueError):
            validate_resume_options(saved, {**mode, 'sgin_frozen_eval': False})

    def test_freeze_sgin_fork_does_not_allow_text_or_optimizer_changes(self):
        saved = {'seed': 42, 'lr': .001, 'epochs': 1}
        fork = {**saved, 'epochs': 2, 'freeze_sgin': True, 'fork_freeze_sgin': True}
        self.assertEqual(validate_resume_options(saved, fork), {'freeze_sgin': {'from': False, 'to': True}})
        for changes in ({'lambda_text': .2}, {'lr': .002}, {'fork_text_loss': True}, {'freeze_sgin': False}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_resume_options(saved, {**fork, **changes})
        with self.assertRaises(ValueError):
            validate_resume_options(saved, {**fork, 'fork_freeze_sgin': False})

    def test_text_loss_fork_is_explicit_and_rejects_other_changes(self):
        saved = {'seed': 42, 'lr': .001, 'epochs': 1}
        current = {**saved, 'epochs': 2, 'lambda_text': .2}
        with self.assertRaisesRegex(ValueError, 'lambda_text'):
            validate_resume_options(saved, current)
        report = validate_resume_options(saved, {**current, 'fork_text_loss': True})
        self.assertEqual(report, {'lambda_text': {'from': 1., 'to': .2}})
        with self.assertRaises(ValueError):
            validate_resume_options(saved, {**current, 'fork_text_loss': True, 'lr': .002})
        with self.assertRaises(ValueError):
            validate_resume_options(saved, {**saved, 'fork_text_loss': True})
        # Ordinary continuation of the new branch must preserve its coefficient.
        validate_resume_options({**current, 'fork_text_loss': True},
                                {**current, 'epochs': 3, 'fork_text_loss': False})

    def test_only_target_epoch_and_logging_options_can_change(self):
        saved = {'seed': 42, 'fold': 0, 'lr': .001, 'epochs': 1, 'no_swanlab': True}
        validate_resume_options(saved, {**saved, 'epochs': 2, 'no_swanlab': False})
        for key, value in [('seed', 43), ('fold', 1), ('lr', .002)]:
            with self.assertRaises(ValueError):
                validate_resume_options(saved, {**saved, key: value, 'epochs': 2})

    def test_adam_and_scheduler_resume_matches_next_update(self):
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
        model(torch.ones(1, 2)).sum().backward(); optimizer.step(); scheduler.step()
        optimizer.zero_grad()
        state = copy.deepcopy(capture_training_state(model, optimizer, scheduler, 1, 7))
        restored = copy.deepcopy(model)
        other = torch.optim.AdamW(restored.parameters(), lr=.9)
        other_schedule = torch.optim.lr_scheduler.LambdaLR(other, lambda _: 1.)
        restore_optimizer_scheduler({'trainer': state}, other, other_schedule, restored)
        self.assertEqual(other.param_groups[0]['lr'], .003)
        self.assertEqual(other_schedule.last_epoch, scheduler.last_epoch)
        self.assertEqual(len(other.state), len(optimizer.state))
        for m, opt in ((model, optimizer), (restored, other)):
            m(torch.ones(1, 2)).sum().backward(); opt.step()
        for a, b in zip(model.parameters(), restored.parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_saved_rng_and_next_data_permutation_are_restored(self):
        loader = DataLoader(TensorDataset(torch.arange(11)), batch_size=2, shuffle=True,
                            generator=torch.Generator().manual_seed(42))
        list(loader)
        model = torch.nn.Linear(1, 1); opt = torch.optim.AdamW(model.parameters())
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.)
        state = capture_training_state(model, opt, scheduler, 1, 6, loader.generator, 6, 0)
        expected = (random.random(), np.random.rand(), torch.rand(3), torch.cat([b[0] for b in loader]))
        report = restore_training_randomness({'trainer': state, 'epoch': 1}, loader, 42, 0)
        self.assertTrue(report['rng_restored'])
        actual = (random.random(), np.random.rand(), torch.rand(3), torch.cat([b[0] for b in loader]))
        self.assertEqual(expected[:2], actual[:2])
        torch.testing.assert_close(expected[2], actual[2], rtol=0, atol=0)
        torch.testing.assert_close(expected[3], actual[3], rtol=0, atol=0)

    def test_legacy_checkpoint_recovers_epoch2_data_order_and_discloses_missing_rng(self):
        dataset = TensorDataset(torch.arange(11))
        original = DataLoader(dataset, batch_size=2, shuffle=True, generator=torch.Generator().manual_seed(42))
        list(original)
        expected = torch.cat([b[0] for b in original])
        restored = DataLoader(dataset, batch_size=2, shuffle=True, generator=torch.Generator().manual_seed(42))
        report = restore_training_randomness({'trainer': {}, 'epoch': 1}, restored, 42, 0)
        self.assertTrue(report['legacy_rng_missing'])
        torch.testing.assert_close(expected, torch.cat([b[0] for b in restored]), rtol=0, atol=0)

    def test_previous_best_is_copied_independently_and_source_is_unchanged(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); source = root / 'old' / 'last'; source.mkdir(parents=True)
            (source / 'weights.bin').write_bytes(b'epoch1')
            (source.parent / 'val_scores_epoch1.jsonl').write_text('{}\n')
            target = root / 'new'; target.mkdir()
            metrics = {'epoch': 1, 'Val_Avg_Attr_QWK': .8, 'Val_Image_Total_SROCC': .9}
            record = seed_resume_outputs({'checkpoint': source, 'best_checkpoint': source,
                                          'epoch': 1, 'history': [metrics], 'best_metrics': metrics}, target)
            self.assertAlmostEqual(record['score'], 1.7)
            (target / 'best' / 'weights.bin').write_bytes(b'epoch2')
            self.assertEqual((source / 'weights.bin').read_bytes(), b'epoch1')
            self.assertEqual(json.loads((target / 'epoch_metrics.json').read_text())[0]['epoch'], 1)


if __name__ == '__main__':
    unittest.main()
