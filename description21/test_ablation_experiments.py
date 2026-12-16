"""Plan and queue tests use fake outputs, never real model training."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import ablation_experiments as ab
from checkpoint_selection import SCORE_KEY
from training_resume import validate_resume_options


class AblationTests(unittest.TestCase):
    def test_all_variants_have_bounded_independent_initialization(self):
        plan = ab.make_plan(ab.ABLATIONS, 10)
        self.assertEqual(len(plan['experiments']), 13)
        for e in plan['experiments']:
            self.assertEqual(e['options']['sgin-init'], 'checkpoint')
            self.assertNotIn('resume-checkpoint', e['options'])
            self.assertFalse(e['options']['no-swanlab'])
            self.assertEqual((e['options']['fold'], e['options']['seed']), (0, 42))
            first = ab.stage_options(e, 10)
            if e['schedule'] in ('freeze_after_epoch1', 'eval_after_epoch1'):
                self.assertEqual(first['epochs'], 1)
                second = ab.stage_options(e, 10, '/own/last')
                self.assertEqual(second['epochs'], 10)
                normalize = lambda v: {k.replace('-', '_'): value for k, value in v.items()}
                changes = validate_resume_options(normalize(first), normalize(second))
                self.assertIn('freeze_sgin', changes)
                self.assertEqual(set(changes), {'freeze_sgin', 'sgin_frozen_eval'} if e['schedule'] == 'eval_after_epoch1' else {'freeze_sgin'})
            else:
                self.assertEqual(first['epochs'], 10)

    def test_one_epoch_is_one_stage_and_invalid_budgets_rejected(self):
        e = ab.make_plan(['full'], 1)['experiments'][0]
        self.assertEqual(ab.stage_options(e, 1)['epochs'], 1)
        with self.assertRaises(ValueError):
            ab.stage_options(e, 1, 'last')
        for value in (0, 11, -1, 2.5, True, '10'):
            with self.assertRaises(ValueError):
                ab.make_plan(epochs=value)
        for names in ([], ['full', 'full'], ['unknown']):
            with self.assertRaises(ValueError):
                ab.make_plan(names)

    def test_component_variants_change_only_named_knobs(self):
        full = ab.make_plan(['full'])['experiments'][0]['options']
        expected = {'no_language_feedback': {'disable-language-feedback'},
                    'no_visual_bridge': {'disable-visual-bridge'},
                    'no_interaction': {'disable-language-feedback', 'disable-visual-bridge'},
                    'no_patch_relations': {'patch-context'},
                    'no_score_to_language_gradient': {'score-gradient-mode'},
                    'no_text_ce': {'lambda-text'}, 'no_tag_bce': {'lambda-tag'},
                    'no_base_anchor': {'sgin-base-loss-weight'}}
        for name, wanted in expected.items():
            other = ab.make_plan([name])['experiments'][0]['options']
            self.assertEqual({k for k in full if full[k] != other[k]}, wanted)

    def test_active_training_blocks_before_creating_suite_manifest(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(ab, 'active_run', return_value={
                'running': True, 'state': 'running', 'run_dir': 'existing_training'}), patch.object(ab, 'start_training') as start:
            with self.assertRaisesRegex(RuntimeError, '已有训练'):
                ab.run_suite(temp, 'python', ab.make_plan(['full']), temp)
            self.assertFalse(start.called)
            self.assertFalse(list(Path(temp).rglob('suite.json')))

    def test_modified_plan_and_path_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            plan = ab.make_plan(['full'])
            plan['experiments'][0]['options']['no-swanlab'] = True
            with self.assertRaises(ValueError):
                ab.run_suite(temp, 'python', plan, temp)
            for name in ('..', '../overwrite', 'a/b', ''):
                with self.assertRaises(ValueError):
                    ab.run_suite(temp, 'python', ab.make_plan(['full']), temp, name)

    def test_success_uses_own_parent_and_exports_best_and_final_separately(self):
        self.run_fake_suite(False)

    def test_failure_stops_remaining_arms_and_prevents_silent_restart(self):
        self.run_fake_suite(True)

    def run_fake_suite(self, fail):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            reference = {'train_images': ['train'], 'val_images': ['val'], 'seed': 42, 'fold': 0,
                         'all_csv_sha256': 'a', 'tag_csv_sha256': 'b',
                         'pass1_cache_sha256': 'c', 'sgin_initialization_sha256': 'd'}
            calls = []

            def start(project, python, options, runs_root, label, **kwargs):
                calls.append((label, copy.deepcopy(options), kwargs))
                directory = root / label
                target = directory / 'checkpoints/fold'; target.mkdir(parents=True)
                (target / 'split_manifest.json').write_text(json.dumps(reference))
                (target / 'last').mkdir()
                (target / 'last/trainer_state.pt').write_text('fake, not a torch checkpoint')
                history = [{'epoch': i, 'Val_Avg_Attr_QWK': .8 if i == 1 else .7,
                            'Val_Image_Total_SROCC': .9, 'Val_Tag_F1': .4 if i == 1 else .8}
                           for i in range(1, options['epochs'] + 1)]
                (target / 'epoch_metrics.json').write_text(json.dumps(history))
                return dict(state='failed' if fail else 'completed', exit_code=1 if fail else 0,
                            run_dir=str(directory), manifest=str(directory / 'run.json'))

            plan = ab.make_plan(['full', 'no_visual_bridge'], 2)
            with patch.object(ab, 'active_run', return_value=None), patch.object(ab, 'check_resources', return_value={
                    'reference': reference, 'free_gib': 100}), patch.object(ab, 'start_training', side_effect=start), contextlib.redirect_stdout(io.StringIO()):
                if fail:
                    with self.assertRaises(RuntimeError):
                        ab.run_suite(root, 'python', plan, root)
                    self.assertEqual(len(calls), 1)
                    with self.assertRaises(RuntimeError):
                        ab.run_suite(root, 'python', plan, root)
                    self.assertEqual(len(calls), 1)
                else:
                    record = ab.run_suite(root, 'python', plan, root)
                    self.assertEqual(record['state'], 'completed')
                    self.assertEqual(len(calls), 4)
                    self.assertNotIn('resume-checkpoint', calls[0][1])
                    self.assertNotIn('resume-checkpoint', calls[2][1])
                    for stage1, stage2 in ((0, 1), (2, 3)):
                        self.assertIn(calls[stage1][0], calls[stage2][1]['resume-checkpoint'])
                        self.assertTrue(calls[stage2][1]['freeze-sgin'])
                    rows = ab.export_results(Path(record['directory']), record)
                    self.assertEqual(len(rows['all_epochs']), 4)  # inherited epoch1 counted once per arm
                    self.assertEqual([r['epoch'] for r in rows['fixed_epoch']], [2, 2])
                    self.assertEqual([r['epoch'] for r in rows['score_best']], [1, 1])
                    self.assertAlmostEqual(rows['score_best'][0][SCORE_KEY], 1.7)
                    self.assertTrue((Path(record['directory']) / 'full/epoch2_metrics.json').is_file())
                    ab.run_suite(root, 'python', plan, root)
                    self.assertEqual(len(calls), 4)  # rerun reads finished manifest, never trains again
            self.assertTrue(all(c[2]['in_notebook'] and c[2]['require_swanlab'] for c in calls))

    def test_real_resource_audit_detects_content_changes_and_space(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / 'model'; model.mkdir(); (model / 'config.json').write_text('{}')
            paths = {'model-id': model}
            reference = {'seed': 42, 'fold': 0}
            for option, key in (('all-csv', 'all_csv_sha256'), ('per-defect-csv', 'tag_csv_sha256'),
                                ('pass1-cache', 'pass1_cache_sha256'), ('sgin-checkpoint', 'sgin_initialization_sha256')):
                file = root / option; file.write_text(option)
                paths[option] = file; reference[key] = ab._sha(file)
            paths['img-dir'] = root
            manifest = root / 'split.json'; manifest.write_text(json.dumps(reference))
            plan = ab.make_plan(['full'], paths=paths)
            self.assertGreater(ab.check_resources(plan, root, manifest, 0)['free_gib'], 0)
            with self.assertRaises(RuntimeError):
                ab.check_resources(plan, root, manifest, 10**9)
            paths['per-defect-csv'].write_text('changed')
            with self.assertRaisesRegex(ValueError, 'per-defect-csv'):
                ab.check_resources(plan, root, manifest, 0)


if __name__ == '__main__':
    unittest.main()
