"""Bounded scheduling and fork checks without importing a model or using a GPU."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import followup_epoch2_queue as Q
from training_resume import validate_resume_options


class FollowupQueueTests(unittest.TestCase):
    def test_two_independent_one_epoch_arms(self):
        plan = Q.make_plan()
        self.assertEqual([s['name'] for s in plan], ['attribute_gated', 'sgin_graph_only'])
        for stage in plan:
            self.assertEqual(stage['options']['epochs'], 2)
            self.assertEqual(stage['options']['resume-checkpoint'], str(Q.PARENT))
            self.assertFalse(stage['options']['no-swanlab'])
        self.assertEqual(plan[0]['options']['lambda-tag'], .15)
        self.assertEqual(plan[1]['options']['lambda-tag'], .3)
        self.assertFalse(plan[1]['options']['freeze-sgin'])

    def test_forks_declare_exact_changes_and_reject_unrelated_changes(self):
        saved = dict(scoring_model='sgin', seed=42, epochs=1, lr=8e-5, lambda_tag=.3,
                     lambda_text=1., warmup_ratio=.01)
        gate = {**saved, 'epochs': 2, 'freeze_sgin': True, 'lambda_tag': .15,
                'lambda_semantic_tag': .15, 'attribute_gated_feedback': True, 'fork_attribute_feedback': True}
        graph = {**saved, 'epochs': 2, 'sgin_graph_only': True, 'fork_sgin_graph_only': True}
        self.assertEqual(set(validate_resume_options(saved, gate)),
                         {'freeze_sgin', 'lambda_tag', 'lambda_semantic_tag', 'attribute_gated_feedback'})
        self.assertEqual(set(validate_resume_options(saved, graph)), {'sgin_graph_only'})
        for recipe in (gate, graph):
            for diff in ({'seed': 43}, {'lambda_text': .2}, {'warmup_ratio': 0}, {'lr': .001},
                         {'fork_semantic_defect': True}, {'fork_freeze_sgin': True}):
                with self.subTest(diff=diff), self.assertRaises(ValueError):
                    validate_resume_options(saved, {**recipe, **diff})
        with self.assertRaises(ValueError):
            validate_resume_options(saved, {**graph, 'freeze_sgin': True})
        with self.assertRaises(ValueError):
            validate_resume_options(saved, {**gate, 'sgin_graph_only': True})

    def test_ordinary_resume_cannot_add_variant_silently(self):
        for stage in Q.make_plan():
            current = {k.replace('-', '_'): v for k, v in stage['options'].items()}
            saved = {**current, 'epochs': 1, 'freeze_sgin': False, 'attribute_gated_feedback': False,
                     'sgin_graph_only': False, 'lambda_tag': .3, 'lambda_semantic_tag': 0.}
            current['fork_attribute_feedback'] = current['fork_sgin_graph_only'] = False
            with self.assertRaises(ValueError): validate_resume_options(saved, current)

    def test_failed_prerequisite_never_proceeds(self):
        status = {'state': 'failed', 'exit_code': 1, 'manifest': str(Q.PREREQUISITE)}
        with patch.object(Q, 'run_status', return_value=status), patch.object(Q, 'active_run', return_value=status), \
                patch.object(Q, 'start_training') as launch:
            with self.assertRaises(RuntimeError): Q.wait_for_prerequisite(Q.PREREQUISITE, '/unused')
            launch.assert_not_called()

    def test_waits_for_notebook_exports_even_after_child_completes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); cp = root / 'checkpoints/grounded/last'; cp.mkdir(parents=True)
            (cp / 'trainer_state.pt').write_bytes(b'preserved')
            (cp.parent / 'epoch_metrics.json').write_text(json.dumps([{'epoch': 1}, {'epoch': 2}]))
            status = {'state': 'completed', 'exit_code': 0, 'run_dir': tmp, 'manifest': str(Q.PREREQUISITE)}
            def pause(seconds):
                (root / 'epoch2_semantic_defect_comparison.csv').write_text('experiment\nparent\ncontrol\nnew\n')
                (root / 'experiment_protocol.json').write_text(json.dumps({'target_epoch': 2}))
                (root / 'parent_audit.json').write_text(json.dumps({'epoch': 1}))
            with patch.object(Q, 'run_status', return_value=status), patch.object(Q, 'active_run', return_value=status), \
                    patch.object(Q.time, 'sleep', side_effect=pause) as sleep:
                self.assertEqual(Q.wait_for_prerequisite(Q.PREREQUISITE, '/unused'), status)
                sleep.assert_called_once()

    def test_foreign_active_task_stops_wait(self):
        with patch.object(Q, 'run_status', return_value={'state': 'running'}), \
                patch.object(Q, 'active_run', return_value={'manifest': '/some/other/run.json'}):
            with self.assertRaises(RuntimeError): Q.wait_for_prerequisite(Q.PREREQUISITE, '/unused')

    def test_timeout_never_launches(self):
        with patch.object(Q, 'run_status', return_value={'state': 'running'}), \
                patch.object(Q, 'active_run', return_value=None), patch.object(Q, 'start_training') as launch:
            with self.assertRaises(TimeoutError): Q.wait_for_prerequisite(Q.PREREQUISITE, '/unused', timeout_hours=0)
            launch.assert_not_called()

    def test_first_stage_failure_prevents_second_and_manifest_is_not_reused(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(Q, 'check_queue_inputs', return_value={'commit': 'test'}), \
                patch.object(Q, 'wait_for_prerequisite', return_value={'run_dir': '/finished'}), \
                patch.object(Q, 'export_comparison'), patch.object(Q, 'ensure_idle'), \
                patch.object(Q, 'verify_online_login'), patch.object(Q, 'run_foreground'), \
                patch.object(Q, 'build_command', return_value=['python', 'check-only']), \
                patch.object(Q, 'start_training', return_value={'state': 'failed', 'exit_code': 1,
                    'run_dir': '/failed', 'manifest': '/failed/run.json'}) as launch:
            with self.assertRaises(RuntimeError): Q.run_followup_queue('/versioned', 'python', tmp)
            self.assertEqual(launch.call_count, 1)
            path = Path(tmp) / 'followup_queues/semantic_followups_20261218/queue.json'
            record = json.loads(path.read_text())
            self.assertEqual(record['state'], 'failed')
            self.assertEqual(record['stages'][1]['state'], 'pending')
            with self.assertRaises(FileExistsError): Q.run_followup_queue('/versioned', 'python', tmp)
            self.assertEqual(launch.call_count, 1)

    def test_success_runs_exactly_two_independent_epoch2s_in_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            statuses = []
            for i, stage in enumerate(Q.make_plan()):
                directory = Path(tmp) / ('run' + str(i)); root = directory / 'checkpoints/grounded'
                root.mkdir(parents=True)
                rows = [{'epoch': e, 'Val_Avg_Attr_QWK': .8, 'Val_Image_Total_SROCC': .9 + e * .0001,
                         'Val_Images': 268, 'Val_TagRows': 6700} for e in (1, 2)]
                (root / 'epoch_metrics.json').write_text(json.dumps(rows))
                audit = 'sgin_freeze_audit.json' if i == 0 else 'sgin_graph_only_audit.json'
                (root / audit).write_text(json.dumps({'epochs': [{'unchanged': True}]}))
                statuses.append({'state': 'completed', 'exit_code': 0, 'run_dir': str(directory),
                                 'manifest': str(directory / 'run.json')})
            with patch.object(Q, 'check_queue_inputs', return_value={'commit': 'test'}), \
                    patch.object(Q, 'wait_for_prerequisite', return_value={'run_dir': '/finished'}), \
                    patch.object(Q, 'export_comparison'), patch.object(Q, 'ensure_idle'), \
                    patch.object(Q, 'verify_online_login'), patch.object(Q, 'run_foreground'), \
                    patch.object(Q, 'build_command', return_value=['python', 'check']), \
                    patch.object(Q, 'start_training', side_effect=statuses) as launch:
                result = Q.run_followup_queue('/versioned', 'python', tmp)
                self.assertEqual(result['state'], 'completed')
                self.assertEqual(launch.call_count, 2)
                for call in launch.call_args_list:
                    self.assertEqual(call.args[2]['epochs'], 2)
                    self.assertEqual(call.args[2]['resume-checkpoint'], str(Q.PARENT))
                    self.assertTrue(call.kwargs['in_notebook'])
                    self.assertTrue(call.kwargs['require_swanlab'])


if __name__ == '__main__': unittest.main()
