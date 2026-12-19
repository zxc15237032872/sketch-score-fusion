"""The next experiment must wait for both controls and must never extend training."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import visual_warmup_queue as queue


class VisualWarmupQueueTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = self.root / 'queue.json'

    def record(self, state):
        return {'source_commit': queue.SOURCE_COMMIT, 'state': state,
                'stages': [{'name': n, 'state': state, 'run_dir': str(self.root / n)} for n in queue.STAGES]}

    def write(self, record):
        self.manifest.write_text(json.dumps(record))

    def completed(self):
        record = self.record('completed')
        for stage in record['stages']:
            run = Path(stage['run_dir']); cp = run / 'checkpoints' / 'grounded_fold0'
            cp.mkdir(parents=True)
            (run / 'result.json').write_text(json.dumps({'state': 'completed', 'exit_code': 0}))
            (run / 'epoch2_metrics.json').write_text('{}')
            (cp / 'epoch_metrics.json').write_text(json.dumps([{'epoch': 2, 'Val_Images': 268, 'Val_TagRows': 6700}]))
            name = 'sgin_freeze_audit.json' if stage['name'] == 'attribute_gated' else 'sgin_graph_only_audit.json'
            (cp / name).write_text(json.dumps({'epochs': [{'unchanged': True}]}))
            (cp / 'last').mkdir(); (cp / 'last/grounded_two_pass_heads.pt').touch()
        with (self.root / 'comparison.csv').open('w', newline='') as file:
            writer = csv.writer(file); writer.writerow(['experiment'])
            writer.writerows([[n] for n in ['parent_epoch1', 'frozen_sgin_visual03_epoch2',
                                            'semantic_feedback_epoch2', *queue.STAGES]])
        self.write(record)
        return record

    def test_plan_is_one_fresh_expert_initialized_epoch(self):
        options = queue.options()
        self.assertEqual(options['epochs'], 1)
        self.assertNotIn('resume-checkpoint', options)
        self.assertNotIn('lambda-text', options)
        self.assertEqual(options['lambda-tag'], .3)
        self.assertIn('best_expert', options['sgin-checkpoint'])

    def test_both_completed_and_full_exports_are_required(self):
        record = self.completed()
        queue.validate_completed_queue(record, self.manifest)
        (self.root / 'sgin_graph_only/epoch2_metrics.json').unlink()
        with self.assertRaises(RuntimeError):
            queue.validate_completed_queue(record, self.manifest)

    def test_failed_prerequisite_stops_without_launching(self):
        self.write(self.record('failed'))
        with patch.object(queue, 'start_training') as launch:
            with self.assertRaises(RuntimeError):
                queue.wait_for_current_queue(self.manifest, self.root)
            launch.assert_not_called()

    def test_completed_queue_does_not_imply_successful_child_process(self):
        record = self.completed()
        (self.root / 'attribute_gated/result.json').write_text(json.dumps({'state': 'failed', 'exit_code': 1}))
        with self.assertRaises(RuntimeError):
            queue.validate_completed_queue(record, self.manifest)

    def test_foreign_task_inserted_stops_waiter(self):
        self.write(self.record('running'))
        with patch.object(queue, 'active_run', return_value={'running': True, 'label': 'unrelated'}):
            with self.assertRaisesRegex(RuntimeError, 'inserted'):
                queue.wait_for_current_queue(self.manifest, self.root)

    def test_waiter_only_returns_after_successful_full_export(self):
        complete = self.completed()
        self.write(self.record('running'))
        with patch.object(queue, 'active_run', return_value=None), \
             patch.object(queue.time, 'sleep', side_effect=lambda _: self.write(complete)):
            result = queue.wait_for_current_queue(self.manifest, self.root, poll_seconds=.001)
        self.assertEqual(result['state'], 'completed')

    def test_partial_validation_cannot_unblock_next_experiment(self):
        record = self.completed()
        path = self.root / 'attribute_gated/checkpoints/grounded_fold0/epoch_metrics.json'
        path.write_text(json.dumps([{'epoch': 2, 'Val_Images': 2, 'Val_TagRows': 50}]))
        with self.assertRaises(RuntimeError):
            queue.validate_completed_queue(record, self.manifest)


if __name__ == '__main__':
    unittest.main()
