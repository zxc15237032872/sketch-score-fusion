"""Check that the bounded Notebook queue stops on failure and never chains parents."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from controlled_series import run_control_series


class ControlledSeriesTests(unittest.TestCase):
    def test_success_exports_both_independent_epoch2_rows(self):
        self.run_queue(fail_second=False)

    def test_failure_stops_before_the_second_training_arm(self):
        self.run_queue(fail_second=True)

    def run_queue(self, fail_second):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            control = root / 'control.json'
            metrics = {'Val_Avg_Attr_QWK': .8, 'Val_Image_Total_SROCC': .9}
            control.write_text(json.dumps([{'epoch': epoch, **metrics} for epoch in (1, 2)]))
            plan = [{'label': label, 'kind': kind, 'options': {'epochs': 2, 'resume-checkpoint': 'original_epoch1'}}
                    for label, kind in (('audit', 'evaluation'), ('mode', 'training'), ('scope', 'training'))]
            calls = []

            def start(project, python, options, runs_root, label, **kwargs):
                calls.append((label, dict(options), kwargs))
                directory = root / label
                directory.mkdir()
                if label == 'audit':
                    target = directory / 'checkpoints/eval'; target.mkdir(parents=True)
                    (target / 'feedback_counterfactuals.json').write_text(json.dumps({
                        'matched_replay_verified': True, 'sgin_unchanged': True}))
                elif not fail_second:
                    target = directory / 'checkpoints/fold'; target.mkdir(parents=True)
                    (target / 'epoch_metrics.json').write_text(control.read_text())
                return {'state': 'failed' if fail_second and label == 'mode' else 'completed',
                        'exit_code': 1 if fail_second and label == 'mode' else 0,
                        'run_dir': str(directory), 'manifest': str(directory / 'run.json')}

            with patch('controlled_series.active_run', return_value=None), patch('controlled_series.start_training', side_effect=start):
                if fail_second:
                    with self.assertRaises(RuntimeError):
                        run_control_series(root, 'python', plan, root, {'parent_epoch1': control})
                else:
                    result = run_control_series(root, 'python', plan, root, {'parent_epoch1': control})
                    self.assertEqual(result['state'], 'completed')
                    self.assertTrue((Path(result['directory']) / 'comparison.csv').is_file())
            pointer = json.loads((root / 'active_control_series.json').read_text())
            record = json.loads(Path(pointer['manifest']).read_text())
            self.assertEqual([c[0] for c in calls], ['audit', 'mode'] if fail_second else ['audit', 'mode', 'scope'])
            self.assertTrue(all(c[2]['in_notebook'] and c[2]['require_swanlab'] for c in calls))
            self.assertTrue(all(c[1]['resume-checkpoint'] == 'original_epoch1' for c in calls[1:]))
            if fail_second:
                self.assertEqual(record['state'], 'failed')
                self.assertEqual(record['stages'][2]['state'], 'pending')


if __name__ == '__main__':
    unittest.main()
