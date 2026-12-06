"""Check scalar recovery when the cloud cannot accept a log call."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from swanlab_tracking import SwanLabTracker


class TrackingRecoveryTests(unittest.TestCase):
    def test_exact_metrics_are_preserved_before_a_cloud_error(self):
        class BrokenCloud:
            def log(self, *args, **kwargs):
                raise ConnectionError('cloud unavailable')
        with tempfile.TemporaryDirectory() as directory:
            tracker = SwanLabTracker(SimpleNamespace(no_swanlab=True), directory)
            tracker.run = BrokenCloud()
            with self.assertRaises(ConnectionError):
                tracker.log({'loss': 1.23456789, 'missing': float('nan')}, 5, 'train_step')
            event = json.loads((Path(directory) / 'metric_events.jsonl').read_text())
            self.assertEqual(event['step'], 5)
            self.assertEqual(event['metrics']['train_step/loss'], 1.23456789)
            self.assertIsNone(event['metrics']['train_step/missing'])


if __name__ == '__main__':
    unittest.main()
