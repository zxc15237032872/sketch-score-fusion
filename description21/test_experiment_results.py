"""Result provenance, restart safety and fair resume reporting, without torch."""
import concurrent.futures
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

import experiment_results as results


class ExperimentResultsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.runs = self.root / 'runs'
        self.runs.mkdir()
        self.output = self.root / 'results'

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding='utf-8')

    def make_run(self, name='trial', resumed=True, state='completed', **options):
        run = self.runs / name
        cp = run / 'checkpoints' / 'grounded_fold0'
        config = {'epochs': 2, 'fold': 0, 'seed': 42, **options}
        if resumed:
            config['resume_checkpoint'] = '/parent/last'
        self.write(run / 'run.json', {'label': name, 'options': config})
        if state:
            self.write(run / 'result.json', {'state': state, 'exit_code': 0 if state == 'completed' else 1})
        rows = [{'epoch': 1, 'Val_Avg_Attr_QWK': .81, 'Val_Image_Total_SROCC': .90,
                 'Val_Images': 268, 'Val_TagRows': 6700, 'Val_Tag_F1': .60},
                {'epoch': 2, 'Val_Avg_Attr_QWK': .79, 'Val_Image_Total_SROCC': .89,
                 'Val_Images': 268, 'Val_TagRows': 6700, 'Val_Tag_F1': .75}]
        self.write(cp / 'epoch_metrics.json', rows)
        self.write(cp / 'run_config.json', config)
        if resumed:
            self.write(cp / 'resume_manifest.json', {'completed_epoch': 1})
        return run, cp

    def update(self):
        return results.update_results([self.runs], self.output)

    def test_append_is_idempotent_and_missing_semantic_metric_stays_empty(self):
        self.make_run()
        self.assertEqual(self.update()['added'], 1)
        original = (self.output / 'results.jsonl').read_bytes()
        self.assertEqual(self.update()['added'], 0)
        self.assertEqual((self.output / 'results.jsonl').read_bytes(), original)
        with (self.output / 'experiments.csv').open(encoding='utf-8-sig', newline='') as file:
            row, = list(csv.DictReader(file))
        self.assertEqual(row['Val_Semantic_Tag_F1'], '')
        self.assertEqual(row['best_history_inherited'], 'True')

    def test_resume_has_one_new_epoch_and_does_not_claim_unsaved_weights(self):
        self.make_run()
        status = self.update()
        self.assertEqual(status['new_epoch_rows'], 1)
        self.assertEqual(status['epoch_rows'], 2)
        record = json.loads((self.output / 'results.jsonl').read_text())
        self.assertEqual(record['best_new']['epoch'], 2)
        self.assertEqual(record['best_history']['epoch'], 1)
        self.assertEqual(record['saved_checkpoints'], {})
        with (self.output / 'epoch_metrics.csv').open(encoding='utf-8-sig') as file:
            self.assertEqual([r['epoch_role'] for r in csv.DictReader(file)], ['inherited', 'new'])

    def test_running_failed_and_smoke_are_not_full_completed_runs(self):
        self.make_run('running', state=None)
        self.make_run('failed', state='failed')
        self.make_run('smoke', max_train_steps=1)
        status = self.update()
        self.assertEqual(status['records'], 1)
        self.assertEqual(status['full_validation_runs'], 0)
        self.assertEqual(len(status['states']), 2)

    def test_changed_historical_source_is_flagged_without_replacing_record(self):
        run, cp = self.make_run()
        self.update()
        journal = (self.output / 'results.jsonl').read_bytes()
        rows = results._read(cp / 'epoch_metrics.json')
        rows[-1]['Val_Tag_F1'] = .99
        self.write(cp / 'epoch_metrics.json', rows)
        status = self.update()
        self.assertEqual(len(status['errors']), 1)
        self.assertEqual((self.output / 'results.jsonl').read_bytes(), journal)

    def test_missing_resume_evidence_and_partial_epoch_history_fail_closed(self):
        run, cp = self.make_run()
        (cp / 'resume_manifest.json').unlink()
        self.assertEqual(self.update()['records'], 0)
        self.assertTrue(self.update()['errors'])
        self.write(cp / 'resume_manifest.json', {'completed_epoch': 1})
        self.write(cp / 'epoch_metrics.json', results._read(cp / 'epoch_metrics.json')[:1])
        self.assertEqual(self.update()['records'], 0)

    def test_concurrent_collectors_append_only_once(self):
        self.make_run()
        with concurrent.futures.ThreadPoolExecutor(2) as executor:
            statuses = list(executor.map(lambda _: self.update(), range(2)))
        self.assertEqual(sum(s['added'] for s in statuses), 1)
        self.assertEqual(len((self.output / 'results.jsonl').read_text().splitlines()), 1)

    def test_saved_best_is_not_replaced_by_higher_f1_last(self):
        run, cp = self.make_run()
        self.write(cp / 'best_selection.json', {'epoch': 1})
        for name in ['best', 'last']:
            (cp / name).mkdir()
            (cp / name / 'grounded_two_pass_heads.pt').touch()
        self.update()
        r = json.loads((self.output / 'results.jsonl').read_text())
        self.assertEqual(r['saved_checkpoints']['best']['epoch'], 1)
        self.assertEqual(r['saved_checkpoints']['last']['epoch'], 2)

    def test_live_collector_picks_up_a_later_completed_experiment(self):
        self.make_run('first')
        process = subprocess.Popen([sys.executable, str(Path(results.__file__).resolve()),
                                    '--roots', str(self.runs), '--output', str(self.output),
                                    '--watch', '--interval', '5'],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            def wait_count(count):
                deadline = time.monotonic() + 12
                while time.monotonic() < deadline:
                    path = self.output / 'report_status.json'
                    if path.exists() and results._read(path)['records'] == count:
                        return
                    self.assertIsNone(process.poll(), 'collector exited before reporting')
                    time.sleep(.05)
                self.fail('collector did not append newly completed run')
            wait_count(1)
            self.make_run('second')
            wait_count(2)
            self.assertEqual(results._read(self.output / 'watcher.json')['pid'], process.pid)
        finally:
            process.terminate(); process.wait(timeout=5)

    def test_visual_only_warmup_keeps_distinct_method_and_weight_format(self):
        run, cp = self.make_run(resumed=False, epochs=1,
                               training_kind='sgin_tag_visual_warmup_v1', sgin_graph_only=True)
        self.write(cp / 'epoch_metrics.json', results._read(cp / 'epoch_metrics.json')[:1])
        self.write(cp / 'best_selection.json', {'epoch': 1})
        (cp / 'last').mkdir(); (cp / 'last/sgin_tag_warmup.pt').touch()
        self.update()
        record = json.loads((self.output / 'results.jsonl').read_text())
        self.assertIn('无Qwen前向', record['method'])
        self.assertEqual(record['inherited_through_epoch'], 0)
        self.assertEqual(record['saved_checkpoints']['last']['epoch'], 1)


if __name__ == '__main__':
    unittest.main()
