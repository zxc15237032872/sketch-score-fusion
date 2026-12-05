"""Exercise notebook job handling using real, tiny CPU-only subprocesses."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import experiment_runner as runner


FAKE_TRAINER = '''import argparse, json, pathlib, sys, time
p = argparse.ArgumentParser()
p.add_argument('--delay', type=float, default=0)
p.add_argument('--exit-code', type=int, default=0)
p.add_argument('--output-dir')
args, _ = p.parse_known_args()
print('notebook runner test: 中文路径', flush=True)
time.sleep(args.delay)
if args.output_dir:
    out = pathlib.Path(args.output_dir) / 'fold0_fake'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'epoch_metrics.json').write_text(json.dumps([
        {'epoch': 1, 'Val_Image_Total_RMSE': 4.0},
        {'epoch': 2, 'Val_Image_Total_RMSE': 2.0}]))
raise SystemExit(args.exit_code)
'''


class ExperimentRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="notebook-runner-")
        self.root = Path(self.temp.name)
        self.project = self.root / "中文 code with spaces"
        self.project.mkdir()
        (self.project / "train_two_pass.py").write_text(FAKE_TRAINER, encoding="utf-8")
        self.runs = self.root / "runs"
        self.manifests = []

    def tearDown(self):
        for manifest in self.manifests:
            if runner.run_status(manifest)["running"]:
                runner.request_stop(manifest)
            self.wait(manifest)
        self.temp.cleanup()

    def start(self, **options):
        record = runner.start_training(self.project, sys.executable,
                                       {"no-swanlab": True, **options}, self.runs, "test")
        self.manifests.append(record["manifest"])
        return record

    def wait(self, manifest):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            status = runner.run_status(manifest)
            if not status["running"]:
                # The worker may still be closing its log handle on Windows.
                time.sleep(0.1)
                return status
            time.sleep(0.05)
        self.fail("The tiny test process did not finish")

    def test_arguments_are_not_shell_expanded(self):
        value = "a path; $(not-a-command) & 中文"
        command = runner.build_command(self.project, sys.executable,
                                       {"model-id": value, "no-save": True,
                                        "verify-replay": False, "teacher-checkpoint": None})
        self.assertEqual(command[command.index("--model-id") + 1], value)
        self.assertIn("--no-save", command)
        self.assertNotIn("--verify-replay", command)
        self.assertNotIn("--teacher-checkpoint", command)

    def test_foreground_failure_is_propagated(self):
        command = runner.build_command(self.project, sys.executable, {"exit-code": 7})
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(subprocess.CalledProcessError) as raised:
                runner.run_foreground(command, self.project)
        self.assertEqual(raised.exception.returncode, 7)

    def test_detached_run_keeps_status_metrics_and_utf8_log(self):
        record = self.start()
        status = self.wait(record["manifest"])
        self.assertEqual(status["state"], "completed")
        self.assertEqual(status["exit_code"], 0)
        self.assertIn("中文路径", runner.log_tail(record["manifest"]))
        self.assertEqual(runner.active_run(self.runs)["manifest"], record["manifest"])
        self.assertEqual(runner.experiment_rows(self.runs)[0]["epoch"], 2)
        self.assertEqual(runner.experiment_rows(self.runs)[0]["Val_Image_Total_RMSE"], 2.0)

    def test_duplicate_launch_is_rejected_and_owned_job_can_stop(self):
        record = self.start(delay=10)
        with self.assertRaisesRegex(RuntimeError, "已有训练"):
            self.start(delay=10)
        runner.request_stop(record["manifest"])
        self.assertEqual(self.wait(record["manifest"])["state"], "stopped")

    def test_failed_run_records_nonzero_exit(self):
        record = self.start(**{"exit-code": 9})
        status = self.wait(record["manifest"])
        self.assertEqual(status["state"], "failed")
        self.assertEqual(status["exit_code"], 9)

    def test_credentials_are_not_written_to_manifests(self):
        secret = "test-key-never-write-this-value"
        with patch.dict(os.environ, {"SWANLAB_API_KEY": secret}):
            record = self.start()
        self.wait(record["manifest"])
        self.assertNotIn(secret, Path(record["manifest"]).read_text(encoding="utf-8"))
        self.assertNotIn("SWANLAB_API_KEY", Path(record["manifest"]).read_text(encoding="utf-8"))

    def test_stale_identity_is_not_live_and_unknown_exit_blocks_a_duplicate(self):
        self.runs.mkdir()
        stale = self.runs / "old"
        stale.mkdir()
        manifest = stale / "run.json"
        manifest.write_text(json.dumps({"pid": os.getpid(), "process_identity": "stale",
                                       "label": "old", "options": {}, "run_dir": str(stale)}))
        (self.runs / "active_run.json").write_text(json.dumps({"manifest": str(manifest)}))
        self.assertFalse(runner.active_run(self.runs)["running"])
        runner.request_stop(manifest)
        self.assertFalse((stale / "stop.request").exists())
        with self.assertRaisesRegex(RuntimeError, "没有退出记录"):
            self.start()

    def test_spawn_failure_releases_lock_and_records_failure(self):
        with self.assertRaises(OSError):
            runner.start_training(self.project, str(self.root / "missing-python"),
                                  {"no-swanlab": True}, self.runs, "broken")
        self.assertFalse((self.runs / ".launch.lock").exists())
        self.assertEqual(runner.active_run(self.runs)["state"], "failed")
        record = self.start()
        self.assertEqual(self.wait(record["manifest"])["exit_code"], 0)

    def test_invalid_label_rejected_before_any_process_starts(self):
        with self.assertRaises(ValueError):
            runner.start_training(self.project, sys.executable, {}, self.runs, "../escape")


if __name__ == "__main__":
    unittest.main()
