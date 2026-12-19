"""Wait in a visible Notebook for the existing two controls, then one visual epoch."""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

from ablation_experiments import ensure_idle
from experiment_runner import _write, active_run, build_command, run_foreground, start_training
from followup_epoch2_queue import verify_online_login

RUNS_ROOT = Path('/app/trained_models/description21')
PREREQUISITE = RUNS_ROOT / 'followup_queues/semantic_followups_20261218/queue.json'
SOURCE_COMMIT = '4cbac9b1510fabb7c65c95d4bdefbab4cffc974b'
STAGES = ['attribute_gated', 'sgin_graph_only']
QUEUE_NAME = 'sgin_tag_epoch1_20261219'


def options():
    return {'model-id': '/app/model_cache/pretrained/Qwen2.5-VL-7B-Instruct',
            'all-csv': '/workspace/data/csv_data/all.csv',
            'per-defect-csv': '/workspace/data/csv_data/005sketch_stage1_per_defect_train_002.csv',
            'img-dir': '/workspace/data/unpack_5be0a/alter_sketch1',
            'sgin-checkpoint': '/workspace/ckpt/_model_tavar_geye37_nossl_Fold020260308_133317_best_expert.pth',
            'query-cache': str(RUNS_ROOT / 'preflight/sgin_tag_visual_warmup_v1/fixed_tag_queries.pt'),
            'epochs': 1, 'fold': 0, 'seed': 42, 'sgin-lr': 1e-5, 'lr': 8e-5,
            'lambda-tag': .3, 'swanlab-project': 'two_pass_collaborative'}


def check_version(project_dir):
    directory = Path(project_dir).resolve()
    if directory == Path('/workspace/description21'):
        raise ValueError('Use the new isolated snapshot, not a running experiment source directory')
    record = json.loads((directory.parent / 'source_version.json').read_text())
    for name, expected in record['source_sha256'].items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise ValueError('Snapshot changed: ' + name)
    return record


def validate_completed_queue(record, manifest):
    if record['source_commit'] != SOURCE_COMMIT or [s['name'] for s in record['stages']] != STAGES:
        raise ValueError('The prerequisite is not the authorized two-control queue')
    if record['state'] != 'completed' or any(s['state'] != 'completed' for s in record['stages']):
        raise RuntimeError('Both preceding controls must complete successfully')
    for stage in record['stages']:
        root = Path(stage['run_dir'])
        result = json.loads((root / 'result.json').read_text())
        if result.get('state') != 'completed' or result.get('exit_code') != 0:
            raise RuntimeError('A preceding control failed')
        paths = list(root.glob('checkpoints/*/epoch_metrics.json'))
        if len(paths) != 1:
            raise RuntimeError('Preceding epoch history is missing or ambiguous')
        metrics = next(r for r in json.loads(paths[0].read_text()) if int(r['epoch']) == 2)
        if int(metrics['Val_Images']) != 268 or int(metrics['Val_TagRows']) != 6700:
            raise RuntimeError('Preceding control did not finish full validation')
        audit_name = 'sgin_freeze_audit.json' if stage['name'] == 'attribute_gated' else 'sgin_graph_only_audit.json'
        audit = json.loads((paths[0].parent / audit_name).read_text())
        if len(audit['epochs']) != 1 or not audit['epochs'][0]['unchanged']:
            raise RuntimeError('Preceding freeze audit did not pass')
        for path in [paths[0].parent / 'last/grounded_two_pass_heads.pt', root / 'epoch2_metrics.json']:
            if not path.is_file():
                raise RuntimeError('Preceding artifacts have not finished exporting')
    with (Path(manifest).parent / 'comparison.csv').open(encoding='utf-8-sig', newline='') as file:
        if [r['experiment'] for r in csv.DictReader(file)] != [
            'parent_epoch1', 'frozen_sgin_visual03_epoch2', 'semantic_feedback_epoch2', *STAGES]:
            raise RuntimeError('Prerequisite comparison export is incomplete')


def wait_for_current_queue(manifest=PREREQUISITE, runs_root=RUNS_ROOT,
                           timeout_hours=24, poll_seconds=15):
    deadline = time.monotonic() + timeout_hours * 3600
    last_print = -float('inf')
    while time.monotonic() < deadline:
        record = json.loads(Path(manifest).read_text())
        if record['source_commit'] != SOURCE_COMMIT or [s['name'] for s in record['stages']] != STAGES:
            raise ValueError('Prerequisite queue identity changed')
        if record['state'] in ('failed', 'stopped'):
            raise RuntimeError('Preceding queue failed/stopped; the new experiment will not start')
        current = active_run(runs_root)
        if current and current['running'] and current['label'] not in {
                'followup_attribute_gated_f0_s42_to_e2', 'followup_sgin_graph_only_f0_s42_to_e2'}:
            raise RuntimeError('Another training task was inserted; stop this waiting experiment')
        if record['state'] == 'completed':
            validate_completed_queue(record, manifest)
            return record
        if time.monotonic() - last_print >= 60:
            print('等待当前两项对照完整结束：' + ', '.join(
                f"{s['name']}={s['state']}" for s in record['stages']), flush=True)
            last_print = time.monotonic()
        time.sleep(poll_seconds)
    raise TimeoutError('Preceding queue was not complete within 24 hours; no training launched')


def preflight(project_dir, python):
    version = check_version(project_dir)
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(RUNS_ROOT).free < 2 * 1024 ** 3:
        raise RuntimeError('Less than 2 GiB free for warmup artifacts')
    run_foreground(build_command(Path(project_dir), str(python),
        {**options(), 'output-dir': str(RUNS_ROOT / 'preflight/sgin_tag_visual_warmup_v1'),
         'check-inputs-only': True}, entrypoint='train_sgin_tag_warmup.py'), Path(project_dir))
    return version


def run_after_current_queue(project_dir, python):
    version = check_version(project_dir)
    directory = RUNS_ROOT / 'visual_warmup_queues' / QUEUE_NAME
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / 'queue.json'
    record = {'state': 'waiting', 'execution_mode': 'notebook', 'prerequisite': str(PREREQUISITE),
              'source_commit': version['commit'], 'project_dir': str(project_dir), 'options': options(),
              'created_at': dt.datetime.now(dt.timezone.utc).isoformat(),
              'initialization': 'complete_SGIN_expert_plus_fresh_Tag_modules',
              'qwen_transformer_forward': False, 'new_epochs': 1}
    with manifest.open('x', encoding='utf-8') as file:
        json.dump(record, file, ensure_ascii=False, indent=2)
    _write(RUNS_ROOT / 'active_visual_warmup_queue.json', {'manifest': str(manifest)})
    try:
        wait_for_current_queue()
        ensure_idle(RUNS_ROOT)
        preflight(project_dir, python)
        verify_online_login(python)
        record['state'] = 'running'; _write(manifest, record)
        status = start_training(Path(project_dir), str(python), options(), RUNS_ROOT,
            'sgin_tag_visual_warmup_graph_only_f0_s42_e1', env=os.environ.copy(),
            in_notebook=True, require_swanlab=True, entrypoint='train_sgin_tag_warmup.py')
        record.update(state=status['state'], run_dir=status['run_dir'], manifest=status['manifest'])
        if status['state'] != 'completed' or status.get('exit_code') != 0:
            raise RuntimeError('Visual warmup failed/stopped; do not start another stage')
        paths = list(Path(status['run_dir']).glob('checkpoints/*/epoch_metrics.json'))
        history = json.loads(paths[0].read_text())
        if len(history) != 1 or int(history[0]['epoch']) != 1:
            raise RuntimeError('Warmup did not finish exactly one fresh epoch')
        _write(directory / 'epoch1_metrics.json', history[0])
        from experiment_results import update_results
        report = update_results()
        if report['errors']:
            raise RuntimeError('Warmup finished but ledger has conflicts; inspect report_status.json')
        record['ledger_records'] = report['records']
    except BaseException as error:
        record['state'] = 'stopped' if isinstance(error, KeyboardInterrupt) else 'failed'
        record['error_type'] = type(error).__name__
        raise
    finally:
        _write(manifest, record)
    return record
