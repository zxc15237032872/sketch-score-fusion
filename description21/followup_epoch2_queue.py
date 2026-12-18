"""Visible Notebook queue: wait for the existing run, then two independent epoch2s.

No worker, model import, fixed-time overlap, retries, or implicit extra epochs.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from ablation_experiments import common_options, ensure_idle
from checkpoint_selection import SELECTION_RULE, best_epoch
from experiment_presets import experiment_options
from experiment_runner import _write, active_run, build_command, run_foreground, run_status, start_training

PARENT = Path('/workspace/runs/description21/sgin_qwen_qformer_full_sgin_aligned_v2_f0_s42_20261206_232148_f6d977/checkpoints/grounded_fold0_20261206_232207/last')
PREREQUISITE = Path('/app/trained_models/description21/sgin_qwen_qformer_semantic_defect_frozen_sgin_full_sgin_aligned_v2_f0_s42_resume_to_e2_20261218_195835_9f6db7/run.json')
CONTROL = Path('/workspace/runs/description21/sgin_qwen_qformer_frozen_sgin_full_sgin_aligned_v2_f0_s42_resume_to_e2_20261212_084235_566b78/checkpoints/grounded_fold0_20261212_084255/epoch_metrics.json')
STAGE_NAMES = ('attribute_gated', 'sgin_graph_only')


def make_plan():
    base = {**common_options(), **experiment_options('full'), 'epochs': 2,
            'warmup-ratio': .01, 'resume-checkpoint': str(PARENT)}
    gated = {**base, 'freeze-sgin': True, 'lambda-tag': .15, 'lambda-semantic-tag': .15,
             'attribute-gated-feedback': True, 'fork-attribute-feedback': True}
    graph = {**base, 'freeze-sgin': False, 'lambda-tag': .3, 'lambda-semantic-tag': 0.,
             'sgin-graph-only': True, 'fork-sgin-graph-only': True}
    return [{'name': name, 'options': options} for name, options in zip(STAGE_NAMES, (gated, graph))]


def _root(run_dir):
    files = list(Path(run_dir).glob('checkpoints/**/epoch_metrics.json'))
    if len(files) != 1:
        raise RuntimeError('没有唯一的完整逐轮指标：' + str(run_dir))
    return files[0].parent


def check_queue_inputs(project_dir, runs_root, prerequisite=PREREQUISITE):
    project = Path(project_dir).resolve()
    # This directory is an immutable snapshot, separate from the currently running code.
    if project == Path('/workspace/description21').resolve():
        raise ValueError('后续代码必须位于独立版本目录，不能覆盖正在运行的入口')
    version = json.loads((project.parent / 'source_version.json').read_text())
    for name, digest in version['source_sha256'].items():
        if hashlib.sha256((project / name).read_bytes()).hexdigest() != digest:
            raise ValueError('独立版本源码被改动：' + name)
    for path in (PARENT / 'grounded_two_pass_heads.pt', PARENT / 'trainer_state.pt',
                 PARENT / 'adapter_config.json', Path(prerequisite), CONTROL):
        if not path.is_file(): raise FileNotFoundError(path)
    common = common_options()
    for key in ('model-id', 'per-defect-csv', 'all-csv', 'img-dir', 'pass1-cache', 'sgin-checkpoint'):
        if not Path(common[key]).exists(): raise FileNotFoundError(common[key])
    reference = json.loads((PARENT.parent / 'split_manifest.json').read_text())
    for option, digest in (('all-csv', 'all_csv_sha256'), ('per-defect-csv', 'tag_csv_sha256'),
                           ('pass1-cache', 'pass1_cache_sha256')):
        if hashlib.sha256(Path(common[option]).read_bytes()).hexdigest() != reference[digest]:
            raise ValueError('数据或Pass1缓存与原epoch1不同：' + option)
    root = Path(runs_root); root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < 30 * 2**30:
        raise RuntimeError('可用空间少于30GiB，停止队列')
    print('独立源码版本：' + version['commit'] + '；可用GiB：' + str(round(shutil.disk_usage(root).free / 2**30, 2)), flush=True)
    return version


def verify_online_login(python):
    code = "import os,swanlab; swanlab.merge_settings(swanlab.Settings(interactive=False)); swanlab.login(api_key=os.environ.get('SWANLAB_API_KEY'),save=True)"
    result = subprocess.run([str(python), '-c', code], env=os.environ.copy(),
                            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
    if result.returncode:
        raise RuntimeError('SwanLab认证未通过，不启动后续训练')


def wait_for_prerequisite(manifest, runs_root, timeout_hours=12, poll_seconds=15):
    """Wait for process completion AND the calling Notebook's final CSV export."""
    deadline = time.monotonic() + timeout_hours * 3600
    last_report = -float('inf')
    expected = Path(manifest).resolve()
    while True:
        status = run_status(expected)
        latest = active_run(runs_root)
        if latest and Path(latest['manifest']).resolve() != expected:
            raise RuntimeError('等待期间出现其他实验，停止队列以免错误接续')
        if status['state'] in ('failed', 'stopped', 'exited_without_result'):
            raise RuntimeError('前置实验未正常结束，后续两项不启动')
        if status['state'] == 'completed':
            if status.get('exit_code') != 0:
                raise RuntimeError('前置实验退出码非零')
            directory = Path(status['run_dir'])
            exports = ('epoch2_semantic_defect_comparison.csv', 'experiment_protocol.json', 'parent_audit.json')
            if all((directory / name).is_file() for name in exports):
                protocol = json.loads((directory / 'experiment_protocol.json').read_text())
                parent = json.loads((directory / 'parent_audit.json').read_text())
                if protocol['target_epoch'] != 2 or parent['epoch'] != 1:
                    raise RuntimeError('前置Notebook导出的协议不符合本次任务')
                with (directory / exports[0]).open(encoding='utf-8-sig', newline='') as file:
                    comparison = list(csv.DictReader(file))
                if len(comparison) != 3:
                    raise RuntimeError('前置Notebook的比较CSV未完整导出')
                root = _root(directory)
                rows = json.loads((root / 'epoch_metrics.json').read_text())
                if [int(r['epoch']) for r in rows] != [1, 2]:
                    raise RuntimeError('前置实验并非累计epoch2完整结束')
                if not (root / 'last/trainer_state.pt').is_file():
                    raise RuntimeError('前置完整last缺失')
                print('前置epoch2训练、验证、保存和Notebook导出均已完成。', flush=True)
                return status
        if time.monotonic() >= deadline:
            raise TimeoutError('等待前置实验超过期限，未启动后续实验')
        if time.monotonic() - last_report >= 60:
            print(dt.datetime.now().isoformat(timespec='seconds') + ' 等待当前epoch2完成及比较表导出；后续任务未启动。', flush=True)
            last_report = time.monotonic()
        time.sleep(poll_seconds)


def export_comparison(directory, record, prerequisite_dir):
    sources = {'parent_epoch1': (PARENT.parent / 'epoch_metrics.json', 1),
               'frozen_sgin_visual03_epoch2': (CONTROL, 2),
               'semantic_feedback_epoch2': (_root(prerequisite_dir) / 'epoch_metrics.json', 2)}
    for stage in record['stages']:
        if stage['state'] == 'completed':
            sources[stage['name']] = (_root(stage['run_dir']) / 'epoch_metrics.json', 2)
    rows = []
    for name, (path, wanted) in sources.items():
        history = json.loads(Path(path).read_text())
        row = next(r for r in history if int(r['epoch']) == wanted)
        rows.append({'experiment': name, **row})
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (Path(directory) / 'comparison.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    _write(Path(directory) / 'comparison_sources.json', {n: str(p) for n, (p, e) in sources.items()})
    return rows


def run_followup_queue(project_dir, python, runs_root, suite_name='semantic_followups_20261218',
                       prerequisite=PREREQUISITE, timeout_hours=12):
    if suite_name != 'semantic_followups_20261218' or Path(prerequisite).resolve() != PREREQUISITE.resolve():
        raise ValueError('本队列只允许已确认的当前实验及两项方案')
    plan = make_plan()
    version = check_queue_inputs(project_dir, runs_root, prerequisite)
    directory = Path(runs_root) / 'followup_queues' / suite_name
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / 'queue.json'
    record = {'state': 'waiting', 'execution_mode': 'notebook', 'prerequisite': str(prerequisite),
              'parent_checkpoint': str(PARENT), 'selection_rule': SELECTION_RULE,
              'source_commit': version['commit'], 'project_dir': str(project_dir),
              'created_at': dt.datetime.now(dt.timezone.utc).isoformat(),
              'stages': [{**s, 'state': 'pending'} for s in plan]}
    with manifest.open('x', encoding='utf-8') as file:
        json.dump(record, file, ensure_ascii=False, indent=2)
    _write(Path(runs_root) / 'active_followup_queue.json', {'manifest': str(manifest)})
    stage = None
    try:
        prerequisite_status = wait_for_prerequisite(prerequisite, runs_root, timeout_hours)
        record['state'] = 'running'; _write(manifest, record)
        export_comparison(directory, record, prerequisite_status['run_dir'])
        for stage in record['stages']:
            ensure_idle(runs_root)
            check_queue_inputs(project_dir, runs_root, prerequisite)
            verify_online_login(python)
            run_foreground(build_command(project_dir, python,
                {**stage['options'], 'check-resume-only': True}), project_dir)
            stage['state'] = 'running'; _write(manifest, record)
            print('\n开始独立方案：' + stage['name'] + '；从原epoch1追加唯一epoch2。', flush=True)
            status = start_training(Path(project_dir), str(python), stage['options'], Path(runs_root),
                                   'followup_' + stage['name'] + '_f0_s42_to_e2',
                                   env=os.environ.copy(), require_swanlab=True, in_notebook=True)
            stage.update(state=status['state'], run_dir=status['run_dir'], manifest=status['manifest'])
            if status['state'] != 'completed' or status.get('exit_code') != 0:
                raise RuntimeError('当前方案失败/中断，后续方案停止')
            root = _root(status['run_dir'])
            history = json.loads((root / 'epoch_metrics.json').read_text())
            current = next(r for r in history if int(r['epoch']) == 2)
            if int(current['Val_Images']) != 268 or int(current['Val_TagRows']) != 6700:
                raise RuntimeError('后续实验未完整验证')
            audit_file = 'sgin_freeze_audit.json' if stage['name'] == 'attribute_gated' else 'sgin_graph_only_audit.json'
            audit = json.loads((root / audit_file).read_text())
            if len(audit['epochs']) != 1 or not audit['epochs'][0]['unchanged']:
                raise RuntimeError('冻结审计未通过')
            _write(Path(status['run_dir']) / 'epoch2_metrics.json', current)
            _write(Path(status['run_dir']) / 'best_summary.json', best_epoch(history))
            with (Path(status['run_dir']) / 'epochs1_2_metrics.csv').open('w', encoding='utf-8-sig', newline='') as file:
                fields = list(dict.fromkeys(k for r in history for k in r))
                writer = csv.DictWriter(file, fieldnames=fields); writer.writeheader(); writer.writerows(history)
            export_comparison(directory, record, prerequisite_status['run_dir'])
            _write(manifest, record)
        record['state'] = 'completed'
    except BaseException as error:
        record['state'] = 'stopped' if isinstance(error, KeyboardInterrupt) else 'failed'
        record['error_type'] = type(error).__name__
        if stage is not None and stage['state'] == 'running':
            stage['state'] = record['state']
        raise
    finally:
        _write(manifest, record)
    return record
