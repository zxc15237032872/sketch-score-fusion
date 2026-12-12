"""A bounded series executed synchronously inside its visible Notebook cell."""
from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path
import uuid

from experiment_runner import _write, active_run, start_training


def export_comparison(directory, stages, controls):
    rows, sources = [], {}
    for label, path in controls.items():
        history = json.loads(Path(path).read_text(encoding='utf-8'))
        wanted = 1 if label == 'parent_epoch1' else 2
        row = next(r for r in history if int(r['epoch']) == wanted)
        rows.append({'experiment': label, **row})
        sources[label] = str(path)
    for stage in stages:
        if stage['kind'] != 'training' or stage['state'] != 'completed':
            continue
        root = Path(stage['run_dir'])
        files = list(root.glob('checkpoints/**/epoch_metrics.json'))
        if len(files) != 1:
            raise RuntimeError('本轮指标文件数量异常：' + str(files))
        history = json.loads(files[0].read_text(encoding='utf-8'))
        current = next(r for r in history if int(r['epoch']) == 2)
        rows.append({'experiment': stage['label'], **current})
        sources[stage['label']] = str(files[0])
        _write(root / 'epoch2_control_metrics.json', current)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (directory / 'comparison.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fields); writer.writeheader(); writer.writerows(rows)
    _write(directory / 'comparison_sources.json', sources)
    return rows


def run_control_series(project_dir, python, plan, runs_root, controls, env=None):
    """No detached worker; failure/interruption prevents the remaining stages."""
    previous = active_run(runs_root)
    if previous and (previous['running'] or previous['state'] == 'exited_without_result'):
        raise RuntimeError('请先核查已有任务，不能重复启动对照')
    if [s['kind'] for s in plan] != ['evaluation', 'training', 'training']:
        raise ValueError('本次授权为一次只读诊断和两次独立的epoch2')
    parents = [str(s['options'].get('resume-checkpoint')) for s in plan[1:]]
    if parents[0] != parents[1] or parents[0] == 'None':
        raise ValueError('两个训练分支必须独立恢复同一个epoch1断点')
    if any(s['options'].get('epochs') != 2 for s in plan[1:]):
        raise ValueError('每个训练分支只追加一次epoch2')
    stamp = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    directory = Path(runs_root) / 'control_series' / (stamp + '_' + uuid.uuid4().hex[:6])
    directory.mkdir(parents=True)
    record = {'state': 'running', 'created_at': stamp, 'execution_mode': 'notebook',
              'parent_checkpoint': parents[0], 'directory': str(directory),
              'stages': [{**s, 'options': {k: str(v) if isinstance(v, Path) else v
                                          for k, v in s['options'].items()}, 'state': 'pending'} for s in plan],
              'limitations': ['Only Fold0 seed42; no new architecture or extra epochs.',
                              'Text-scope arm changes references; text-loss/overlap metrics across versions are not comparable.',
                              'Inherited epoch1 belongs to the original recipe, not either new treatment.']}
    _write(directory / 'series.json', record)
    _write(Path(runs_root) / 'active_control_series.json', {'manifest': str(directory / 'series.json')})
    print('对照序列状态：' + str(directory / 'series.json'), flush=True)
    stage = None
    try:
        for stage in record['stages']:
            stage['state'] = 'running'
            _write(directory / 'series.json', record)
            print('\n===== ' + stage['label'] + ' =====', flush=True)
            status = start_training(project_dir, python, stage['options'], runs_root,
                                    stage['label'], env=env, require_swanlab=True, in_notebook=True)
            stage.update(state=status['state'], run_dir=status['run_dir'], manifest=status['manifest'])
            if status['state'] != 'completed' or status.get('exit_code') != 0:
                raise RuntimeError('该阶段未正常完成，后续阶段停止')
            if stage['kind'] == 'evaluation':
                paths = list(Path(status['run_dir']).glob('checkpoints/**/feedback_counterfactuals.json'))
                if len(paths) != 1:
                    raise RuntimeError('缺少完整语言反事实诊断结果')
                diagnostic = json.loads(paths[0].read_text(encoding='utf-8'))
                if not diagnostic['matched_replay_verified'] or not diagnostic['sgin_unchanged']:
                    raise RuntimeError('缓存重放或SGIN只读检查失败')
                _write(directory / 'feedback_counterfactuals.json', diagnostic)
            export_comparison(directory, record['stages'], controls)
            _write(directory / 'series.json', record)
        record['state'] = 'completed'
    except BaseException as error:
        record['state'] = 'stopped' if isinstance(error, KeyboardInterrupt) else 'failed'
        record['error_type'] = type(error).__name__
        if stage and stage['state'] == 'running':
            stage['state'] = record['state']
            current = active_run(runs_root)
            if current and current['label'] == stage['label']:
                stage.update(run_dir=current['run_dir'], manifest=current['manifest'])
        raise
    finally:
        _write(directory / 'series.json', record)
    return record
