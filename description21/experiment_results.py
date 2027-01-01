"""Persistent results journal and readable views; standard library only, no training."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import time
import uuid

from checkpoint_selection import best_epoch, with_selection_metrics

DEFAULT_ROOTS = ('/workspace/runs/description21', '/app/trained_models/description21')
DEFAULT_OUTPUT = Path(DEFAULT_ROOTS[1]) / 'experiment_results'
KEYS = ('Val_Avg_Attr_QWK', 'Val_Image_Total_SROCC', 'Val_Selection_Score',
        'Val_Image_Total_RMSE', 'Val_Tag_F1', 'Val_Tag_Macro_F1', 'Val_Tag_Macro_AP',
        'Val_Semantic_Tag_F1', 'Val_Semantic_Tag_Macro_F1', 'Val_Semantic_Tag_Macro_AP')
CONFIG_KEYS = ('fold seed epochs sgin_init sgin_checkpoint ssl_backbone resume_checkpoint '
               'freeze_sgin freeze_sgin_backbone sgin_graph_only sgin_frozen_eval '
               'attribute_gated_feedback lambda_text lambda_tag lambda_semantic_tag '
               'disable_language_feedback disable_visual_bridge sgin_lr lr '
               'sgin_train_augmentation batch_size gradient_accumulation_steps '
               'scheduler_type warmup_ratio per_defect_csv all_csv img_dir '
               'max_train_steps max_val_batches eval_checkpoint training_kind visual_warmup_checkpoint visual_ablation visual_loss_ablation '
               'selection_policy classification_initial_epoch').split()


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def _json(value):
    return json.dumps(_clean(value), ensure_ascii=False, allow_nan=False, sort_keys=True)


def _atomic(path, text):
    path = Path(path)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temporary.write_text(text, encoding='utf-8')
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def _lock(path, blocking=True):
    """OS-released lock: a reporter crash never leaves a stale exclusive lock."""
    with Path(path).open('a+b') as file:
        if os.name == 'nt':
            import msvcrt
            file.seek(0, os.SEEK_END)
            if file.tell() == 0:
                file.write(b'0'); file.flush()
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(file, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        try:
            yield
        finally:
            if os.name == 'nt':
                file.seek(0); msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(file, fcntl.LOCK_UN)


def _method(config, name):
    if config.get('training_kind') == 'qwen_native_defect_baseline_v1':
        return '原生Qwen缺陷单任务对照（零样本＋LoRA固定第5轮）'
    if config.get('visual_loss_ablation'):
        label = {'no_text_ce': '去联合文本CE', 'no_tag_bce': '去联合Tag BCE'}[config['visual_loss_ablation']]
        return '视觉epoch4损失消融：' + label + '（冻结SGIN）'
    if config.get('visual_ablation'):
        label = {'no_A': '去A桥', 'no_B': '去B桥', 'no_AB': '去A/B桥'}[config['visual_ablation']]
        return '视觉epoch4模块消融：' + label + '（冻结SGIN）'
    if config.get('visual_warmup_checkpoint'):
        return '视觉epoch4迁移Qwen联合阶段（冻结SGIN）'
    if config.get('training_kind') == 'sgin_tag_visual_warmup_v1':
        if config.get('resume_checkpoint'):
            return 'SGIN图网络＋Tag视觉续训（无Qwen前向）'
        return 'SGIN图网络＋Tag单轮预热（无Qwen前向）'
    if config.get('attribute_gated_feedback'):
        return '属性选择与门控A桥（视觉/语义双监督）'
    if config.get('sgin_graph_only'):
        return 'SGIN仅图网络训练'
    if config.get('lambda_semantic_tag', 0) > 0:
        return 'Qwen反馈表征缺陷监督'
    if config.get('sgin_init') == 'sketchsiam':
        return 'SketchSiam骨干起训（全SGIN训练）'
    if config.get('freeze_sgin_backbone'):
        return '仅冻结ResNet'
    if 'text_scope' in name:
        return '负例描述范围修正'
    if config.get('sgin_frozen_eval'):
        return '冻结SGIN并固定eval'
    if config.get('freeze_sgin'):
        return '冻结SGIN、保留训练Dropout'
    if config.get('lambda_text', 1) != 1:
        return '文本损失权重=' + str(config['lambda_text'])
    return '原配方（SGIN参与训练）' if 'aligned_v2' in name else '早期配方（不同协议）'


def collect_run(manifest):
    """Read only completed jobs; inherited history is explicitly marked."""
    manifest = Path(manifest).resolve()
    root = manifest.parent
    result = _read(root / 'result.json')
    if result.get('state') != 'completed' or result.get('exit_code') != 0:
        return None
    record = _read(manifest)
    candidates = list(root.glob('checkpoints/*/epoch_metrics.json'))
    if not candidates:
        return None  # Read-only diagnostics have no trained epoch history.
    if len(candidates) != 1:
        raise ValueError('多个epoch_metrics，不能猜测所属训练：' + str(root))
    metrics_path = candidates[0]
    cp = metrics_path.parent
    config = {k.replace('-', '_'): v for k, v in record.get('options', {}).items()}
    if (cp / 'run_config.json').is_file():
        config.update(_read(cp / 'run_config.json'))  # Actual parser defaults, not guesses.
    config = {k: config[k] for k in CONFIG_KEYS if k in config}
    resume = _read(cp / 'resume_manifest.json') if (cp / 'resume_manifest.json').is_file() else {}
    if config.get('resume_checkpoint') and not resume:
        raise ValueError('续训缺少resume_manifest，不能区分继承轮次：' + str(root))
    completed = int(resume.get('completed_epoch', 0))
    history = [with_selection_metrics(r) for r in _read(metrics_path)]
    epochs = [int(r['epoch']) for r in history]
    if len(epochs) != len(set(epochs)) or epochs != sorted(epochs):
        raise ValueError('轮次重复或顺序错误：' + str(root))
    new = [r for r in history if int(r['epoch']) > completed]
    if not new:
        raise ValueError('完成记录中没有本次新增轮次：' + str(root))
    target = config.get('epochs')
    if target is not None and int(new[-1]['epoch']) != int(target):
        raise ValueError('正常结束记录与累计目标轮次不一致：' + str(root))
    split = _read(cp / 'split_manifest.json') if (cp / 'split_manifest.json').is_file() else {}
    full = (not config.get('max_train_steps', 0) and not config.get('max_val_batches', 0)
            and all(int(r.get('Val_Images', -1)) == 268 and
                    int(r.get('Val_TagRows', -1)) == 6700 for r in new)
            and config.get('fold') == 0 and config.get('seed') == 42)
    best = best_epoch(history)
    selection = _read(cp / 'best_selection.json') if (cp / 'best_selection.json').is_file() else {}
    saved = {}
    classification_only = config.get('training_kind') == 'qwen_native_defect_baseline_v1'
    if classification_only:
        if config.get('selection_policy') != 'fixed_epoch5' or config.get('classification_initial_epoch') != 0:
            raise ValueError('Independent classification baseline must keep its declared fixed epoch5 protocol')
        if epochs != [0,1,2,3,4,5] or best is not None:
            raise ValueError('Expected zero-shot evaluation0 and five nonscoring training epochs')
    weight_name = ('qwen_defect_state.pt' if classification_only else
                   ('sgin_tag_warmup.pt' if config.get('training_kind') == 'sgin_tag_visual_warmup_v1'
                    else 'grounded_two_pass_heads.pt'))
    # The saved best may be inherited; a metric row alone does not prove a weight exists.
    for label, epoch in [('last', int(new[-1]['epoch'])), ('best', selection.get('epoch'))]:
        path = cp / label
        extra_complete = (not classification_only or all((path / filename).is_file() for filename in
                           ('adapter_config.json','adapter_model.safetensors','trainer_state.pt')))
        if epoch is not None and (path / weight_name).is_file() and extra_complete:
            saved[label] = {'epoch': int(epoch), 'path': str(path)}
    evidence = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (manifest, root / 'result.json', metrics_path,
                          cp / 'resume_manifest.json', cp / 'split_manifest.json',
                          cp / 'run_config.json', cp / 'best_selection.json') if p.is_file()}
    swa = _read(cp / 'swanlab_status.json') if (cp / 'swanlab_status.json').is_file() else {}
    return _clean({'run_id': str(root), 'label': record.get('label', root.name),
                   'method': _method(config, root.name), 'created_at': record.get('created_at'),
                   'finished_at': result.get('finished_at'), 'state': 'completed',
                   'scope': ('classification_only_fold0_seed42' if classification_only else
                             ('full_fold0_seed42' if full else 'smoke_or_other_protocol')),
                   'config': config, 'parent_checkpoint': config.get('resume_checkpoint') or config.get('visual_warmup_checkpoint'),
                   'inherited_through_epoch': completed, 'history': history,
                   'last_new': new[-1], 'best_new': best_epoch(new), 'best_history': best,
                   'saved_checkpoints': saved, 'swanlab_url': swa.get('url'),
                   'metrics_source': str(metrics_path), 'evidence_sha256': evidence,
                   'split_hashes': {k: v for k, v in split.items() if k.endswith('_sha256')}})


def _csv(rows, fields):
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction='ignore')
    writer.writeheader(); writer.writerows(rows)
    return '\ufeff' + output.getvalue()  # Excel Chinese text support.


def _fmt(value):
    return '—' if value is None else f'{value:.6f}'


def render_views(output, records, states, errors):
    overview, epochs = [], []
    lines = ['# 实验结果总览', '',
             '每次实验正常结束后自动追加到 results.jsonl；本页和 CSV 从历史记录生成。',
             '选模规则：五属性平均 QWK + 总分 SROCC，越高越好。RMSE 越低越好。',
             'F1 为缺陷分类指标；视觉头与语义头分别记录，缺失项留空，不表示生成文本质量。',
             '续训继承轮次不是本次新结果；不把不同分支当成独立重复试验。', '',
             '## 完整 Fold0 / seed42 实验', '',
             '| 编号 | 方案 | 新增轮次 | 表中轮次 | 平均QWK | 总分SROCC | 联合指标 | RMSE | 视觉F1 | 语义F1 | 本次联合最佳轮次 | 历史best轮次 |',
             '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for index, record in enumerate(records, 1):
        ident = f'R{index:03d}'
        last, best = record['last_new'], record['best_new']
        first = record['inherited_through_epoch'] + 1
        row = {'id': ident, 'label': record['label'], 'method': record['method'], 'scope': record['scope'],
               'new_epochs': f"{first}-{int(last['epoch'])}", 'epoch': int(last['epoch']),
               'best_new_epoch': int(best['epoch']) if best else None,
               'best_history_epoch': int(record['best_history']['epoch']) if record['best_history'] else None,
               'best_history_inherited': bool(record['best_history'] and int(record['best_history']['epoch']) < first),
               'run_dir': record['run_id'], 'metrics_source': record['metrics_source'],
               'parent_checkpoint': record['parent_checkpoint'], 'swanlab_url': record['swanlab_url'],
               'finished_at': record['finished_at'],
               'last_checkpoint': record['saved_checkpoints'].get('last', {}).get('path'),
               'best_checkpoint': record['saved_checkpoints'].get('best', {}).get('path'),
               **{k: last.get(k) for k in KEYS},
               **{'best_new_' + k: best.get(k) if best else None for k in KEYS},
               **{'config_' + k: v for k, v in record['config'].items()}}
        overview.append(row)
        for metrics in record['history']:
            epochs.append({'id': ident, 'run_dir': record['run_id'], 'method': record['method'],
                           'scope': record['scope'],
                           'epoch_role': ('initial_evaluation' if record['scope']=='classification_only_fold0_seed42' and int(metrics['epoch'])==0
                                          else ('inherited' if int(metrics['epoch']) < first else 'new')),
                           **metrics})
        if record['scope'] == 'full_fold0_seed42':
            vals = [ident, record['method'], row['new_epochs'], str(row['epoch'])]
            vals += [_fmt(last.get(k)) for k in (KEYS[0], KEYS[1], KEYS[2], KEYS[3], KEYS[4], KEYS[7])]
            vals += [str(row['best_new_epoch']), str(row['best_history_epoch']) + ('（继承）' if row['best_history_inherited'] else '')]
            lines.append('| ' + ' | '.join(vals) + ' |')
    lines += ['', '上表统一展示每次运行的最后一个新增 epoch；不是按 F1 挑选。',
              '各轮完整指标见 [epoch_metrics.csv](epoch_metrics.csv)；本次联合最佳指标和权重是否保留见下方对应记录。',
              '相同划分不代表只改变一个变量；初始化、冻结、损失及数据版本见配置和原始路径。', '', '## 运行状态', '']
    classification_records=[r for r in records if r['scope']=='classification_only_fold0_seed42']
    if classification_records:
        lines[-2:] = ['', '## 独立缺陷识别对照（没有评分输出）', '',
                      '固定第5轮，不按验证F1挑轮；零样本epoch0是初始评估，不是已训练轮次。评分指标留空。', '',
                      '| 方案 | 零样本F1 | 第5轮F1 | 第5轮Macro F1 | 第5轮Macro AP |',
                      '|---|---:|---:|---:|---:|']
        for r in classification_records:
            initial=next(x for x in r['history'] if int(x['epoch'])==0);last=r['last_new']
            lines.append('| '+r['method']+' | '+' | '.join(_fmt(v) for v in
                         [initial.get('Val_Tag_F1'),last.get('Val_Tag_F1'),last.get('Val_Tag_Macro_F1'),last.get('Val_Tag_Macro_AP')])+' |')
        lines += ['', '## 运行状态', '']
    for state in states:
        lines.append(f"- `{state['run_id']}`：{state['state']}。")
    if not states:
        lines.append('扫描范围内的运行均已有结束记录。')
    lines += ['', '## 每次实验的来源与本次最佳结果', '']
    for row, record in zip(overview, records):
        best = record['best_new']
        lines += [f"### {row['id']} · {record['method']}", '',
                  f"- 范围：`{record['scope']}`；本次新增 {row['new_epochs']}；结束时间：{record['finished_at']}。",
                  f"- 运行目录：`{record['run_id']}`。",
                  f"- 原始逐轮指标：`{record['metrics_source']}`。",
                  f"- 父断点：`{record['parent_checkpoint'] or '无（从初始化开始）'}`。"]
        if best:
            lines.append(f"- 本次评分联合最佳：epoch {int(best['epoch'])}，QWK {_fmt(best.get(KEYS[0]))}，SROCC {_fmt(best.get(KEYS[1]))}，联合 {_fmt(best.get(KEYS[2]))}，视觉F1 {_fmt(best.get(KEYS[4]))}，语义F1 {_fmt(best.get(KEYS[7]))}。")
        for name, weight in record['saved_checkpoints'].items():
            lines.append(f"- 已保留 {name}：epoch {weight['epoch']}，`{weight['path']}`。")
        lines.append('- 其余轮次仅有指标不代表保留了对应完整权重。')
        lines.append('- 实际配置：`' + _json(record['config']) + '`。')
        if record['swanlab_url']:
            lines.append(f"- [SwanLab]({record['swanlab_url']})。")
        lines.append('')
    lines += ['## 未归档或读取异常', ''] + ([f'- {e}' for e in errors] or ['无。'])
    fixed = ['id', 'method', 'scope', 'new_epochs', 'epoch', *KEYS,
             'best_new_epoch', 'best_history_epoch', 'best_history_inherited',
             'run_dir', 'metrics_source', 'parent_checkpoint', 'swanlab_url']
    _atomic(output / 'experiments.csv', _csv(overview, list(dict.fromkeys(fixed + [k for r in overview for k in r]))))
    fixed_epochs = ['id', 'run_dir', 'method', 'scope', 'epoch_role', 'epoch', *KEYS]
    _atomic(output / 'epoch_metrics.csv', _csv(epochs, list(dict.fromkeys(fixed_epochs + [k for r in epochs for k in r]))))
    _atomic(output / 'EXPERIMENT_RESULTS.md', '\n'.join(lines) + '\n')


def update_results(roots=DEFAULT_ROOTS, output=DEFAULT_OUTPUT):
    output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=True)
    with _lock(output / '.ledger.lock'):
        journal = output / 'results.jsonl'
        records = [json.loads(line) for line in journal.read_text(encoding='utf-8').splitlines()] if journal.exists() else []
        known = {r['run_id']: r for r in records}
        errors, states, added = [], [], 0
        manifests = sorted({p.resolve() for root in roots for p in Path(root).glob('*/run.json')})
        for manifest in manifests:
            try:
                result_path = manifest.parent / 'result.json'
                if not result_path.is_file():
                    states.append({'run_id': str(manifest.parent), 'state': '尚无结束记录'})
                    continue
                result = _read(result_path)
                if result.get('state') != 'completed' or result.get('exit_code') != 0:
                    states.append({'run_id': str(manifest.parent), 'state': result.get('state', 'unknown')})
                    continue
                current = collect_run(manifest)
                if current is None:
                    states.append({'run_id': str(manifest.parent), 'state': '非训练轮次记录（未混入指标表）'})
                    continue
                prior = known.get(current['run_id'])
                if prior is not None:
                    if _json(prior) != _json(current):
                        errors.append('历史来源发生变化，保留原归档并要求核查：' + current['run_id'])
                    continue
                with journal.open('a', encoding='utf-8', newline='\n') as file:
                    file.write(_json(current) + '\n'); file.flush(); os.fsync(file.fileno())
                records.append(current); known[current['run_id']] = current; added += 1
            except (OSError, ValueError, KeyError, TypeError) as error:
                errors.append(str(manifest) + ': ' + str(error))
        # Append order gives every run a stable R001/R002 identifier forever.
        render_views(output, records, states, errors)
        status = {'updated_at': dt.datetime.now(dt.timezone.utc).isoformat(), 'pid': os.getpid(),
                  'records': len(records), 'added': added,
                  'full_validation_runs': sum(r['scope'] == 'full_fold0_seed42' for r in records),
                  'epoch_rows': sum(len(r['history']) for r in records),
                  'new_epoch_rows': sum(sum(int(m['epoch']) > r['inherited_through_epoch'] for m in r['history']) for r in records),
                  'errors': errors, 'states': states, 'roots': [str(r) for r in roots]}
        _atomic(output / 'report_status.json', _json(status) + '\n')
        return status


def archive_after_run(run_dir):
    """Reporting errors must not change a successful training exit status."""
    try:
        parent = Path(run_dir).resolve().parent
        canonical = parent in {Path(root).resolve() for root in DEFAULT_ROOTS}
        output = DEFAULT_OUTPUT if canonical else parent / 'experiment_results'
        status = update_results(roots=DEFAULT_ROOTS if canonical else [parent], output=output)
        print(f"实验总览已更新：{output / 'EXPERIMENT_RESULTS.md'}（{status['records']}项）", flush=True)
        if status['errors']:
            print('汇总存在待核查项，见 report_status.json。', file=sys.stderr, flush=True)
    except Exception as error:
        print(f'实验结果汇总未完成：{type(error).__name__}: {error}；原始训练结果已保留。', file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--roots', nargs='+', default=list(DEFAULT_ROOTS))
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--watch', action='store_true', help='结果采集进程，关闭本地电脑仍继续采集')
    parser.add_argument('--interval', type=float, default=60)
    args = parser.parse_args()
    if args.interval < 5:
        parser.error('interval must be >= 5 seconds')
    if not args.watch:
        print(_json(update_results(args.roots, args.output)))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    with _lock(args.output / '.watcher.lock', blocking=False):
        watcher = {'pid': os.getpid(), 'state': 'monitoring',
                   'started_at': dt.datetime.now(dt.timezone.utc).isoformat(),
                   'script': str(Path(__file__).resolve()), 'interval_seconds': args.interval,
                   'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        _atomic(args.output / 'watcher.json', _json(watcher) + '\n')
        try:
            while True:
                try:
                    status = update_results(args.roots, args.output)
                    watcher['heartbeat_at'] = status['updated_at']
                    watcher['last_errors'] = status['errors']
                    _atomic(args.output / 'watcher.json', _json(watcher) + '\n')
                    if status['added'] or status['errors']:
                        print(_json(status), flush=True)
                except Exception as error:
                    watcher['last_errors'] = [str(error)]
                    _atomic(args.output / 'watcher.json', _json(watcher) + '\n')
                    print(_json({'report_error': str(error)}), file=sys.stderr, flush=True)
                time.sleep(args.interval)
        finally:
            watcher['state'] = 'stopped'
            _atomic(args.output / 'watcher.json', _json(watcher) + '\n')


if __name__ == '__main__':
    main()
