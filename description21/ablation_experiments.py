"""Bounded ablation plans; training runs only in the calling Notebook cell.

This module imports no ML library and never loads weights at import time.
Every arm starts independently; the two-stage schedule resumes its OWN epoch1.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

from checkpoint_selection import SELECTION_RULE, best_epoch, with_selection_metrics
from experiment_presets import experiment_options
from experiment_runner import _write, active_run, start_training

MAX_EPOCHS = 10
DEFAULT_RUNS_ROOT = Path('/app/trained_models/description21')
HISTORICAL_ROOT = Path('/workspace/runs/description21')
REFERENCE_SPLIT = HISTORICAL_ROOT / (
    'sgin_qwen_qformer_frozen_sgin_long_full_sgin_aligned_v2_f0_s42_resume_to_e10_'
    '20261212_194859_158c0b/checkpoints/grounded_fold0_20261212_194919/split_manifest.json')

# preset, additional options, SGIN schedule, scope. No Cartesian parameter sweep.
ABLATIONS = {
    'full': ('full', {}, 'freeze_after_epoch1', '完整A/B桥；共同对照'),
    'no_language_feedback': ('no_language_feedback', {}, 'freeze_after_epoch1', '关闭A桥反馈；保留B桥'),
    'no_visual_bridge': ('no_visual_bridge', {}, 'freeze_after_epoch1', '关闭B桥软前缀；仍有图像摘要及分类视觉证据'),
    'no_interaction': ('no_interaction', {}, 'freeze_after_epoch1', '同时关闭A/B；不是纯SGIN或无视觉Qwen'),
    'no_patch_relations': ('no_patch_relations', {}, 'freeze_after_epoch1', '去掉patch间Set Transformer；保留49个patch'),
    'no_score_to_language_gradient': ('no_score_to_language_gradient', {}, 'freeze_after_epoch1', '不回放评分梯度到Tag特征生成路径；仍训练A桥'),
    'no_text_ce': ('full', {'lambda-text': 0.0}, 'freeze_after_epoch1', '仅去掉描述CE；仍执行Qwen前向及评分梯度'),
    'no_tag_bce': ('full', {'lambda-tag': 0.0}, 'freeze_after_epoch1', '仅去掉Tag BCE；分类头无直接标签监督，F1须据此解释'),
    'no_base_anchor': ('full', {'sgin-base-loss-weight': 0.0}, 'freeze_after_epoch1', '仅去掉未交互SGIN的辅助评分损失'),
    'residual_bridge': ('residual_bridge', {}, 'freeze_after_epoch1', '替换交互结构的比较变体；不是单模块删除'),
    'sgin_always_trainable': ('full', {}, 'train_all', '仅改为SGIN全程可训练；仍用完整专家初始化及lr=1e-5'),
    'sgin_frozen_from_start': ('full', {}, 'freeze_all', '仅改为SGIN从epoch1起冻结；保留训练Dropout'),
    'sgin_fixed_eval_after_epoch1': ('full', {}, 'eval_after_epoch1', 'epoch2起冻结且固定SGIN eval；其余模块仍训练'),
}
DEFAULT_SELECTED = ('full', 'no_language_feedback', 'no_visual_bridge', 'no_interaction')


def common_options(paths=None):
    """Explicit, expert-initialized sgin_aligned_v2 recipe, without a resume."""
    values = {
        'model-id': '/app/model_cache/pretrained/Qwen2.5-VL-7B-Instruct',
        'per-defect-csv': '/workspace/data/csv_data/005sketch_stage1_per_defect_train_002.csv',
        'all-csv': '/workspace/data/csv_data/all.csv',
        'img-dir': '/workspace/data/unpack_5be0a/alter_sketch1',
        'pass1-cache': '/workspace/cache/pass1_grounding.json',
        'sgin-checkpoint': '/workspace/ckpt/_model_tavar_geye37_nossl_Fold020260308_133317_best_expert.pth',
        'ssl-backbone': '/workspace/ckpt/resnet50_sketch_epoch100.pth',
    }
    if paths:
        if set(paths) - values.keys():
            raise ValueError('paths只允许修改资源路径，不允许偷偷修改优化或模型参数')
        values.update({k: str(v) for k, v in paths.items()})
    values.update({
        'scoring-model': 'sgin', 'sgin-init': 'checkpoint', 'fold': 0, 'seed': 42,
        'sgin-lr': 1e-5, 'sgin-weight-decay': 2e-5, 'sgin-train-augmentation': 'first_point',
        'batch-size': 1, 'gradient-accumulation-steps': 16, 'tag-micro-batch-size': 2,
        'lr': 8e-5, 'weight-decay': .01, 'lora-rank': 64, 'lora-dropout': .05,
        'scheduler-type': 'constant', 'warmup-ratio': 0., 'num-workers': 0,
        'sgin-feedback-strength': .1, 'sgin-base-loss-weight': .2,
        'sgin-attr-weight': 1., 'sgin-total-weight': .02, 'sgin-label-smoothing': .05,
        'qformer-hidden-dim': 256, 'qformer-layers': 12, 'qformer-heads': 8,
        'qformer-cross-attention-freq': 2, 'qformer-dropout': .1,
        'patch-context': 'set_transformer', 'tag-aggregator': 'set_transformer',
        'score-gradient-mode': 'replay', 'set-hidden-dim': 256, 'set-num-heads': 4,
        'set-num-inds': 16, 'd-sgin': 512, 'd-f4': 2048, 'mil-attention-dim': 256,
        'adapter-hidden-dim': 1024, 'num-prefix-tokens': 8,
        'lambda-text': 1., 'lambda-tag': .3, 'sgin-frozen-eval': False,
        'freeze-sgin': False, 'gen-eval-batches': 1, 'max-new-tokens': 128,
        'max-train-steps': 0, 'max-val-batches': 0, 'no-save': False,
        'no-swanlab': False, 'swanlab-project': 'two_pass_collaborative',
    })
    return values


def make_plan(selected=DEFAULT_SELECTED, epochs=10, paths=None):
    if type(epochs) is not int or not 1 <= epochs <= MAX_EPOCHS:
        raise ValueError('每个实验的累计epochs必须是1到10的整数，不是额外追加10轮')
    selected = list(selected)
    if not selected or len(set(selected)) != len(selected) or any(k not in ABLATIONS for k in selected):
        raise ValueError('实验名必须非空、无重复，且来自ABLATIONS')
    experiments = []
    for name in selected:
        preset, extra, schedule, scope = ABLATIONS[name]
        options = {**common_options(paths), **experiment_options(preset), **extra}
        options['freeze-sgin'] = schedule == 'freeze_all'
        experiments.append(dict(name=name, scope=scope, schedule=schedule, options=options))
    return dict(schema_version=1, epochs=epochs, selection_rule=SELECTION_RULE,
                experiments=experiments, initialization='complete_SGIN_expert',
                limitations=[
                    'Fold0/seed42 only; not a five-fold mean or a significance test.',
                    'Same seed does not guarantee identical random tensors after different module construction.',
                    'Scores come from native SGIN heads; Tag F1 is not generated-text quality.',
                    'No-interaction retains Pass1 image summaries and the visual Tag classifier.',
                    'SSL all-trainable run changes initialization, lr and schedule; it is not a one-factor ablation.',
                ])


def stage_options(experiment, epochs, parent=None):
    """Constant scheduler, AdamW groups, RNG and loader state survive stage2."""
    options = dict(experiment['options'])
    two_stages = experiment['schedule'] in ('freeze_after_epoch1', 'eval_after_epoch1')
    if parent is None:
        options['epochs'] = 1 if two_stages else epochs
    else:
        if not two_stages or epochs <= 1:
            raise ValueError('该日程没有第二阶段')
        options.update({'epochs': epochs, 'resume-checkpoint': str(parent), 'freeze-sgin': True})
        if experiment['schedule'] == 'eval_after_epoch1':
            options.update({'sgin-frozen-eval': True, 'fork-frozen-eval': True})
        else:
            options['fork-freeze-sgin'] = True
    return options


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def ensure_idle(runs_root):
    for root in {Path(runs_root), HISTORICAL_ROOT}:
        previous = active_run(root)
        if previous and (previous.get('running') or previous['state'] == 'exited_without_result'):
            raise RuntimeError('已有训练运行或退出状态未核实，不启动消融：' + str(previous['run_dir']))


def check_resources(plan, runs_root, reference_split=REFERENCE_SPLIT, min_free_gib=30):
    """CPU/file-only checks, run again before each actual training stage."""
    root = Path(runs_root)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=root) as probe:
        probe.write(b'writable'); probe.flush()
    free_gib = shutil.disk_usage(root).free / 2**30
    if free_gib < min_free_gib:
        raise RuntimeError(f'当前可用{free_gib:.1f}GiB，小于本阶段要求{min_free_gib}GiB；不删除旧产物')
    options = plan['experiments'][0]['options']
    paths = [options[k] for k in ('per-defect-csv', 'all-csv', 'img-dir', 'pass1-cache', 'sgin-checkpoint')]
    paths += [str(Path(options['model-id']) / 'config.json'), str(reference_split)]
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError('缺少实验资源：' + ', '.join(missing))
    reference = json.loads(Path(reference_split).read_text(encoding='utf-8'))
    for key, option in (('all_csv_sha256', 'all-csv'), ('tag_csv_sha256', 'per-defect-csv'),
                        ('pass1_cache_sha256', 'pass1-cache'), ('sgin_initialization_sha256', 'sgin-checkpoint')):
        if reference[key] != _sha(options[option]):
            raise ValueError('资源内容与专家主线不同：' + option)
    if (reference['seed'], reference['fold']) != (42, 0):
        raise ValueError('参考划分必须为Fold0/seed42')
    return dict(free_gib=free_gib, real_output_path=str(root.resolve()), reference=reference)


def _checkpoint_root(run_dir):
    files = list(Path(run_dir).glob('checkpoints/**/epoch_metrics.json'))
    if len(files) != 1:
        raise RuntimeError('本阶段必须且只能有一份epoch_metrics.json：' + str(files))
    return files[0].parent


def _csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def export_results(directory, record):
    """Export latest complete history once, without double-counting epoch1."""
    directory = Path(directory)
    all_rows, fixed, best = [], [], []
    for experiment in record['experiments']:
        stages = [s for s in experiment['stages'] if s['state'] == 'completed']
        if not stages:
            continue
        root = _checkpoint_root(stages[-1]['run_dir'])
        history = [with_selection_metrics(r) for r in json.loads((root / 'epoch_metrics.json').read_text(encoding='utf-8'))]
        expected = stages[-1]['options']['epochs']
        if sorted(int(r['epoch']) for r in history) != list(range(1, expected + 1)):
            raise RuntimeError('逐轮指标缺失或重复：' + experiment['name'])
        target = directory / experiment['name']; target.mkdir(exist_ok=True)
        for row in history:
            _write(target / f"epoch{int(row['epoch'])}_metrics.json", row)
        _csv(target / f'epochs1_{expected}_metrics.csv', history)
        common = dict(experiment=experiment['name'], schedule=experiment['schedule'],
                      source=str(root / 'epoch_metrics.json'), checkpoint_root=str(root))
        all_rows.extend({**common, **r} for r in history)
        winner = best_epoch(history)
        if winner is None:
            raise RuntimeError('缺少联合选模指标：' + experiment['name'])
        best.append({**common, **winner, 'checkpoint': str(root / 'best')})
        if expected == record['plan']['epochs']:
            fixed.append({**common, **history[-1], 'checkpoint': str(root / 'last')})
    _csv(directory / 'all_epoch_metrics.csv', all_rows)
    _csv(directory / 'score_best_comparison.csv', best)
    _csv(directory / 'fixed_epoch_comparison.csv', fixed)
    return dict(all_epochs=all_rows, score_best=best, fixed_epoch=fixed)


def run_suite(project_dir, python, plan, runs_root=DEFAULT_RUNS_ROOT, suite_name='ablation_expert_f0_s42_v1',
              env=None, reference_split=REFERENCE_SPLIT, min_free_gib=30):
    """Synchronous serial queue. Reopening a completed suite never retrains it.

    A failed/interrupted stage is never silently restarted from scratch. Its
    checkpoint/log must be inspected before choosing a new run or recovery.
    """
    if not re.fullmatch(r'[\w.-]+', suite_name) or suite_name in ('.', '..'):
        raise ValueError('suite_name不能含路径分隔符或为点目录')
    # Rebuild the canonical plan so hand-edited manifests cannot inject a resume,
    # no-save/no-swanlab, small subset, epoch11, or a changed optimizer recipe.
    path_keys = ('model-id', 'per-defect-csv', 'all-csv', 'img-dir', 'pass1-cache', 'sgin-checkpoint', 'ssl-backbone')
    first = plan['experiments'][0]['options']
    canonical = make_plan([e['name'] for e in plan['experiments']], plan['epochs'], {k: first[k] for k in path_keys})
    if canonical != plan:
        raise ValueError('计划已被修改；请使用make_plan生成可审核配置')
    directory = Path(runs_root) / 'ablation_suites' / suite_name
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / 'suite.json'
    if manifest.is_file():
        record = json.loads(manifest.read_text(encoding='utf-8'))
        if record['plan'] != plan:
            raise ValueError('同名序列已有不同配置，请选择新的suite_name，不能覆盖历史实验')
        if record['state'] == 'completed':
            print('该序列已经完成；只重新导出结果，不重复训练。', flush=True)
            return record
        raise RuntimeError('同名序列已有运行记录；先检查suite.json及完整last，不会自动重跑或覆盖')
    ensure_idle(runs_root)
    resources = check_resources(plan, runs_root, reference_split, min_free_gib)
    # Exclusively create the manifest before any launch (also prevents double Run).
    record = dict(state='prepared', execution_mode='notebook', plan=plan, directory=str(directory),
                  experiments=[dict(name=e['name'], schedule=e['schedule'], stages=[]) for e in plan['experiments']])
    with manifest.open('x', encoding='utf-8') as handle:
        json.dump(record, handle, ensure_ascii=False, indent=2)
    _write(directory / 'resource_audit.json', {k: v for k, v in resources.items() if k != 'reference'})
    _write(Path(runs_root) / 'active_ablation_suite.json', {'manifest': str(manifest)})
    print('消融序列：' + str(manifest), flush=True)
    record['state'] = 'running'
    stage = None
    try:
        for spec, experiment in zip(plan['experiments'], record['experiments']):
            parent = None
            stage_count = 2 if plan['epochs'] > 1 and spec['schedule'] in ('freeze_after_epoch1', 'eval_after_epoch1') else 1
            for index in range(stage_count):
                ensure_idle(runs_root)
                check_resources(plan, runs_root, reference_split, min_free_gib)
                options = stage_options(spec, plan['epochs'], parent)
                label = f"abl_{suite_name}_{spec['name']}_stage{index + 1}"
                stage = dict(state='running', label=label, options=options)
                experiment['stages'].append(stage); _write(manifest, record)
                status = start_training(project_dir, python, options, runs_root, label,
                                        env=env, require_swanlab=True, in_notebook=True)
                stage.update(state=status['state'], run_dir=status['run_dir'], manifest=status['manifest'])
                if stage['state'] != 'completed' or status.get('exit_code') != 0:
                    raise RuntimeError('该阶段未正常完成，消融队列停止')
                root = _checkpoint_root(status['run_dir'])
                split = json.loads((root / 'split_manifest.json').read_text(encoding='utf-8'))
                for key in ('train_images', 'val_images', 'seed', 'fold', 'all_csv_sha256',
                            'tag_csv_sha256', 'pass1_cache_sha256', 'sgin_initialization_sha256'):
                    if split[key] != resources['reference'][key]:
                        raise ValueError('本阶段划分或初始化核验失败：' + key)
                parent = root / 'last'
                if not (parent / 'trainer_state.pt').is_file():
                    raise RuntimeError('缺少完整last优化器状态，不能进入下一阶段')
                export_results(directory, record); _write(manifest, record)
        record['state'] = 'completed'
    except BaseException as error:
        record.update(state='stopped' if isinstance(error, KeyboardInterrupt) else 'failed', error_type=type(error).__name__)
        if stage and stage['state'] == 'running':
            stage['state'] = record['state']
            current = active_run(runs_root)
            if current and current['label'] == stage['label']:
                stage.update(run_dir=current['run_dir'], manifest=current['manifest'])
        raise
    finally:
        _write(manifest, record)
    return record
