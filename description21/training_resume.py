"""Epoch-boundary resume helpers. Loading a checkpoint never starts training."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import shutil

from checkpoint_selection import best_epoch, selection_score, with_selection_metrics
from training_protocol import LEGACY_PROTOCOL_DEFAULTS


_MUTABLE_OPTIONS = {
    'epochs', 'output_dir', 'no_swanlab', 'swanlab_project', 'swanlab_name',
    'selection_metric', 'resume_checkpoint', 'check_resume_only', 'eval_checkpoint',
    'no_save', 'verify_replay', 'check_training_protocol_only',
    'fork_text_loss', 'fork_freeze_sgin', 'fork_frozen_eval', 'fork_text_scope',
    'feedback_counterfactuals', 'fork_freeze_sgin_backbone',
    'fork_semantic_defect',
    'fork_attribute_feedback', 'fork_sgin_graph_only',
    'archive_each_epoch',
}


def validate_resume_options(saved, current):
    """Changing model/data/loss/optimizer settings is a new experiment."""
    defaults = {'lambda_text': 1.0, 'freeze_sgin': False, 'sgin_frozen_eval': False,
                'freeze_sgin_backbone': False, 'lambda_semantic_tag': 0.0,
                'attribute_gated_feedback': False, 'sgin_graph_only': False,
                'visual_ablation': None, 'visual_loss_ablation': None}
    saved = {**defaults, **LEGACY_PROTOCOL_DEFAULTS, **saved}
    current = {**defaults, **LEGACY_PROTOCOL_DEFAULTS, **current}
    for options in (saved, current):
        if options['freeze_sgin'] and options['freeze_sgin_backbone']:
            raise ValueError('冻结整个SGIN与只冻结ResNet互斥')
        if options['sgin_frozen_eval'] and options['freeze_sgin_backbone']:
            raise ValueError('只冻结ResNet时保留非骨干SGIN训练模式')
        if options['sgin_graph_only'] and (options['freeze_sgin'] or options['freeze_sgin_backbone'] or options['sgin_frozen_eval']):
            raise ValueError('图网络独立训练不能混用其他冻结范围')
        if options['sgin_weight_decay'] is None:
            options['sgin_weight_decay'] = options.get('weight_decay')
    differences = [key for key, value in saved.items()
                   if key not in _MUTABLE_OPTIONS and current.get(key) != value]
    changes = {}
    forks = ('fork_text_loss', 'fork_freeze_sgin', 'fork_frozen_eval', 'fork_text_scope',
             'fork_freeze_sgin_backbone', 'fork_semantic_defect', 'fork_attribute_feedback', 'fork_sgin_graph_only')
    if sum(bool(current.get(k)) for k in forks) > 1:
        raise ValueError('一次只能执行一种已声明的分叉对照')
    for flag, gated in (('fork_attribute_feedback', True), ('fork_sgin_graph_only', False)):
        if current.get(flag):
            from followup_variants import validate_followup_fork
            changes = validate_followup_fork(saved, current, differences, gated)
            differences = []
    if current.get('fork_semantic_defect'):
        from semantic_defect import validate_semantic_fork
        changes = validate_semantic_fork(saved, current, differences)
        differences = []
    if current.get('fork_freeze_sgin_backbone'):
        if (differences != ['freeze_sgin_backbone'] or saved['freeze_sgin_backbone']
                or not current['freeze_sgin_backbone'] or current['freeze_sgin']):
            raise ValueError('只冻结ResNet分叉只允许freeze_sgin_backbone从False变为True')
        changes['freeze_sgin_backbone'] = {'from': False, 'to': True}
        differences = []
    if current.get('fork_frozen_eval'):
        allowed = {'sgin_frozen_eval'} | ({'freeze_sgin'} if not saved['freeze_sgin'] else set())
        if set(differences) != allowed or not current['freeze_sgin'] or not current['sgin_frozen_eval']:
            raise ValueError('固定SGIN eval分叉只允许冻结策略及其运行模式变化')
        for key in differences:
            changes[key] = {'from': saved[key], 'to': current[key]}
        differences = []
    if current.get('fork_text_scope'):
        if differences != ['per_defect_csv']:
            raise ValueError('文本范围修正分叉只允许per_defect_csv变化')
        changes['per_defect_csv'] = {'from': saved['per_defect_csv'], 'to': current['per_defect_csv']}
        differences = []
    if current.get('fork_freeze_sgin'):
        if differences != ['freeze_sgin'] or saved['freeze_sgin'] or not current['freeze_sgin']:
            raise ValueError('冻结SGIN分叉只允许freeze_sgin从False变为True：' + ', '.join(sorted(differences)))
        changes['freeze_sgin'] = {'from': False, 'to': True}
        differences.remove('freeze_sgin')
    if current.get('fork_text_loss'):
        if differences != ['lambda_text']:
            raise ValueError('文本权重分叉只允许 lambda_text 一项变化：' + ', '.join(sorted(differences)))
        changes['lambda_text'] = {'from': saved['lambda_text'], 'to': current['lambda_text']}
        differences.remove('lambda_text')
    if differences:
        raise ValueError('续训配置与原实验不同：' + ', '.join(sorted(differences)))
    return changes


def _load(path):
    import torch
    return torch.load(path, map_location='cpu', weights_only=False, mmap=True)


def checkpoint_metadata(path):
    saved = _load(Path(path) / 'grounded_two_pass_heads.pt')
    return {key: value for key, value in saved.items() if key != 'custom_state'}


def prepare_resume(checkpoint, args, train_keys, val_keys, batches_per_epoch):
    """Validate provenance and locate the best available checkpoint in history."""
    path = Path(checkpoint).resolve()
    for name in ('grounded_two_pass_heads.pt', 'trainer_state.pt', 'adapter_config.json'):
        if not (path / name).is_file():
            raise FileNotFoundError(f'续训缺少文件：{path / name}')
    metadata = checkpoint_metadata(path)
    trainer = _load(path / 'trainer_state.pt')
    epoch = int(trainer['epoch'])
    if epoch != int(metadata['epoch']) or epoch < 1:
        raise ValueError('模型和优化器保存的 epoch 不一致')
    if args.epochs <= epoch:
        raise ValueError(f'已完成 epoch {epoch}，--epochs 应填写更大的累计目标，例如 {epoch + 1}')
    option_changes = validate_resume_options(metadata['args'], vars(args))
    if option_changes and ('rng_state' not in trainer or trainer.get('data_generator_state') is None):
        raise ValueError('公平分叉对照需要保存完整随机状态的断点')

    manifest = json.loads((path.parent / 'split_manifest.json').read_text(encoding='utf-8'))
    if set(manifest['train_images']) != set(train_keys) or set(manifest['val_images']) != set(val_keys):
        raise ValueError('续训的训练/验证图片名单与原实验不同')
    for option, digest_key in (('all_csv', 'all_csv_sha256'),
                               ('per_defect_csv', 'tag_csv_sha256'),
                               ('pass1_cache', 'pass1_cache_sha256')):
        digest = hashlib.sha256(Path(getattr(args, option)).read_bytes()).hexdigest()
        if digest != manifest[digest_key]:
            if option == 'per_defect_csv' and getattr(args, 'fork_text_scope', False):
                from text_scope_revision import validate_revision
                source = Path(metadata['args']['per_defect_csv'])
                if hashlib.sha256(source.read_bytes()).hexdigest() != manifest[digest_key]:
                    raise ValueError('文本修正的原始文件与父实验哈希不一致')
                report = validate_revision(source, getattr(args, option))
                option_changes['per_defect_csv']['audit'] = report
            else:
                raise ValueError(f'续训数据内容变化：{option}')
        elif option == 'per_defect_csv' and getattr(args, 'fork_text_scope', False):
            raise ValueError('文本范围修正分叉的数据内容没有变化')

    history_path = path.parent / 'epoch_metrics.json'
    history = json.loads(history_path.read_text(encoding='utf-8')) if history_path.is_file() else []
    history = [with_selection_metrics(row) for row in history if int(row['epoch']) <= epoch]
    if not any(int(row['epoch']) == epoch for row in history):
        history.append(with_selection_metrics({'epoch': float(epoch), **metadata['metrics']}))
    history.sort(key=lambda row: row['epoch'])
    selected = best_epoch(history)
    if selected is None:
        raise ValueError('原实验缺少五属性 QWK 或总分 SROCC，不能恢复联合指标的 best 记录')
    best_path = None
    for candidate in (path, path.parent / 'best'):
        if not (candidate / 'grounded_two_pass_heads.pt').is_file():
            continue
        info = metadata if candidate == path else checkpoint_metadata(candidate)
        if (int(info['epoch']) == int(selected['epoch']) and
                selection_score(info['metrics']) == selection_score(selected)):
            best_path = candidate
            break
    if best_path is None:
        raise ValueError('联合指标最优 epoch 的权重未保留，不能假装恢复完整的 best 历史')

    planned_steps = int(trainer.get('scheduler_total_steps') or metadata['args']['epochs'] * batches_per_epoch)
    warmup_steps = trainer.get('scheduler_warmup_steps')
    warmup_steps = int(planned_steps * args.warmup_ratio) if warmup_steps is None else int(warmup_steps)
    if args.scheduler_type != 'constant' and args.epochs * batches_per_epoch > planned_steps:
        raise ValueError('原线性调度已经结束；延长计划需要另设实验，不能作为相同调度的续训')
    global_step = trainer.get('global_step')
    global_step = int(trainer['scheduler'].get('last_epoch', epoch * batches_per_epoch) if global_step is None else global_step)
    return {'checkpoint': path, 'metadata': metadata, 'trainer': trainer, 'epoch': epoch,
            'global_step': global_step, 'history': history, 'best_checkpoint': best_path,
            'best_metrics': selected, 'scheduler_total_steps': planned_steps,
            'scheduler_warmup_steps': warmup_steps, 'option_changes': option_changes}


def restore_optimizer_scheduler(bundle, optimizer, scheduler, model=None):
    state = bundle['trainer']
    if 'lambda_semantic_tag' in bundle.get('option_changes', {}):
        if model is None:
            raise ValueError('语义监督优化器迁移必须提供模型参数名')
        from semantic_defect import migrate_optimizer_state
        migrated, audit = migrate_optimizer_state(bundle, optimizer, model)
        optimizer.load_state_dict(migrated)
        scheduler.load_state_dict(state['scheduler'])
        model.semantic_optimizer_migration = audit
        return
    expected = [len(group['params']) for group in optimizer.param_groups]
    stored = [len(group['params']) for group in state['optimizer']['param_groups']]
    if expected != stored:
        raise ValueError('续训优化器参数分组与保存时不同')
    names = state.get('optimizer_parameter_names')
    if names is not None and model is not None:
        mapping = {id(value): name for name, value in model.named_parameters()}
        current = [[mapping[id(p)] for p in group['params']] for group in optimizer.param_groups]
        if names != current:
            raise ValueError('续训优化器参数顺序与保存时不同')
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])


def capture_training_state(model, optimizer, scheduler, epoch, global_step,
                           generator=None, total_steps=None, warmup_steps=None):
    import numpy as np
    import torch
    names = {id(value): name for name, value in model.named_parameters()}
    return {
        'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'epoch': epoch,
        'global_step': global_step, 'scheduler_total_steps': total_steps,
        'scheduler_warmup_steps': warmup_steps,
        'optimizer_parameter_names': [[names[id(p)] for p in group['params']]
                                      for group in optimizer.param_groups],
        'rng_state': {'python': random.getstate(), 'numpy': np.random.get_state(),
                      'torch_cpu': torch.get_rng_state(),
                      'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
        'data_generator_state': generator.get_state() if generator is not None else None,
    }


def restore_training_randomness(bundle, loader, seed, max_train_steps):
    import numpy as np
    import torch
    state = bundle['trainer']
    rng = state.get('rng_state')
    generator = loader.generator
    if rng is not None and state.get('data_generator_state') is not None:
        random.setstate(rng['python']); np.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['torch_cpu'])
        if rng['torch_cuda'] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng['torch_cuda'])
        generator.set_state(state['data_generator_state'])
        return {'rng_restored': True, 'legacy_rng_missing': False}

    # The original epoch1 checkpoint has no RNG states. Keep its optimizer and
    # scheduler, reseed stochastic layers, and recover the next data permutation.
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    generator.manual_seed(seed)
    for _ in range(bundle['epoch']):
        for index, _batch in enumerate(loader):
            if max_train_steps > 0 and index >= max_train_steps:
                break
    return {'rng_restored': False, 'legacy_rng_missing': True,
            'note': '旧文件未保存 RNG；已重设随机源并恢复数据轮序，不能逐步复现未中断的 dropout 轨迹。'}


def seed_resume_outputs(bundle, run_dir, save_models=True, *, archive_each_epoch=False):
    """Copy the previous best independently, so later saves cannot alter it."""
    root = Path(run_dir)
    if save_models:
        shutil.copytree(bundle['best_checkpoint'], root / 'best')
        if archive_each_epoch:
            shutil.copytree(bundle['checkpoint'], root / f'epoch{bundle["epoch"]}')
    for pattern in ('val_scores_epoch*.jsonl', 'val_generations_epoch*.jsonl', 'val_tag_predictions_epoch*.jsonl'):
        for source in bundle['checkpoint'].parent.glob(pattern):
            suffix = source.stem.rsplit('epoch', 1)[-1]
            if suffix.isdigit() and int(suffix) <= bundle['epoch']:
                shutil.copy2(source, root / source.name)
    (root / 'epoch_metrics.json').write_text(json.dumps(bundle['history'], ensure_ascii=False, indent=2))
    selected = bundle['best_metrics']
    record = {'epoch': int(selected['epoch']), 'rule': 'Val_Avg_Attr_QWK + Val_Image_Total_SROCC',
              'direction': 'maximize', 'score': selection_score(selected),
              'Val_Avg_Attr_QWK': selected['Val_Avg_Attr_QWK'],
              'Val_Image_Total_SROCC': selected['Val_Image_Total_SROCC'],
              'inherited_from': str(bundle['best_checkpoint']), 'checkpoint_saved': save_models}
    (root / 'best_selection.json').write_text(json.dumps(record, ensure_ascii=False, indent=2))
    return record
