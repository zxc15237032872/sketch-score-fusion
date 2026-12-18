"""Explicit, audited supervision of the answer-free Qwen feedback features.

No default model change, no answer/label input, and no independent score head.
Imports of ML dependencies are local so option checks remain lightweight.
"""
from __future__ import annotations

import hashlib
import math

HEAD_PREFIX = 'semantic_defect_head.'
ARCH_SUFFIX = '_semantic_defect_v1'


def make_semantic_defect_head(width, seed):
    import torch
    from torch import nn
    # Do not perturb the existing bridges' initialization or any CUDA RNG.
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
        return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))


def validate_semantic_fork(saved, current, differences):
    expected = {'lambda_semantic_tag', 'lambda_tag'}
    if not saved['freeze_sgin']:
        expected.add('freeze_sgin')
    if (set(differences) != expected or saved['lambda_semantic_tag'] != 0
            or current['lambda_semantic_tag'] <= 0 or not current['freeze_sgin']
            or current['sgin_frozen_eval'] or current['freeze_sgin_backbone']
            or current.get('scoring_model') != 'sgin'
            or not math.isclose(current['lambda_tag'] + current['lambda_semantic_tag'],
                                saved['lambda_tag'], rel_tol=0, abs_tol=1e-12)
            or current['lambda_tag'] <= 0):
        raise ValueError('语义监督分叉只允许启用新头、等预算分配分类损失及冻结SGIN')
    return {key: {'from': saved[key], 'to': current[key]} for key in differences}


def validate_custom_state_migration(model, saved, allow_fork=False):
    expected = {k for k in model.state_dict() if not k.startswith('vlm_model.')}
    actual = set(saved['custom_state'])
    missing, extra = expected - actual, actual - expected
    if allow_fork:
        from followup_variants import GATE_PREFIX, GATED_SUFFIX
        gated = getattr(model, 'attribute_gated_feedback', False)
        prefixes = (HEAD_PREFIX, GATE_PREFIX) if gated else (HEAD_PREFIX,)
        new = {k for k in expected if k.startswith(prefixes)}
        suffix = ARCH_SUFFIX + (GATED_SUFFIX if gated else '')
        if (not new or missing != new or extra
                or saved['architecture'] + suffix != model.architecture
                or saved.get('args', {}).get('lambda_semantic_tag', 0) != 0
                or saved.get('args', {}).get('attribute_gated_feedback', False)):
            raise ValueError('语义头迁移存在未声明的模型差异')
        digest = hashlib.sha256()
        for name in sorted(new):
            value = model.state_dict()[name].detach().cpu().contiguous()
            digest.update(name.encode()); digest.update(value.numpy().tobytes())
        return {'migration': 'attribute_gated_v1' if gated else 'semantic_defect_v1', 'restored_custom_tensors': len(actual),
                'new_parameter_names': sorted(new), 'new_head_initial_sha256': digest.hexdigest()}
    if saved['architecture'] != model.architecture or missing or extra:
        raise ValueError('Checkpoint architecture/custom heads differ from model')
    return None


def migrate_optimizer_state(bundle, optimizer, model):
    """Map all existing Adam moments by name; only the four new tensors start fresh."""
    stored = bundle['trainer']
    names = stored.get('optimizer_parameter_names')
    if names is None:
        raise ValueError('语义头迁移要求父断点保存完整优化器参数名')
    old = stored['optimizer']
    mapping = {id(p): n for n, p in model.named_parameters()}
    current_names = [[mapping[id(p)] for p in g['params']] for g in optimizer.param_groups]
    current_state = optimizer.state_dict()
    from followup_variants import GATE_PREFIX
    prefixes = ((HEAD_PREFIX, GATE_PREFIX) if getattr(model, 'attribute_gated_feedback', False)
                else (HEAD_PREFIX,))
    if len(names) != len(current_names):
        raise ValueError('语义头迁移不得改变原优化器分组数')
    migrated, groups, new_names, all_old_ids = {}, [], [], []
    for old_names, old_group, new_names_group, new_group in zip(
            names, old['param_groups'], current_names, current_state['param_groups']):
        if len(old_names) != len(old_group['params']) or len(set(old_names)) != len(old_names):
            raise ValueError('父优化器参数名或顺序记录无效')
        if [n for n in new_names_group if not n.startswith(prefixes)] != old_names:
            raise ValueError('原优化器参数顺序或范围发生变化')
        by_name = dict(zip(old_names, old_group['params']))
        all_old_ids.extend(old_group['params'])
        for name, new_id in zip(new_names_group, new_group['params']):
            if name in by_name:
                old_id = by_name[name]
                if old_id in old['state']:
                    migrated[new_id] = old['state'][old_id]
            elif name.startswith(prefixes):
                new_names.append(name)
            else:
                raise ValueError('出现未声明的新优化器参数')
        groups.append({**old_group, 'params': new_group['params']})
    expected_new = {n for n, p in model.named_parameters()
                    if n.startswith(prefixes) and p.requires_grad}
    if set(new_names) != expected_new or len(new_names) != 4 * len(prefixes):
        raise ValueError('只允许为声明的语义头/门控LayerNorm+Linear新增状态')
    if set(old['state']) - set(all_old_ids) or len(migrated) != len(old['state']):
        raise ValueError('不能丢失任何原AdamW状态')
    return {'state': migrated, 'param_groups': groups}, {
        'mapping': 'parameter_names', 'restored_existing_states': len(migrated),
        'fresh_parameter_names': new_names, 'original_groups_preserved': True}


def classification_metrics(logits, targets, names, prefix='Val_Semantic_Tag'):
    import numpy as np
    import torch
    from torch.nn import functional as F
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
    z, y = np.asarray(logits, dtype=np.float32), np.asarray(targets, dtype=np.float32)
    if z.shape != y.shape or z.ndim != 1 or len(names) != len(y):
        raise ValueError('分类指标要求对齐的一维预测、标签和Tag名')
    if not np.isfinite(z).all() or not np.isin(y, [0, 1]).all():
        raise ValueError('分类预测必须有限且标签必须为0/1')
    p = 1 / (1 + np.exp(-np.clip(z, -80, 80)))
    result = {prefix + '_F1': float(f1_score(y, p >= .5, zero_division=0)),
              prefix + '_BCE': float(F.binary_cross_entropy_with_logits(
                  torch.from_numpy(z), torch.from_numpy(y))), prefix + '_Rows': float(len(y))}
    all_names = np.asarray(names)
    values = {'F1': [], 'AP': [], 'AUROC': []}
    for name in sorted(set(names)):
        mask = all_names == name
        truth, prob = y[mask], p[mask]
        scores = {'F1': float(f1_score(truth, prob >= .5, zero_division=0)),
                  'AP': float(average_precision_score(truth, prob)) if np.any(truth == 1) else float('nan'),
                  'AUROC': float(roc_auc_score(truth, prob)) if len(np.unique(truth)) == 2 else float('nan')}
        result[f'{prefix}/{name}/support'] = float(mask.sum())
        for metric, value in scores.items():
            result[f'{prefix}/{name}/{metric}'] = value
            if math.isfinite(value): values[metric].append(value)
    result.update({f'{prefix}_Macro_{k}': float(np.mean(v)) if v else float('nan')
                   for k, v in values.items()})
    return result


def prior_probabilities(training_counts):
    """Laplace-smoothed per-Tag prevalence; counts must come from training fold only."""
    return {r['tag']: (r['positive_count'] + 1) / (r['support'] + 2) for r in training_counts}
