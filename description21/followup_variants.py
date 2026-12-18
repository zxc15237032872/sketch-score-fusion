"""Bounded follow-up variants. Importing this module loads no ML dependency."""
from __future__ import annotations

import hashlib

GATE_PREFIX = 'feedback.attribute_gate.'
GATED_SUFFIX = '_attr_gated_v1'
DIMENSION_NODES = {'构图': 2, '质感': 3, '明暗': 4, '结构': 5}


def validate_followup_fork(saved, current, differences, gated):
    if gated:
        from semantic_defect import validate_semantic_fork
        if saved['attribute_gated_feedback'] or not current['attribute_gated_feedback']:
            raise ValueError('属性门控分叉必须从未启用门控的父模型开始')
        remaining = [k for k in differences if k != 'attribute_gated_feedback']
        changes = validate_semantic_fork(saved, current, remaining)
        changes['attribute_gated_feedback'] = {'from': False, 'to': True}
        if 'attribute_gated_feedback' not in differences or current['sgin_graph_only']:
            raise ValueError('属性门控不能同时改变图网络冻结范围')
        return changes
    if (differences != ['sgin_graph_only'] or saved['sgin_graph_only']
            or not current['sgin_graph_only'] or current['freeze_sgin']
            or current['freeze_sgin_backbone'] or current['sgin_frozen_eval']
            or current['attribute_gated_feedback'] or current['lambda_semantic_tag']
            or current.get('scoring_model') != 'sgin'):
        raise ValueError('图网络独立训练分叉只允许sgin_graph_only False→True')
    return {'sgin_graph_only': {'from': False, 'to': True}}


def make_attribute_gate(width, seed):
    import torch
    from torch import nn
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
        gate = nn.Sequential(nn.LayerNorm(width * 2), nn.Linear(width * 2, 1))
        nn.init.zeros_(gate[1].weight)
        nn.init.zeros_(gate[1].bias)
        return gate


def attribute_memory_mask(positions, dimensions, valid_mask):
    """Global sees all, four attribute queries read their direct Tag dimensions.

    Queries retain full self-attention, so this is direct cross-attention routing,
    not a claim that indirect information flow across nodes is eliminated.
    Appeal and attributes with no matching Tags receive exactly zero residual.
    """
    import torch
    if len(dimensions) != sum(len(p) for p in positions):
        raise ValueError('Tag维度数量必须与反馈表征对齐')
    if set(dimensions) - DIMENSION_NODES.keys():
        raise ValueError('属性门控收到未知Tag维度')
    mask = valid_mask[:, None, :].expand(-1, 6, -1).clone()
    active = torch.zeros((len(positions), 6, 1), dtype=torch.bool, device=valid_mask.device)
    active[:, 0] = True
    for i, indices in enumerate(positions):
        for dim, node in DIMENSION_NODES.items():
            matches = torch.tensor([dimensions[j] == dim for j in indices.tolist()],
                                   dtype=torch.bool, device=valid_mask.device)
            if matches.any():
                mask[i, node] = False
                mask[i, node, :len(indices)] = matches
                active[i, node] = True
            # Missing-dimension queries still have a finite attention softmax;
            # their output is suppressed, rather than fabricating Tag evidence.
    return mask, active


def frozen_graph_complement_digest(model):
    import torch
    digest = hashlib.sha256()
    for name, tensor in sorted(model.sgin.state_dict().items()):
        if name.startswith('aag.'):
            continue
        digest.update(f'{name}:{tensor.dtype}:{tuple(tensor.shape)}'.encode())
        digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def graph_only_gradient_metrics(model):
    graph = [p for n, p in model.sgin.named_parameters() if n.startswith('aag.')]
    other = [p for n, p in model.sgin.named_parameters() if not n.startswith('aag.')]
    count = sum(p.grad is not None for p in graph)
    frozen_count = sum(p.grad is not None for p in other)
    if count != len(graph) or not count or frozen_count:
        raise RuntimeError('图网络独立训练的梯度范围不正确')
    return {'sgin_graph_only': 1., 'sgin_graph_gradient_tensors': float(count),
            'sgin_frozen_complement_gradient_tensors': float(frozen_count)}


def begin_graph_only_audit(model, checkpoint):
    from feedback_diagnostics import module_state_digest
    trainable = [n for n, p in model.sgin.named_parameters() if p.requires_grad]
    if not trainable or any(not n.startswith('aag.') for n in trainable):
        raise RuntimeError('SGIN可训练范围必须恰好为aag')
    if any(not p.requires_grad for p in model.sgin.aag.parameters()):
        raise RuntimeError('aag必须完整可训练')
    return {'parent_checkpoint': checkpoint, 'scope': 'sgin.aag_only',
            'frozen_complement_before_sha256': frozen_graph_complement_digest(model),
            'graph_before_sha256': module_state_digest(model.sgin.aag),
            'trainable_sgin_parameters': sum(p.numel() for p in model.sgin.parameters() if p.requires_grad),
            'training_dropout': 'preserved', 'BN_statistics': 'fixed', 'epochs': []}


def update_graph_only_audit(model, audit, epoch):
    from feedback_diagnostics import module_state_digest
    frozen = frozen_graph_complement_digest(model)
    graph = module_state_digest(model.sgin.aag)
    row = {'epoch': epoch, 'frozen_complement_after_sha256': frozen,
           'unchanged': frozen == audit['frozen_complement_before_sha256'],
           'graph_after_sha256': graph, 'graph_changed': graph != audit['graph_before_sha256']}
    audit['epochs'].append(row)
    if not row['unchanged']:
        raise RuntimeError('图网络独立训练改变了SGIN冻结部分')
    return row
