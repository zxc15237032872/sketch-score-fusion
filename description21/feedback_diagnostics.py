"""Read-only diagnostics for frozen scoring parameters and language feedback."""
import hashlib

import numpy as np
import torch


def sgin_state_digest(model):
    return module_state_digest(model.sgin)


def module_state_digest(module):
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        digest.update(f'{name}:{tensor.dtype}:{tuple(tensor.shape)}'.encode())
        digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def begin_backbone_freeze_audit(model, parent_checkpoint):
    """Only the ResNet is immutable; graph/head updates are recorded separately."""
    native = model.sgin
    backbone_ids = {id(p) for p in native.backbone.parameters()}
    heads = list(native.attr_heads.parameters()) + list(native.total_head.parameters())
    counts = {
        'trainable_backbone_parameters': sum(p.numel() for p in native.backbone.parameters() if p.requires_grad),
        'trainable_graph_parameters': sum(p.numel() for p in native.aag.parameters() if p.requires_grad),
        'trainable_score_head_parameters': sum(p.numel() for p in heads if p.requires_grad),
        'trainable_sgin_nonbackbone_parameters': sum(p.numel() for p in native.parameters()
                                                     if p.requires_grad and id(p) not in backbone_ids),
    }
    if counts['trainable_backbone_parameters'] or not counts['trainable_graph_parameters'] or not counts['trainable_score_head_parameters']:
        raise RuntimeError('只冻结ResNet的参数范围不正确：' + str(counts))
    return {'scope': 'sgin.backbone', 'parent_checkpoint': parent_checkpoint,
            'full_sgin_before_sha256': sgin_state_digest(model),
            'before_sha256': module_state_digest(native.backbone),
            'graph_before_sha256': module_state_digest(native.aag),
            'attribute_heads_before_sha256': module_state_digest(native.attr_heads),
            'total_head_before_sha256': module_state_digest(native.total_head),
            **counts, 'batchnorm_running_statistics': 'frozen', 'training_dropout': 'preserved', 'epochs': []}


def backbone_gradient_metrics(model):
    native = model.sgin
    counts = {'sgin_backbone_gradient_tensors': sum(p.grad is not None for p in native.backbone.parameters()),
              'sgin_graph_gradient_tensors': sum(p.grad is not None for p in native.aag.parameters()),
              'sgin_score_head_gradient_tensors': sum(p.grad is not None for p in native.attr_heads.parameters())
                                                + sum(p.grad is not None for p in native.total_head.parameters())}
    if counts['sgin_backbone_gradient_tensors'] or not counts['sgin_graph_gradient_tensors'] or not counts['sgin_score_head_gradient_tensors']:
        raise RuntimeError('只冻结ResNet实验的评分梯度范围错误：' + str(counts))
    return {'sgin_backbone_frozen': 1., **{k: float(v) for k, v in counts.items()}}


def update_backbone_freeze_audit(model, audit, epoch):
    native = model.sgin
    digest = module_state_digest(native.backbone)
    row = {'epoch': epoch, 'after_sha256': digest, 'unchanged': digest == audit['before_sha256'],
           'graph_after_sha256': module_state_digest(native.aag),
           'attribute_heads_after_sha256': module_state_digest(native.attr_heads),
           'total_head_after_sha256': module_state_digest(native.total_head)}
    row['graph_changed'] = row['graph_after_sha256'] != audit['graph_before_sha256']
    row['attribute_heads_changed'] = row['attribute_heads_after_sha256'] != audit['attribute_heads_before_sha256']
    row['total_head_changed'] = row['total_head_after_sha256'] != audit['total_head_before_sha256']
    audit['epochs'].append(row)
    if not row['unchanged']:
        raise RuntimeError('只冻结ResNet实验的骨干参数或缓冲区发生变化')
    return row


def feedback_summary(records, language_vectors=None):
    """Describe differences; cosine similarity alone is not a semantic test."""
    rows = [r for r in records if 'unconditioned_sgin_total' in r]
    metrics = {}
    if rows:
        delta = np.asarray([r['total_pred'] - r['unconditioned_sgin_total'] for r in rows])
        for key, value in {'Mean': delta.mean(), 'Std': delta.std(),
                           'AbsMean': np.abs(delta).mean(), 'Min': delta.min(),
                           'Max': delta.max(), 'NegativeFraction': (delta < 0).mean()}.items():
            metrics[f'Val_Feedback_Total_Delta_{key}'] = float(value)
        if all('unconditioned_attributes_pred' in r for r in rows):
            change = np.asarray([r['attributes_pred'] for r in rows]) - np.asarray(
                [r['unconditioned_attributes_pred'] for r in rows])
            metrics['Val_Feedback_Attr_AbsMean'] = float(np.abs(change).mean())
            before = np.asarray([r['unconditioned_attributes_ordinal'] for r in rows])
            after = np.asarray([r['attributes_ordinal'] for r in rows])
            metrics['Val_Feedback_Attr_Ordinal_Change_Rate'] = float((before != after).mean())
    if language_vectors is not None and len(language_vectors) > 1:
        values = np.asarray(language_vectors, dtype=np.float64)
        unit = values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)
        cosine = (unit @ unit.T)[np.triu_indices(len(unit), k=1)].clip(-1., 1.)
        for name, value in {'Mean': cosine.mean(), 'Std': cosine.std(),
                            'Min': cosine.min(), 'Max': cosine.max()}.items():
            metrics[f'Val_Language_Image_Cosine_{name}'] = float(value)
    return {'images': len(rows), 'metrics': metrics,
            'language_representation': 'mean of same-image answer-free Tag context vectors',
            'limitation': 'Descriptive statistics, not a causal test of language relevance.'}
