"""Read-only diagnostics for frozen scoring parameters and language feedback."""
import hashlib

import numpy as np
import torch


def sgin_state_digest(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.sgin.state_dict().items()):
        digest.update(f'{name}:{tensor.dtype}:{tuple(tensor.shape)}'.encode())
        digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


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
