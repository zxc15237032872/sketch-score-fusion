"""Evaluation-only tests of dependence on cached, answer-free Qwen context."""
from __future__ import annotations

import json
from pathlib import Path
import random

import numpy as np
from sklearn.metrics import cohen_kappa_score
import torch

from checkpoint_selection import ATTRIBUTES, with_selection_metrics
from feedback_diagnostics import sgin_state_digest


def donor_permutation(count, seed):
    if count < 2:
        raise ValueError('语言错配检查至少需要两张图片')
    generator = random.Random(seed)
    order = list(range(count))
    for _ in range(100):
        generator.shuffle(order)
        if all(i != j for i, j in enumerate(order)):
            return order
    return list(range(1, count)) + [0]


def align_bag(record, tags):
    names = record['tag_names']
    if len(set(names)) != len(names) or set(names) != set(tags):
        raise ValueError('错配图片必须具有相同且唯一的Tag集合')
    indexes = {name: i for i, name in enumerate(names)}
    return record['tag_features'][[indexes[name] for name in tags]]


def scoring_metrics(records):
    from train_two_pass_grounded import _regression_metrics
    totals = np.asarray([r['total_pred'] for r in records])
    truth = np.asarray([r['total_gt'] for r in records])
    metrics = _regression_metrics(totals, truth, 'Val_Image_Total')
    predictions = np.asarray([r['attributes_ordinal'] for r in records])
    targets = np.asarray([r['attributes_gt'] for r in records]).astype(np.int64)
    for i, name in enumerate(ATTRIBUTES):
        qwk = cohen_kappa_score(targets[:, i], predictions[:, i], labels=[1, 2, 3, 4, 5], weights='quadratic')
        metrics[f'Val_SGIN_Ordinal_Attr_{name}_QWK'] = float(qwk) if np.isfinite(qwk) else 0.
    return with_selection_metrics(metrics)


@torch.no_grad()
def run_counterfactuals(model, cache, device, seed=42):
    if model.interaction_mode != 'qformer':
        raise ValueError('该诊断针对完整Q-Former交互路径')
    donors = donor_permutation(len(cache), seed)
    canonical = sorted(cache[0]['tag_names'])
    mean_bag = torch.stack([align_bag(r, canonical).float() for r in cache]).mean(0)
    canonical_index = {tag: i for i, tag in enumerate(canonical)}
    before = sgin_state_digest(model)
    was_training = model.training
    model.eval()
    predictions = []
    try:
        for condition in ('matched', 'cross_image', 'mean_language', 'no_feedback'):
            for i, item in enumerate(cache):
                nodes = item['graph_nodes'].unsqueeze(0).to(device)
                evidence = {'score_nodes': nodes}
                if getattr(model, 'attribute_gated_feedback', False):
                    evidence['tag_dimensions'] = item['tag_dimensions']
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                    if condition == 'no_feedback':
                        features = nodes
                    else:
                        if condition == 'matched':
                            bag = item['tag_features']
                        elif condition == 'cross_image':
                            bag = align_bag(cache[donors[i]], item['tag_names'])
                        else:
                            bag = mean_bag[[canonical_index[tag] for tag in item['tag_names']]].to(item['tag_features'].dtype)
                        bag = bag.to(device)
                        features, _ = model.aggregate_tag_features(bag, torch.zeros(len(bag), dtype=torch.long, device=device),
                                                                  1, score_evidence=evidence)
                    output = model.predict_image_outputs(features, score_evidence=evidence)
                total = float(output['total'][0])
                ordinal = output['ordinal_attributes'][0].cpu().tolist()
                if condition == 'matched':
                    if abs(total - item['matched_total']) > 1e-4 or ordinal != item['matched_ordinal']:
                        raise RuntimeError('缓存重放与原验证输出不一致')
                predictions.append({'condition': condition, 'image_key': item['image_key'],
                                    'donor_image_key': cache[donors[i]]['image_key'] if condition == 'cross_image' else None,
                                    'total_pred': total, 'total_gt': item['gt_total'],
                                    'attributes_ordinal': ordinal, 'attributes_gt': item['gt_scores']})
        if sgin_state_digest(model) != before:
            raise RuntimeError('只读语言诊断改变了SGIN参数或缓冲区')
    finally:
        model.train(was_training)
    conditions = {name: scoring_metrics([r for r in predictions if r['condition'] == name])
                  for name in ('matched', 'cross_image', 'mean_language', 'no_feedback')}
    summary = {'images': len(cache), 'seed': seed, 'conditions': conditions,
               'donors': [{'image_key': r['image_key'], 'donor_image_key': cache[donors[i]]['image_key']}
                          for i, r in enumerate(cache)],
               'sgin_unchanged': True, 'matched_replay_verified': True,
               'limitations': ['Tests entire answer-free Qwen context, which also contains visual prefixes and SGIN priors.',
                               'Mean-language control uses unlabeled validation features; diagnostic only, not a deployment model.',
                               'No weights, score thresholds or model-selection rules are tuned by these controls.']}
    return summary, predictions


def save_counterfactuals(directory, summary, predictions, cache):
    root = Path(directory)
    (root / 'feedback_counterfactuals.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    with (root / 'feedback_counterfactual_predictions.jsonl').open('w', encoding='utf-8') as handle:
        for row in predictions:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    torch.save(cache, root / 'feedback_context_cache.pt')
