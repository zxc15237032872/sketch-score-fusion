"""Read-only baseline reconciliation. Recompute saved predictions; never train."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import cohen_kappa_score

ATTRS = ['artistic_infectivity', 'composition', 'details_and_texture', 'light', 'structure']


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def key(name):
    return Path(str(name).replace('\\', '/')).stem


def metrics(pred, truth, total, total_truth):
    per_attribute = {name: float(cohen_kappa_score(truth[:, i], pred[:, i],
                     labels=[1, 2, 3, 4, 5], weights='quadratic')) for i, name in enumerate(ATTRS)}
    qwk = math.fsum(per_attribute.values()) / 5
    srocc = float(spearmanr(total_truth, total).statistic)
    return {'QWK': qwk, 'SROCC': srocc, 'joint': qwk + srocc,
            'PLCC': float(pearsonr(total_truth, total).statistic),
            'RMSE': float(np.sqrt(np.mean((total - total_truth) ** 2))),
            'MAE': float(np.abs(total - total_truth).mean()), 'attribute_QWK': per_attribute}


def log_metrics(row):
    qwk, srocc = float(row.Val_Avg_Attr_QWK), float(row.Val_Total_SROCC)
    return {'epoch': int(row.Epoch), 'QWK': qwk, 'SROCC': srocc, 'joint': qwk + srocc,
            'PLCC': float(row.Val_Total_PLCC), 'RMSE': float(row.Val_Total_RMSE),
            'MAE': float(row.Val_Total_MAE),
            'attribute_QWK': {a: float(row['Val_' + a + '_QWK']) for a in ATTRS}}


def saved_metrics(records, continuous_rounding=False):
    pred = np.array([r['pred_attributes'] if continuous_rounding else r['pred_ordinal_attributes']
                     for r in records])
    if continuous_rounding:
        pred = np.rint(pred).clip(1, 5)
    return metrics(pred, np.array([r['gt_attributes'] for r in records]),
                   np.array([r['pred_total'] for r in records]),
                   np.array([r['gt_total'] for r in records]))


def cpu_forward_check(repo, expert, all_csv, image_dir, expected_val):
    """Original monolithic vs current split forward, on four fixed CPU images."""
    import torch
    import torchvision
    from PIL import Image
    torch.set_num_threads(2)
    sys.path.insert(0, str(repo))
    from SGIN.models.sgin_network import SGINet as Original
    from description21.SGIN.models.sgin_network import SGINet as Split
    from SGIN.dataloaders.data_processor import get_dataloaders
    from description21.sgin_teacher import build_transform
    _, loader = get_dataloaders(str(all_csv), str(image_dir), batch_size=16, fold_idx=0, seed=42)
    dataset = loader.dataset
    native_val = {dataset.dataset.data[i]['image_key'] for i in dataset.indices}
    assert native_val == expected_val, 'Original dataloader split differs'
    state = torch.load(expert, map_location='cpu', weights_only=True)
    metadata_keys = [name for name in ('epoch', 'global_step', 'metrics', 'args') if name in state]
    if 'state_dict' in state:
        state = state['state_dict']
    original, split = Original(pretrained=False).eval(), Split(pretrained=False).eval()
    original.load_state_dict(state, strict=True); split.load_state_dict(state, strict=True)
    samples = []
    image_hashes = {}
    for name in sorted(expected_val):
        image_hashes[name] = sha(image_dir / dataset.dataset.real_filename_map[name])
    for i in range(4):
        sample = dataset[i][0]
        item = dataset.dataset.data[dataset.indices[i]]
        path = image_dir / dataset.dataset.real_filename_map[item['image_key']]
        with Image.open(path) as image:
            current = build_transform()(image.convert('L'))
        torch.testing.assert_close(sample, current, rtol=0, atol=0)
        samples.append(sample)
    images = torch.stack(samples)
    with torch.no_grad():
        old_total, old_attrs = original(images)
        f4, nodes = split.encode_image(images)
        new_total, new_attrs = split.score_nodes(nodes)
        torch.testing.assert_close(old_total, new_total, rtol=0, atol=0)
        for name in ATTRS:
            torch.testing.assert_close(old_attrs[name], new_attrs[name], rtol=0, atol=0)
        single_total = torch.cat([split(images[i:i + 1])[0] for i in range(4)])
    return {'checked_images': 4, 'original_split_outputs_exact': True,
            'preprocessed_tensors_exact': True, 'original_dataloader_val_keys_match': True,
            'checkpoint_epoch_metadata_keys': metadata_keys,
            'fp32_cpu_batch1_vs_batch4_total_max_abs': float((single_total - new_total).abs().max()),
            'torch_version': torch.__version__, 'torchvision_version': torchvision.__version__,
            'current_validation_image_sha256': image_hashes,
            'historical_image_byte_identity': 'Not provable: old prediction CSV has no image byte hashes.'}


def render_report(result):
    lines = ['# 第一点评分基线复现补充核对（2026-12-20）', '',
        '本次只读核对，没有训练、替换权重或重写历史实验指标。', '',
        '主要差异是选轮规则：历史汇总按五属性平均QWK＋总分SROCC选中第30轮；'
        '原训练代码的best_expert按总分SROCC保存，原日志最高为第66轮。'
        '当前指定权重的五项属性QWK均与第66轮记录吻合，总分SROCC也非常接近。'
        '权重没有epoch元数据，因此不能把“第66轮”写成从checkpoint直接读出的事实。', '',
        '| 来源 | 属性平均QWK | 总分SROCC | 联合指标 | 总分PLCC | 总分RMSE | 总分MAE |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for label, name in [('论文联合选轮：日志epoch30', 'historical_joint_selected'),
                        ('总分SROCC选轮：日志epoch66', 'historical_total_srocc_selected'),
                        ('当前权重：本次训练前实测', 'loaded_expert_initial'),
                        ('SGIN＋Tag预热epoch1', 'visual_warmup_epoch1')]:
        lines.append('| ' + label + ' | ' + ' | '.join(f"{result[name][k]:.6f}"
                     for k in ['QWK', 'SROCC', 'joint', 'PLCC', 'RMSE', 'MAE']) + ' |')
    checks = result['checks']; cpu = result.get('cpu_forward_check', {})
    lines += ['', '## 已核对的证据', '',
        '- 历史预测CSV重新计算的五个属性QWK与论文所对应第30轮逐项一致；总分指标在CSV导出精度范围内吻合。',
        '- 当前初始化的五个属性QWK与日志第66轮逐项一致，不只是平均数接近。',
        f"- Fold0、seed42，训练{checks['train_images']}张、验证{checks['val_images']}张；历史预测、原划分和当前名单及标签匹配。",
        f"- 总分标签按原代码float32转换后逐图相等；十进制原始表示最大差{checks['total_labels_max_decimal_representation_difference']:.12g}，不把该表示差异判作换了标签。",
        '- QWK均使用原生五个序数头，包含艺术感染力；先按阈值解码为1—5级，再计算各属性QWK并等权平均。',
        '- 当前专家权重SHA256与预热运行保存的初始化SHA256一致；数据CSV哈希也一致。']
    if cpu:
        lines += [f"- 在{cpu['checked_images']}张固定CPU输入上，原单体SGIN与当前拆分实现的全部属性logits及总分逐值一致，预处理张量也逐值一致。",
                  f"- CPU FP32同模型batch1与batch4总分最大绝对差为{cpu['fp32_cpu_batch1_vs_batch4_total_max_abs']:.12g}。",
                  f"- 本次环境：torch {cpu['torch_version']}，torchvision {cpu['torchvision_version']}。"]
    lines += ['', '## 解码诊断与证据边界', '',
        '原生解码为`1 + count(sigmoid(clamp(logits,-12,12)) > 0.5)`。'
        '把`1 + sum(sigmoid(logits))`四舍五入属于另一种算法；'
        f"本次该诊断的平均QWK为{result['diagnostic_only_continuous_rounding']['QWK']:.6f}，不用于替换正式指标或选模。", '',
        '历史checkpoint没有轮次信息，历史预测也没有图像字节哈希。'
        '本次保存了当前268张验证图的SHA256，但不能据此证明历史图像字节完全未变。'
        'CPU四图回放是当前实现的功能检查；全268张指标来自既有逐图预测的重算。'
        '日志与当前实测的细小数值残差，现有证据不足以唯一归因。', '',
        '## 后续比较口径', '',
        '论文历史结果与当前指定权重实测基线分别列出，不混用。'
        '当前权重保持用户指定文件不变，不要求另一份所谓“6月权重”。'
        '正式best继续只按五属性平均QWK＋总分SROCC。'
        '本次预热相对其自身初始化，联合指标下降'
        f"{result['loaded_expert_initial']['joint'] - result['visual_warmup_epoch1']['joint']:.6f}，"
        '同时RMSE改善；不能把原专家已有的高SROCC当成本轮训练带来的提升。', '',
        '完整重算值、五属性明细、输入指纹及当前验证图指纹见[audit.json](audit.json)，'
        '对照表见[comparison.csv](comparison.csv)。本核对不作为新训练实验追加到results.jsonl。', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['historical-log', 'historical-predictions', 'warmup-root', 'all-csv',
                 'expert', 'image-dir', 'output', 'repo']:
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--check-forward', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    log = pd.read_csv(args.historical_log)
    candidate = log[(log.Epoch > 1) & (log.Epoch <= 80)]
    joint_row = candidate.loc[(candidate.Val_Avg_Attr_QWK + candidate.Val_Total_SROCC).idxmax()]
    score_row = log.loc[log.Val_Total_SROCC.idxmax()]
    paper = pd.read_csv(args.historical_predictions)
    paper['key'] = paper.Image_Name.map(key)
    assert len(paper) == 268 and not paper.key.duplicated().any()
    pred = paper[['Pred_' + a for a in ATTRS]].to_numpy(float)
    truth = paper[['Target_' + a for a in ATTRS]].to_numpy(float)
    assert np.array_equal(pred, np.rint(pred)) and np.all((pred >= 1) & (pred <= 5))
    historical = metrics(pred, truth, paper.Pred_Total.to_numpy(float), paper.Target_Total.to_numpy(float))
    joint, score = log_metrics(joint_row), log_metrics(score_row)
    for name in ['QWK', 'SROCC', 'PLCC', 'RMSE', 'MAE']:
        assert abs(historical[name] - joint[name]) < 1e-5, 'Historical predictions/log mismatch: ' + name
    roots = list(args.warmup_root.glob('checkpoints/*/split_manifest.json'))
    assert len(roots) == 1
    cp = roots[0].parent; split = read(roots[0])
    assert sha(args.expert) == split['sgin_initialization_sha256']
    assert sha(args.all_csv) == split['all_csv_sha256']
    initial_records = [json.loads(line) for line in (cp / 'val_image_scores_initial.jsonl').read_text().splitlines()]
    trained_records = [json.loads(line) for line in (cp / 'val_image_scores_epoch1.jsonl').read_text().splitlines()]
    by_key = {r['image_key']: r for r in initial_records}
    assert len(by_key) == 268 and set(by_key) == set(split['val_images']) == set(paper.key)
    all_rows = pd.read_csv(args.all_csv); all_rows['key'] = all_rows.image_name.map(key)
    all_rows = all_rows.drop_duplicates('key').set_index('key')
    decimal_differences = []
    for row in paper.itertuples(index=False):
        current = by_key[row.key]
        values = [float(row.Target_Total), current['gt_total'], float(all_rows.loc[row.key, 'overall_score'])]
        decimal_differences.append(max(values) - min(values))
        # Both original and current datasets use float32 target tensors. CSV's
        # shortest decimal representation is not the exact float64 tensor value.
        assert np.float32(values[0]) == np.float32(values[1]) == np.float32(values[2]), (row.key, values)
        for i, a in enumerate(ATTRS):
            assert float(getattr(row, 'Target_' + a)) == current['gt_attributes'][i] == float(all_rows.loc[row.key, a])
    initial, trained = saved_metrics(initial_records), saved_metrics(trained_records)
    initial_file = read(cp / 'initial_validation_metrics.json')
    trained_file = read(cp / 'epoch_metrics.json')[0]
    for result, stored in [(initial, initial_file), (trained, trained_file)]:
        for name, stored_name in [('QWK', 'Val_Avg_Attr_QWK'), ('SROCC', 'Val_Image_Total_SROCC'),
                                  ('RMSE', 'Val_Image_Total_RMSE')]:
            assert abs(result[name] - stored[stored_name]) < 1e-10
    result = {'audit_kind': 'read_only_no_training', 'historical_joint_selected': joint,
              'historical_total_srocc_selected': score, 'historical_predictions_recomputed': historical,
              'loaded_expert_initial': initial, 'visual_warmup_epoch1': trained,
              'diagnostic_only_continuous_rounding': saved_metrics(initial_records, True),
              'checks': {'fold': 0, 'seed': 42, 'train_images': len(split['train_images']),
                         'val_images': len(by_key), 'image_lists_and_labels_match': True,
                         'total_labels_equal_at_original_float32_precision': True,
                         'total_labels_max_decimal_representation_difference': max(decimal_differences),
                         'paper_per_attribute_QWK_matches_selected_log': all(abs(historical['attribute_QWK'][a] - joint['attribute_QWK'][a]) < 1e-12 for a in ATTRS),
                         'initial_per_attribute_QWK_matches_srocc_selected_log': all(abs(initial['attribute_QWK'][a] - score['attribute_QWK'][a]) < 1e-12 for a in ATTRS)},
              'inputs_sha256': {str(p): sha(p) for p in [args.historical_log, args.historical_predictions,
                                                        args.expert, args.all_csv, roots[0]]},
              'checkpoint_epoch_is_inferred_not_metadata': True}
    if args.check_forward:
        result['cpu_forward_check'] = cpu_forward_check(args.repo, args.expert, args.all_csv,
                                                       args.image_dir, set(by_key))
    (args.output / 'audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    rows = [{'record': name, **{k: values[k] for k in ['QWK', 'SROCC', 'joint', 'PLCC', 'RMSE', 'MAE']}}
            for name, values in [('paper_selected_epoch30', joint), ('log_srocc_selected_epoch66', score),
                                  ('loaded_expert_initial', initial), ('visual_warmup_epoch1', trained)]]
    with (args.output / 'comparison.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (args.output / 'REPORT.md').write_text(render_report(result), encoding='utf-8')
    print(json.dumps({'rows': rows, 'checks': result['checks'],
                      'cpu_forward': {k: v for k, v in result.get('cpu_forward_check', {}).items()
                                      if k != 'current_validation_image_sha256'}}, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()
