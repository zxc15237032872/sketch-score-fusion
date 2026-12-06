#!/usr/bin/env python3
"""从候选样本中优先选取高分并抽样，合并到基础 CSV 并输出新 CSV。

用法示例:
python tools/sample_candidates.py \
  --base dataset_100/all.csv \
  --candidates "D:\\2024study\\project\\study\\face\\001\\buffer\\TAVAR\\001\\all.csv" \
  --out dataset_100/all_with_300.csv \
  --n 300
"""
import argparse
import os
import sys
import pandas as pd


def detect_score_col(df):
    for name in ['score', 'rating', 'score_value', 'label', 'score1']:
        if name in df.columns:
            return name
    # try fuzzy
    for c in df.columns:
        lc = c.lower()
        if 'score' in lc or 'rating' in lc or 'label' == lc:
            return c
    return None


def detect_id_col(df):
    for name in ['img', 'image', 'filename', 'file', 'path', 'img_name']:
        if name in df.columns:
            return name
    for c in df.columns:
        lc = c.lower()
        if any(k in lc for k in ('img', 'file', 'path', 'name')):
            return c
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', required=True, help='基础 CSV 路径（原始所有样本）')
    p.add_argument('--candidates', required=True, help='候选 CSV（500 张）')
    p.add_argument('--out', required=True, help='输出新的 CSV 路径')
    p.add_argument('--n', type=int, default=300, help='从候选中抽取数量')
    p.add_argument('--top_frac', type=float, default=0.1, help='优先保留的高分比例（默认 0.1）')
    p.add_argument('--base-root', default=None, help='基础 CSV 中图片的根路径（可选）')
    p.add_argument('--cand-root', default=None, help='候选 CSV 中图片的根路径（可选）')
    p.add_argument('--target-root', default=None, help='输出 CSV 中图片路径应使用的根路径（可选）')
    args = p.parse_args()

    base_csv = args.base
    cand_csv = args.candidates
    out_csv = args.out
    n = args.n

    if not os.path.exists(base_csv):
        print('基础 CSV 不存在:', base_csv)
        sys.exit(1)
    if not os.path.exists(cand_csv):
        print('候选 CSV 不存在:', cand_csv)
        sys.exit(1)

    base = pd.read_csv(base_csv)
    cand = pd.read_csv(cand_csv)


    def normalize_paths(df, id_col, src_root=None, target_root=None):
        if id_col is None:
            return df
        col = id_col
        values = df[col].astype(str)
        # 若 target_root 提供并且 src_root 是前缀，则替换前缀
        if target_root:
            if src_root:
                values = values.apply(lambda v: v.replace(src_root, target_root) if v.startswith(src_root) else v)
            else:
                # 如果没有 src_root，但值看起来是文件名（没有分隔符），则加入 target_root
                def add_if_basename(v):
                    if os.path.sep in v or ('/' in v):
                        return v
                    return os.path.join(target_root, v)
                values = values.apply(add_if_basename)
        else:
            # 没有 target_root，但提供 src_root 且值为 basename 时，加入 src_root 以生成完整路径
            if src_root:
                def add_src_if_basename(v):
                    if os.path.sep in v or ('/' in v):
                        return v
                    return os.path.join(src_root, v)
                values = values.apply(add_src_if_basename)
        df[col] = values
        return df


    id_col_base = detect_id_col(base)
    id_col_cand = detect_id_col(cand)
    score_col = detect_score_col(cand)

    print('基础行数:', len(base))
    print('候选行数:', len(cand))
    print('检测到 id 列:', id_col_cand)
    print('检测到 score 列:', score_col)

    # 规范化路径：根据传入的根路径参数调整 CSV 中的图片路径字段
    base = normalize_paths(base, id_col_base, src_root=args.base_root, target_root=args.target_root)
    cand = normalize_paths(cand, id_col_cand, src_root=args.cand_root, target_root=args.target_root)

    # 去除候选中已存在于 base 的样本（如果能检测到 id 列）
    if id_col_base and id_col_cand and id_col_base == id_col_cand:
        existing_ids = set(base[id_col_base].astype(str))
        cand = cand[~cand[id_col_cand].astype(str).isin(existing_ids)].copy()
        print('去重后候选行数:', len(cand))

    if len(cand) <= n:
        chosen = cand.copy()
        print('候选数小于等于请求数，全部加入（%d）' % len(chosen))
    else:
        if score_col is not None:
            # 先取高分（top_frac）中的全部，如果超过 n，再按得分降序取前 n
            top_thresh = cand[score_col].quantile(1 - args.top_frac)
            high = cand[cand[score_col] >= top_thresh].copy()
            rest = cand[cand[score_col] < top_thresh].copy()
            print('高分阈值 (quantile):', top_thresh, '高分数:', len(high))

            chosen = []
            # 优先全部保留高分（如果高分数量 > n，则按降序取 n）
            if len(high) >= n:
                chosen = high.sort_values(score_col, ascending=False).head(n)
            else:
                chosen = high
                need = n - len(high)
                # 从 rest 中按得分概率采样（高分更可能被选中）
                if len(rest) <= need:
                    chosen = pd.concat([chosen, rest])
                else:
                    # 按得分归一化作为概率
                    probs = None
                    if rest[score_col].max() > rest[score_col].min():
                        probs = (rest[score_col] - rest[score_col].min())
                        probs = probs / probs.sum()
                        sampled = rest.sample(n=need, weights=probs, random_state=42)
                    else:
                        sampled = rest.sample(n=need, random_state=42)
                    chosen = pd.concat([chosen, sampled])
            chosen = chosen.reset_index(drop=True)
        else:
            # 无得分列，直接随机抽样
            chosen = cand.sample(n=n, random_state=42).reset_index(drop=True)

    # 合并并保存
    out_df = pd.concat([base, chosen], ignore_index=True)
    out_df.to_csv(out_csv, index=False)

    print('输出完成:', out_csv)
    print('输出总行数:', len(out_df), '其中新增:', len(chosen))


if __name__ == '__main__':
    main()
