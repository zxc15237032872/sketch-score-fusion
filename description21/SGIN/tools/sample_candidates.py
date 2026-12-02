#!/usr/bin/env python3
"""追加候选样本: 从候选 CSV 里选取高分样本, 合并到基础 CSV 里。

示例用法:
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
    _HERE = os.path.dirname(os.path.abspath(__file__))
    _SGIN = os.path.dirname(_HERE)
    _PARENT = os.path.dirname(_SGIN)
    _CSV = os.path.join(_PARENT, 'csv_data')
    p = argparse.ArgumentParser()
    p.add_argument('--base', default=os.path.join(_CSV, 'all.csv'),
                   help='基础 CSV: 原始已训练样本')
    p.add_argument('--candidates', default=None,
                   help='候选 CSV: 500 条待筛选样本')
    p.add_argument('--out', default=os.path.join(_CSV, 'all_with_candidates.csv'),
                   help='合并后的 CSV 输出路径')
    p.add_argument('--n', type=int, default=300, help='从候选里抽取数量')
    p.add_argument('--top_frac', type=float, default=0.1,
                   help='高分端的比例阈值, 默认 0.1 (前 10%)')
    p.add_argument('--base-root', default=None,
                   help='基础 CSV 图片的根路径 (可选)')
    p.add_argument('--cand-root', default=None,
                   help='候选 CSV 图片的根路径 (可选)')
    p.add_argument('--target-root', default=None,
                   help='输出 CSV 图片路径应使用的根路径 (可选)')
    args = p.parse_args()

    base_csv = args.base
    cand_csv = args.candidates
    out_csv = args.out
    n = args.n

    if cand_csv is None:
        print('候选 CSV (--candidates) 未提供, 无法筛选')
        sys.exit(1)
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
        if target_root:
            if src_root:
                values = values.apply(
                    lambda v: v.replace(src_root, target_root)
                    if v.startswith(src_root) else v
                )
            else:
                def add_if_basename(v):
                    if os.path.sep in v or '/' in v:
                        return v
                    return os.path.join(target_root, v)
                values = values.apply(add_if_basename)
        else:
            if src_root:
                def add_src_if_basename(v):
                    if os.path.sep in v or '/' in v:
                        return v
                    return os.path.join(src_root, v)
                values = values.apply(add_src_if_basename)
        df[col] = values
        return df

    id_col_base = detect_id_col(base)
    id_col_cand = detect_id_col(cand)
    score_col = detect_score_col(cand)

    print('基础样本数:', len(base))
    print('候选样本数:', len(cand))
    print('候选 id 列:', id_col_cand)
    print('候选 score 列:', score_col)

    base = normalize_paths(base, id_col_base,
                           src_root=args.base_root, target_root=args.target_root)
    cand = normalize_paths(cand, id_col_cand,
                           src_root=args.cand_root, target_root=args.target_root)

    if id_col_base and id_col_cand and id_col_base == id_col_cand:
        existing_ids = set(base[id_col_base].astype(str))
        cand = cand[~cand[id_col_cand].astype(str).isin(existing_ids)].copy()
        print('去重后候选样本数:', len(cand))

    if len(cand) <= n:
        chosen = cand.copy()
        print('候选量小于等于需求, 全部保留 (%d 条)' % len(chosen))
    else:
        if score_col is not None:
            top_thresh = cand[score_col].quantile(1 - args.top_frac)
            high = cand[cand[score_col] >= top_thresh].copy()
            rest = cand[cand[score_col] < top_thresh].copy()
            print('高分阈值 (quantile):', top_thresh, '高分样本数:', len(high))

            if len(high) >= n:
                chosen = high.sort_values(score_col, ascending=False).head(n)
            else:
                chosen = high
                need = n - len(high)
                if len(rest) <= need:
                    chosen = pd.concat([chosen, rest])
                else:
                    probs = None
                    if rest[score_col].max() > rest[score_col].min():
                        probs = rest[score_col] - rest[score_col].min()
                        probs = probs / probs.sum()
                        sampled = rest.sample(n=need, weights=probs, random_state=42)
                    else:
                        sampled = rest.sample(n=need, random_state=42)
                    chosen = pd.concat([chosen, sampled])
            chosen = chosen.reset_index(drop=True)
        else:
            chosen = cand.sample(n=n, random_state=42).reset_index(drop=True)

    out_df = pd.concat([base, chosen], ignore_index=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)) or '.', exist_ok=True)
    out_df.to_csv(out_csv, index=False)

    print('已输出:', out_csv)
    print('合并后样本总数:', len(out_df), '本次新增:', len(chosen))


if __name__ == '__main__':
    main()