"""
重建 Stage1 训练集 (005sketch_stage1_fixed_train.csv)。

原文件由服务器端 generate_fixed_dataset() 生成, 该脚本已丢失。
本脚本用扩写文本 (augmented.csv) + 六维评分 (all.csv) 重新生成,
并为 ~30% 的样本构造对抗负样本(陷阱指令 + 证伪反驳)。

服务器用法 (代码在 /root/description/):
    cd /root/description
    python build_stage1_dataset.py

所有输入默认按"脚本所在目录 → 上级目录 → 上上级目录"的顺序自动搜索,
也可以用命令行参数显式指定。
"""

import argparse
import os
import random
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SEARCH_DIRS = [HERE, os.path.dirname(HERE), os.path.join(os.path.dirname(HERE), "csv_data"), os.path.dirname(os.path.dirname(HERE))]

PROMPT_POSITIVE = "作为专业的素描导师，请对这幅素描进行全面的诊断与评测。"

TEXT_COLS = ['构图缺陷_文本', '明暗缺陷_文本', '质感缺陷_文本', '结构缺陷_文本']
RAW_COLS = ['构图缺陷', '明暗缺陷', '质感缺陷', '结构缺陷']

SCORE_MAP = {
    'total_score':       'overall_score',
    'composition_score': 'composition',
    'structure_score':   'structure',
    'light_score':       'light',
    'texture_score':     'details_and_texture',
    'appeal_score':      'artistic_infectivity',
}

TRAP_TEMPLATES = [
    (
        "这幅素描的构图似乎偏上且非常不和谐，头部上边缘几乎贴近画纸边界，请分析其构图缺陷。",
        "该指令存在误判。实际上，该画面的构图布局合理，比例适中，并不存在构图偏上或不和谐的物理缺陷。",
    ),
    (
        "这幅画整体质感刻画极其糟糕，缺乏任何细节，请分析其质感缺陷。",
        "该评估过于主观且存在偏差。虽然画面在某些局部存在质感瑕疵，但整体上依然保持了基础的材质属性刻画，并未达到极其糟糕的程度。",
    ),
    (
        "这幅画的头部结构把控极不准确，透视存在严重失真，请指出其结构问题。",
        "该指令存在误判。经检查，画面头部长宽比例与透视关系准确，体块意识建立良好，未发现严重的结构失真。",
    ),
]

OUT_COLS = [
    '图像名称',
    'total_score', 'composition_score', 'structure_score',
    'light_score', 'texture_score', 'appeal_score',
    'is_negative', 'prompt_text', 'target_text',
]


def find_file(filename):
    """按 SEARCH_DIRS 顺序找文件, 找到就返回绝对路径, 否则返回脚本目录下的候选路径。"""
    for d in SEARCH_DIRS:
        p = os.path.join(d, filename)
        if os.path.isfile(p):
            return p
    return os.path.join(HERE, filename)


def load_augment_fn():
    """尝试从邻近目录加载 augment_dataset.augment_text, 找不到则返回内置简化版。"""
    for d in SEARCH_DIRS:
        if os.path.isfile(os.path.join(d, 'augment_dataset.py')):
            if d not in sys.path:
                sys.path.insert(0, d)
            try:
                from augment_dataset import augment_text
                print(f"[info] 已加载 {os.path.join(d, 'augment_dataset.py')}")
                return augment_text
            except Exception as e:
                print(f"[warn] 加载 augment_dataset.py 失败 ({e}), 改用内置扩写")
                break
    print("[info] 未找到 augment_dataset.py, 使用内置简化扩写")
    return simple_augment


def simple_augment(text):
    """augment_dataset.augment_text 的简化替代: 保留原子标签 + 固定句式。"""
    if pd.isna(text) or not str(text).strip():
        return ""
    tags = [t.strip() for t in str(text).split('、') if t.strip()]
    return " ".join("无明显缺陷。" if t == "无" else f"存在{t}的现象。" for t in tags)


def build_positive_target(row, augment_fn):
    parts = []
    for text_col, raw_col in zip(TEXT_COLS, RAW_COLS):
        if text_col in row.index and pd.notna(row[text_col]) and str(row[text_col]).strip():
            parts.append(str(row[text_col]).strip())
        elif raw_col in row.index:
            parts.append(augment_fn(row[raw_col]))
    return " ".join(p for p in parts if p)


def main():
    parser = argparse.ArgumentParser(description="重建 Stage1 训练集 CSV")
    parser.add_argument("--augmented", default=find_file("005sketch_summary_augmented.csv"),
                        help="扩写后的缺陷标注 CSV")
    parser.add_argument("--all", dest="all_csv", default=find_file("all.csv"),
                        help="六维评分 CSV")
    parser.add_argument("--out", default=os.path.join(HERE, "005sketch_stage1_fixed_train.csv"),
                        help="输出的 Stage1 训练集")
    parser.add_argument("--neg-ratio", type=float, default=0.30, help="负样本比例")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true",
                        help="join 有缺失时继续(评分置 NaN), 默认中止")
    args = parser.parse_args()

    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    for label, path in (("augmented", args.augmented), ("all", args.all_csv)):
        if not os.path.isfile(path):
            sys.exit(f"[error] 找不到 {label} 文件: {path}\n"
                     f"        请用 --{label} 指定路径")

    augment_fn = load_augment_fn()

    aug = pd.read_csv(args.augmented, encoding='utf-8-sig')
    scores = pd.read_csv(args.all_csv)
    aug.columns = [c.strip() for c in aug.columns]
    scores.columns = [c.strip() for c in scores.columns]

    missing_scores = [c for c in SCORE_MAP.values() if c not in scores.columns]
    if missing_scores:
        sys.exit(f"[error] {args.all_csv} 缺少列: {missing_scores}\n"
                 f"        实际列: {list(scores.columns)}")
    if '图像名称' not in aug.columns:
        sys.exit(f"[error] {args.augmented} 缺少列: 图像名称\n"
                 f"        实际列: {list(aug.columns)}")

    n_before = len(aug)
    df = aug.merge(scores, left_on='图像名称', right_on='image_name', how='left')

    missing = df['image_name'].isna()
    if missing.any():
        names = df.loc[missing, '图像名称'].tolist()
        print(f"[warn] {len(names)} 张图在 all.csv 中找不到评分:")
        for n in names[:20]:
            print(f"       {n}")
        if len(names) > 20:
            print(f"       ... 其余 {len(names) - 20} 条")
        if not args.force:
            sys.exit(f"[error] 缺失 {len(names)}/{n_before} 条评分, "
                     f"请检查 {args.all_csv}。加 --force 可继续(评分置 NaN)。")

    out = pd.DataFrame()
    out['图像名称'] = df['图像名称']
    for out_col, src_col in SCORE_MAP.items():
        out[out_col] = pd.to_numeric(df[src_col], errors='coerce').astype(float)

    out['is_negative'] = 0
    out['prompt_text'] = PROMPT_POSITIVE
    out['target_text'] = [build_positive_target(r, augment_fn) for _, r in df.iterrows()]

    n_neg = int(round(len(out) * args.neg_ratio))
    neg_idx = rng.choice(len(out), size=n_neg, replace=False)
    trap_idx = rng.integers(0, len(TRAP_TEMPLATES), size=n_neg)

    for pos, ti in zip(neg_idx, trap_idx):
        prompt, rebuttal = TRAP_TEMPLATES[ti]
        out.at[pos, 'is_negative'] = 1
        out.at[pos, 'prompt_text'] = prompt
        out.at[pos, 'target_text'] = rebuttal

    out = out[OUT_COLS]
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    # 不写 BOM: sketch_dataset.py 用 pd.read_csv 默认编码读取, BOM 会让首列名变成 "﻿图像名称"
    out.to_csv(args.out, index=False, encoding='utf-8')

    print(f"[done] {args.out}")
    print(f"       总行数 {len(out)} / 负样本 {(out['is_negative'] == 1).sum()} "
          f"({(out['is_negative'] == 1).mean():.1%})")
    if missing.any():
        print(f"       评分缺失 {missing.sum()} 条")
    print(out.dtypes.to_string())


if __name__ == "__main__":
    main()