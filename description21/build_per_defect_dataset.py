"""
构建 "单缺陷" 格式的 Stage1 训练集 (005sketch_stage1_per_defect_train.csv)。

与原 4 维度格式的区别:
    原格式 : 1 图 = 1 样本, target 把 4 个维度的缺陷全背一遍, scores=[6]
    新格式 : 1 图 = 25 样本(25 个原子标签各一条), 每条只问一个标签的有无,
             target 是一句话, scores=[总分, 该维度分], has_defect=该标签有无

为什么按 "原子标签" 而不是 "维度" 展开:
    MIL 的职责是从图里挑出支撑结论的 patch。问 "质感有问题吗" 需要同时点亮
    8 个分散区域, 监督信号弥散; 问 "鼻子质感有问题吗" 靶区就只有一个鼻子。
    单标签监督才能让热力图学会聚焦。

本脚本自包含: VARIANTS_DICT / 追问模板 / 维度映射全部内置, 不依赖
augment_dataset.py (服务器上没有这个文件)。

服务器用法:
    cd /root/description
    python build_per_defect_dataset.py

本地/服务器路径差异通过 "脚本目录 → 上级 → 上上级" 自动搜索 + 命令行参数解决。
"""

import argparse
import os
import random
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SEARCH_DIRS = [HERE, os.path.dirname(HERE), os.path.join(os.path.dirname(HERE), "csv_data"), os.path.dirname(os.path.dirname(HERE))]

# ---------------------------------------------------------------------------
# 25 个原子缺陷标签 × 3 个自然语言变体 (取自 augment_dataset.py, 此处内置以便自包含)
# ---------------------------------------------------------------------------
VARIANTS_DICT = {
    # --- 构图 (5) ---
    "头顶天": [
        "画面上端空间局促，颅骨顶部与画纸边缘距离过近。",
        "构图偏上，头部上边缘几乎贴近画纸边界。",
        "头部起幅位置偏高，导致上方缺乏必要的留白与透气空间。",
    ],
    "动态僵硬": [
        "人物姿态缺乏生动性，头颈肩的动势关系显得较为刻板。",
        "整体动态线不够自然，人物显得有些僵直、拘谨。",
        "人物内在动势未能有效传达，整体姿态处理显得过于生硬。",
    ],
    "空间感缺失": [
        "画面透视关系薄弱，前后纵深与空间体积未能有效拉开。",
        "构图与形体显得扁平，缺乏必要的空间纵深暗示。",
        "前后虚实关系处理不当，未能营造出强烈的空间纵深错觉。",
    ],
    "极大极小": [
        "主体物在画幅中的比例失衡，导致构图呈现过大或过小的极端状态。",
        "人物比例与画纸尺寸不协调，画面撑得太满或缩得太小。",
        "人物整体构图比例失调，未能与画纸边界形成合适的空间呼应。",
    ],
    "视觉留白不足": [
        "画面四周缺乏呼吸感，负形空间被过度挤压。",
        "构图安排过满，边缘留白过少导致视觉上显得拥挤。",
        "周围的负形空间被过度填满，画面视觉感受过于压抑。",
    ],
    # --- 明暗 (6) ---
    "头发明暗处理欠佳": [
        "发型区块的黑白灰层次不够明确，受光与背光面的体积感较弱。",
        "发丝的光影交待含糊，没有通过明暗反差塑造出头发的厚度。",
        "头发受光面与背光面的明暗分组不够清晰，缺乏体积塑造。",
    ],
    "明暗交界线处理欠佳": [
        "明暗交界线的虚实过渡生硬，未能准确依附于骨骼与肌肉的转折起伏。",
        "交界线找得不够准，导致亮暗两部的衔接缺乏形体逻辑。",
        "形体转折的最暗处找得不够准确，导致交界线处理含糊不清。",
    ],
    "脖子明暗处理欠佳": [
        "颈部圆柱体的受光与投影关系交代不清，缺乏向后退的体积感。",
        "脖子的明暗层次不够丰富，特别是下颌投影的处理略显生硬。",
        "下颌在颈部的投影处理不当，脖子整体的暗部调子未能压下去。",
    ],
    "色调没有拉开": [
        "整体黑白灰关系趋于雷同，缺乏明确的明暗对比与反差。",
        "画面的色调过于灰暗或单一，亮部不够亮，暗部不够暗。",
        "各个区域的固有色与光影明暗相互混杂，缺乏清晰的素描调子阶梯。",
    ],
    "衣服明暗处理欠佳": [
        "衣物褶皱的受光与背光关系缺乏梳理，光影逻辑不够严谨。",
        "衣服部分的明暗对比偏弱，未能有效衬托上部头部的体积。",
        "衣服作为次要部分的虚实处理偏弱，明暗调子显得过于平坦。",
    ],
    "整体明暗不一致": [
        "画面光源逻辑存在冲突，各部位的受光角度未能保持统一。",
        "整体光影关系出现脱节，不同区域的明暗对比缺乏整体协调性。",
        "部分细节的明暗刻画与整体光照逻辑相悖，光影系统出现混乱。",
    ],
    # --- 质感 (8) ---
    "嘴部质感塑造欠佳": [
        "唇部的肌肉松紧与皮肤质感表达不足，缺乏应有的肉感与体积。",
        "嘴唇边缘线处理过于生硬，未能表现出唇部柔软的质感特质。",
        "嘴唇局部的肉感与高光刻画不足，整体质感显得干瘪。",
    ],
    "眼睛质感塑造欠佳": [
        "眼球的玻璃体通透感以及眼皮的肉感表达不够充分。",
        "眼部细节刻画流于表面，未能深入表现出瞳孔与眼白的不同材质对比。",
        "眼睛的高光与反光处理较为沉闷，未能表现出晶体的通透质感。",
    ],
    "耳朵质感塑造欠佳": [
        "耳廓的软骨质感与厚度表现不足，灰层次过渡不够细腻。",
        "耳朵的刻画缺乏肉感，形体转折处的笔触显得较为粗糙。",
        "软骨局部的边缘线虚实缺乏变化，导致耳朵的质感处理过于生硬。",
    ],
    "鼻子质感塑造欠佳": [
        "鼻头的软骨与鼻翼的肉感区分不明显，缺乏立体的材质表现。",
        "鼻部的高光与暗部过渡不够润泽，未能体现出皮肤的紧绷感。",
        "鼻尖部分的用笔未能准确交代出鼻骨与软骨的紧实物理质感。",
    ],
    "颧骨质感塑造欠佳": [
        "颧骨高点处的皮肤张力与骨骼硬度表现较为薄弱。",
        "颧骨区域的灰调子过渡不够平滑，导致皮肤质感显得有些粗糙。",
        "骨点突起处的排线缺乏张力，颧骨局部的皮肤质感表现不够紧实。",
    ],
    "轮廓线质感塑造欠佳": [
        "外轮廓线处理过于刻板，缺乏毛发或皮肤边缘应有的虚实与松紧变化。",
        "边缘线一抠到底，没有通过线条的轻重缓急来暗示形体的空间与材质。",
        "形体边缘的转折处理犹如铁丝般生硬，缺乏空间与材质的暗示。",
    ],
    "整体质感塑造欠佳": [
        "画面各部分的材质属性缺乏针对性刻画，整体排线显得较为单一。",
        "未能通过笔触的变化有效区分皮肤、毛发与衣物的不同质感。",
        "不同部位的材质差异未能拉开，整体的质感表现显得高度雷同。",
    ],
    "画面质感塑造欠佳": [
        "画面表面的碳粉或铅笔排线浮于纸面，缺乏深入形体内部的厚重感。",
        "笔触的组织过于凌乱或板结，削弱了画面整体的素描材质美感。",
        "整体排线质感略显粗糙浮躁，削弱了素描应有的深沉美感。",
    ],
    # --- 结构 (6) ---
    "头部结构把控不准": [
        "头骨的基本形体与透视关系存在偏差，整体比例不够严谨。",
        "头部的长宽比例或透视缩变出现失真，未能准确建立体块意识。",
        "头骨的基础结构框架存在明显形变，未建立严谨的体积意识。",
    ],
    "脸部轮廓把控不准": [
        "脸部外轮廓的起伏转折找得不够准确，未能严谨贴合内部骨骼的生长规律。",
        "面部边缘线的形体特征把握存在偏差，导致脸型特征不够明确。",
        "下颌骨到颧骨的外侧轮廓形发生走样，未能严谨贴合骨骼生长规律。",
    ],
    "眼睛结构把控不准": [
        "眼球嵌于眼眶内的球体意识较弱，内外眼角及上下眼睑的透视关系不够准确。",
        "眼部的形体结构不够严谨，缺乏对眉弓与眼窝纵深关系的准确理解。",
        "未能准确理解眼皮包裹眼球的厚度，局部结构转折交代不清。",
    ],
    "鼻子结构把控不准": [
        "鼻根、鼻梁至鼻头的梯形体块意识不强，底面与侧面的透视关系存在误差。",
        "鼻部的骨骼与软骨转折找得不够准，导致鼻子缺乏坚实的结构支撑。",
        "鼻翼的厚度与鼻底空间处理扁平，鼻子的结构块面缺乏立体支撑。",
    ],
    "嘴部结构把控不准": [
        "口轮匝肌的圆柱体积感表现微弱，上下唇的穿插覆盖关系不够严密。",
        "嘴部的形体透视存在问题，嘴角与人中的结构位置没有找准。",
        "上唇在下唇上的投影与形体包裹交代含糊，嘴巴的结构透视偏平。",
    ],
    "耳朵结构把控不准": [
        "耳轮、对耳轮及耳垂的内外穿插关系交代不清，缺乏准确的形体逻辑。",
        "耳朵局部的透视变形处理不当，未能准确表现出其依附于头侧的倾斜角度。",
        "耳蜗内部的结构起伏梳理不清，形体转折显得混淆含糊。",
    ],
}

# "无缺陷" 的通用回答
NO_DEFECT_SENTENCES = [
    "该属性表现稳定，基本符合解剖结构与光影逻辑。",
    "形体与排线处理得当，未发现明显的局部技术硬伤。",
    "该维度的处理手法相对成熟，维持了良好的画面整体严谨性。",
]

# ---------------------------------------------------------------------------
# 维度的中文名 / 缺陷列名 / all.csv 分数列名 / 该维度下的原子标签
# ---------------------------------------------------------------------------
DIMENSIONS = {
    "构图": {
        "defect_col": "构图缺陷",
        "score_col": "composition",
        "tags": ["头顶天", "动态僵硬", "空间感缺失", "极大极小", "视觉留白不足"],
    },
    "明暗": {
        "defect_col": "明暗缺陷",
        "score_col": "light",
        "tags": ["头发明暗处理欠佳", "明暗交界线处理欠佳", "脖子明暗处理欠佳",
                 "色调没有拉开", "衣服明暗处理欠佳", "整体明暗不一致"],
    },
    "质感": {
        "defect_col": "质感缺陷",
        "score_col": "details_and_texture",
        "tags": ["嘴部质感塑造欠佳", "眼睛质感塑造欠佳", "耳朵质感塑造欠佳",
                 "鼻子质感塑造欠佳", "颧骨质感塑造欠佳", "轮廓线质感塑造欠佳",
                 "整体质感塑造欠佳", "画面质感塑造欠佳"],
    },
    "结构": {
        "defect_col": "结构缺陷",
        "score_col": "structure",
        "tags": ["头部结构把控不准", "脸部轮廓把控不准", "眼睛结构把控不准",
                 "鼻子结构把控不准", "嘴部结构把控不准", "耳朵结构把控不准"],
    },
}

# 每个原子标签对应的追问句式。所有问句的极性保持一致(问 "是否存在该缺陷"),
# 这样 has_defect 的语义在 25 个标签间统一。
PROMPT_MAP = {
    "头顶天":               "这幅素描的头顶上方空间是否过于局促？",
    "动态僵硬":             "这幅素描的人物动态是否显得僵硬？",
    "空间感缺失":           "这幅素描是否存在空间感缺失的问题？",
    "极大极小":             "这幅素描的主体比例是否过大或过小？",
    "视觉留白不足":         "这幅素描的视觉留白是否不足？",

    "头发明暗处理欠佳":     "这幅素描的头发明暗处理是否欠佳？",
    "明暗交界线处理欠佳":   "这幅素描的明暗交界线处理是否欠佳？",
    "脖子明暗处理欠佳":     "这幅素描的脖子明暗处理是否欠佳？",
    "色调没有拉开":         "这幅素描的色调是否没有拉开？",
    "衣服明暗处理欠佳":     "这幅素描的衣服明暗处理是否欠佳？",
    "整体明暗不一致":       "这幅素描的整体明暗是否不一致？",

    "嘴部质感塑造欠佳":     "这幅素描的嘴部质感塑造是否欠佳？",
    "眼睛质感塑造欠佳":     "这幅素描的眼睛质感塑造是否欠佳？",
    "耳朵质感塑造欠佳":     "这幅素描的耳朵质感塑造是否欠佳？",
    "鼻子质感塑造欠佳":     "这幅素描的鼻子质感塑造是否欠佳？",
    "颧骨质感塑造欠佳":     "这幅素描的颧骨质感塑造是否欠佳？",
    "轮廓线质感塑造欠佳":   "这幅素描的轮廓线质感塑造是否欠佳？",
    "整体质感塑造欠佳":     "这幅素描的整体质感塑造是否欠佳？",
    "画面质感塑造欠佳":     "这幅素描的画面质感塑造是否欠佳？",

    "头部结构把控不准":     "这幅素描的头部结构把控是否不准？",
    "脸部轮廓把控不准":     "这幅素描的脸部轮廓把控是否不准？",
    "眼睛结构把控不准":     "这幅素描的眼睛结构把控是否不准？",
    "鼻子结构把控不准":     "这幅素描的鼻子结构把控是否不准？",
    "嘴部结构把控不准":     "这幅素描的嘴部结构把控是否不准？",
    "耳朵结构把控不准":     "这幅素描的耳朵结构把控是否不准？",
}

# 六维评分 + has_defect 一起放进 scores 张量, 顺序必须与 ATTR_ORDER 一致:
#     scores[:, 0]     = 总分
#     scores[:, 1:6]   = 5 个属性分 (有序回归监督)
#     scores[:, 6]     = has_defect (MIL 二分类监督)
ATTR_ORDER = [
    ('total_score',     'overall_score'),
    ('composition_score', 'composition'),
    ('structure_score', 'structure'),
    ('light_score',     'light'),
    ('texture_score',   'details_and_texture'),
    ('appeal_score',    'artistic_infectivity'),
]
SCORE_COLS = [c for c, _ in ATTR_ORDER]
TEXT_COLS = ['dimension', 'tag', 'has_defect', 'prompt_text', 'target_text']
OUT_COLS = ['图像名称'] + SCORE_COLS + TEXT_COLS


def find_file(filename):
    for d in SEARCH_DIRS:
        p = os.path.join(d, filename)
        if os.path.isfile(p):
            return p
    return os.path.join(HERE, filename)


def parse_tags(cell):
    """把 "头顶天、空间感缺失" 解析成 ['头顶天', '空间感缺失']; "无"/空 → []"""
    if pd.isna(cell):
        return []
    return [t.strip() for t in str(cell).split('、') if t.strip() and t.strip() != '无']


def defect_sentence(tag, rng):
    """命中缺陷时的一句话: 随机取 原始句式 或 该标签的 3 个变体之一。"""
    options = [f"存在{tag}的现象。"] + VARIANTS_DICT.get(tag, [])
    return rng.choice(options)


def no_defect_sentence(rng):
    options = ["无明显缺陷。"] + NO_DEFECT_SENTENCES
    return rng.choice(options)


def main():
    parser = argparse.ArgumentParser(description="构建单缺陷格式的 Stage1 训练集")
    parser.add_argument("--augmented", default=find_file("005sketch_summary_augmented.csv"),
                        help="含 4 个中文缺陷标签列的 CSV")
    parser.add_argument("--all", dest="all_csv", default=find_file("all.csv"),
                        help="六维评分 CSV")
    parser.add_argument("--out", default=os.path.join(HERE, "005sketch_stage1_per_defect_train.csv"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true",
                        help="join 有缺失时继续(评分置 NaN), 默认中止")
    args = parser.parse_args()

    random.seed(args.seed)
    rng = random.Random(args.seed)

    for label, path in (("augmented", args.augmented), ("all", args.all_csv)):
        if not os.path.isfile(path):
            sys.exit(f"[error] 找不到 {label} 文件: {path}\n        请用 --{label} 指定路径")

    aug = pd.read_csv(args.augmented, encoding='utf-8-sig')
    scores = pd.read_csv(args.all_csv)
    aug.columns = [c.strip() for c in aug.columns]
    scores.columns = [c.strip() for c in scores.columns]

    if '图像名称' not in aug.columns:
        sys.exit(f"[error] {args.augmented} 缺少列: 图像名称\n        实际列: {list(aug.columns)}")
    need_score_cols = [src for _, src in ATTR_ORDER]
    missing_score_cols = [c for c in need_score_cols if c not in scores.columns]
    if missing_score_cols:
        sys.exit(f"[error] {args.all_csv} 缺少列: {missing_score_cols}\n"
                 f"        实际列: {list(scores.columns)}")
    missing_defect_cols = [d['defect_col'] for d in DIMENSIONS.values() if d['defect_col'] not in aug.columns]
    if missing_defect_cols:
        sys.exit(f"[error] {args.augmented} 缺少缺陷列: {missing_defect_cols}\n"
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

    rows = []
    for _, r in df.iterrows():
        base = {'图像名称': r['图像名称']}
        for out_col, src_col in ATTR_ORDER:
            v = r[src_col]
            base[out_col] = float(v) if pd.notna(v) else float('nan')
        for dim_cn, dim in DIMENSIONS.items():
            present = set(parse_tags(r[dim['defect_col']]))
            for tag in dim['tags']:
                has = 1 if tag in present else 0
                row = dict(base)
                row.update({
                    'dimension': dim_cn,
                    'tag': tag,
                    'has_defect': has,
                    'prompt_text': PROMPT_MAP[tag],
                    'target_text': defect_sentence(tag, rng) if has else no_defect_sentence(rng),
                })
                rows.append(row)

    out = pd.DataFrame(rows, columns=OUT_COLS)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    # 不写 BOM: sketch_dataset.py 用 pd.read_csv 默认编码读取, BOM 会让首列名变成 "﻿图像名称"
    out.to_csv(args.out, index=False, encoding='utf-8')

    n_pos = int((out['has_defect'] == 1).sum())
    print(f"[done] {args.out}")
    print(f"       图像 {n_before} 张 × 25 标签 = {len(out)} 条")
    print(f"       有缺陷 {n_pos} ({n_pos / len(out):.1%}) / 无缺陷 {len(out) - n_pos}")

    print("\n       各维度分布:")
    for dim_cn in DIMENSIONS:
        sub = out[out['dimension'] == dim_cn]
        p = int((sub['has_defect'] == 1).sum())
        print(f"         {dim_cn}: {len(sub):>6} 条, 有缺陷 {p:>5} ({p / max(len(sub), 1):.1%})")

    print("\n       标签命中率 (Top/Bottom 5):")
    per_tag = out.groupby('tag')['has_defect'].agg(['sum', 'size'])
    per_tag['rate'] = per_tag['sum'] / per_tag['size']
    per_tag = per_tag.sort_values('rate', ascending=False)
    for tag, r_ in pd.concat([per_tag.head(5), per_tag.tail(5)]).iterrows():
        print(f"         {tag:<20} {int(r_['sum']):>5}/{int(r_['size']):<5} ({r_['rate']:.1%})")

    if missing.any():
        print(f"\n       评分缺失 {int(missing.sum())} 条")
    print()
    print(out.dtypes.to_string())


if __name__ == "__main__":
    main()