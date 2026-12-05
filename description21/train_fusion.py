"""
train_fusion.py — SGIN(小模型评分) + Qwen2.5-VL(大模型描述) 融合训练入口。

架构（对应 `fusion_framework.py`）：
    SGIN(ResNet50, SketchSiam 100ep 初始化, 全参数训练)
        └─ 5 属性分(含 appeal) + 总分 + 图节点  ──① 软提示──▶ Qwen2.5-VL
    Qwen2.5-VL-7B(LoRA, Vision Encoder 冻结)
        └─ 缺陷描述文本
            ② 无答案上下文表征 → 有界残差路由，校准 SGIN 5 属性分
            ③ 同图多正例跨模态对比对齐
            ④ 可靠性门控在线蒸馏（Qwen 评分辅助头 → SGIN 评分头）
            ⑤ 语言条件化 MIL（vision patch 网格 × tag 文本 query）
    融合输出：calibrated 5 属性分 + fused total

数据契约：
    - CSV 为单缺陷格式 `_002.csv`：一行 = 一张图 × 一个 tag
    - scores = [total, composition, light, texture, structure, appeal, has_defect]
    - 评分 5 维（含 appeal） vs 描述 4 维（构图/明暗/质感/结构）
    - 切分：StratifiedKFold(5) 按 total_score // 5 分层，同图严格隔离
    - SGIN 初始化：SketchSiam 100 epoch 自监督 backbone（禁止 ImageNet）

远程运行示例：
    python train_fusion.py \
        --csv "$CSV_PATH" --img-dir "$IMAGE_DIR" \
        --vision-cache "$CACHE_PATH" --model-dir "$MODEL_DIR" \
        --sgin-root ./SGIN \
        --ssl-backbone ./SGIN/checkpoints/ssl_pretrain/resnet50_sketch_epoch100.pth \
        --output-dir ./runs/fusion --fold 0

冒烟（远程，cache 路径）：
    python train_fusion.py --img-dir "$IMAGE_DIR" --csv "$CSV_PATH" \
        --vision-cache "$CACHE_PATH" --model-dir "$MODEL_DIR" \
        --output-dir ./runs/fusion_smoke --smoke-steps 3 --smoke-eval-batches 2 \
        --gen-eval-batches 1 --num-workers 0
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from tqdm.auto import tqdm

from fusion_framework import (
    DATASET_ATTR_ORDER,
    DEFAULT_IM_START_TOKEN_ID,
    DEFAULT_IMAGE_PAD_TOKEN_ID,
    SketchFusionFramework,
)
from sketch_fusion_dataset import SketchFusionDataset


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SGIN_ROOT = os.path.join(SCRIPT_DIR, "SGIN")
DEFAULT_SSL_BACKBONE = os.path.join(
    DEFAULT_SGIN_ROOT, "checkpoints", "ssl_pretrain", "resnet50_sketch_epoch100.pth"
)

ATTR_NAMES_CN = {
    "composition": "构图",
    "light": "明暗",
    "texture": "质感",
    "structure": "结构",
    "appeal": "艺术感染力",
}


# ---------------------------------------------------------------------------
# 随机性 / 参数
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SGIN + Qwen2.5-VL 双模型融合训练（五通道交互）"
    )

    # ---- 数据 ----
    data = parser.add_argument_group("数据")
    data.add_argument(
        "--csv", default=os.environ.get(
            "CSV_PATH", "005sketch_stage1_per_defect_train_002.csv"
        ),
        help="单缺陷格式 CSV（一行 = 一张图 × 一个 tag）",
    )
    data.add_argument(
        "--all-csv", default=os.path.join(os.path.dirname(SCRIPT_DIR), "csv_data", "all.csv"),
        help="用于 StratifiedKFold 的 all.csv；不存在时回退到 --csv 去重图片",
    )
    data.add_argument("--img-dir", default=os.environ.get("IMAGE_DIR"),
                      help="图片目录（必填；SGIN 分支每步都要读原图）")
    data.add_argument("--vision-cache", default=os.environ.get("CACHE_PATH"),
                      help="预提取 vision cache；不传则走在线视觉编码（较慢）")
    data.add_argument("--num-workers", type=int, default=4)
    data.add_argument("--lang-source", choices=("tag", "tag_dim", "prompt"), default="tag",
                      help="MIL 语言 query 来源；默认 tag")
    data.add_argument("--lang-max-length", type=int, default=256)

    # ---- 切分 ----
    split = parser.add_argument_group("切分")
    split.add_argument("--fold", type=int, default=0)
    split.add_argument("--folds", type=int, default=5)

    # ---- 模型 ----
    model = parser.add_argument_group("模型")
    model.add_argument(
        "--model-dir", default=os.environ.get("MODEL_DIR", ""),
        help="Qwen2.5-VL-7B-Instruct 本地目录",
    )
    model.add_argument("--sgin-root", default=DEFAULT_SGIN_ROOT)
    model.add_argument("--ssl-backbone", default=DEFAULT_SSL_BACKBONE,
                       help="SketchSiam 100 epoch ResNet50 backbone（禁止 ImageNet）")
    model.add_argument("--lora-rank", type=int, default=64)
    model.add_argument("--lora-alpha", type=int, default=None,
                       help="默认 2 × lora_rank")
    model.add_argument("--lora-dropout", type=float, default=0.05)
    model.add_argument("--freeze-sgin", action="store_true",
                       help="冻结 SGIN 分支（默认全参数训练；消融用）")
    model.add_argument("--merge-size", type=int, default=2,
                       help="Qwen vision merger 下采样倍率，热图网格 = h/merge × w/merge")

    # ---- 优化 ----
    optim = parser.add_argument_group("优化")
    optim.add_argument("--batch-size", type=int, default=8)
    optim.add_argument("--grad-accum", type=int, default=1)
    optim.add_argument("--epochs", type=int, default=1)
    optim.add_argument("--lr", type=float, default=5e-5)
    optim.add_argument("--weight-decay", type=float, default=0.01)
    optim.add_argument("--scheduler-type", choices=("constant", "linear"), default="constant")
    optim.add_argument("--warmup-ratio", type=float, default=0.01)
    optim.add_argument("--max-grad-norm", type=float, default=1.0)
    optim.add_argument("--amp", dest="amp", action="store_true", default=True,
                       help="CUDA bf16 autocast（默认开）")
    optim.add_argument("--no-amp", dest="amp", action="store_false")
    optim.add_argument("--seed", type=int, default=42)

    # ---- 损失权重（skill 默认值 + 融合专属项）----
    loss = parser.add_argument_group("损失权重")
    loss.add_argument("--lambda-attr", type=float, default=1.5)
    loss.add_argument("--lambda-total", type=float, default=0.5)
    loss.add_argument("--lambda-mil", type=float, default=0.3)
    loss.add_argument("--kd-weight", type=float, default=0.3)
    loss.add_argument("--lambda-align", type=float, default=0.1)
    loss.add_argument("--lambda-router", type=float, default=0.2)
    loss.add_argument("--lambda-desc", type=float, default=0.5)
    loss.add_argument("--lambda-rreg", type=float, default=0.01)

    # ---- MIL pos_weight ----
    mil = parser.add_argument_group("MIL")
    mil.add_argument("--mil-pos-weight-smoothing", type=float, default=1.0)
    mil.add_argument("--mil-pos-weight-max", type=float, default=10.0)

    # ---- 评估 / 输出 ----
    out = parser.add_argument_group("评估与输出")
    out.add_argument("--output-dir", default=os.path.join(SCRIPT_DIR, "runs", "fusion"))
    out.add_argument("--best-score-metric", choices=("image_mean", "image_median", "row"),
                     default="image_mean")
    out.add_argument("--skip-train-eval", action="store_true",
                     help="兼容旧命令；本入口不做训练集评估，此参数不跳过验证")
    out.add_argument("--skip-validation", action="store_true", help="显式跳过验证（无法选择 best）")
    out.add_argument("--gen-eval-batches", type=int, default=10,
                     help="最后 epoch 生成描述评估的 batch 数；0 = 跳过")
    out.add_argument("--dump-gen-batches", type=int, default=20,
                     help="导出生成明细的 batch 数；0 = 不导出")
    out.add_argument("--max-new-tokens", type=int, default=128)
    out.add_argument("--no-save-optimizer", dest="save_optimizer",
                     action="store_false", default=True,
                     help="不保存 optimizer/scheduler 状态（省磁盘）")

    # ---- 冒烟 ----
    smoke = parser.add_argument_group("冒烟")
    smoke.add_argument("--smoke-steps", type=int, default=0,
                       help=">0 时只跑前 N 个训练 step（冒烟用）")
    smoke.add_argument("--smoke-eval-batches", type=int, default=0,
                       help=">0 时验证只跑前 N 个 batch")

    # ---- SwanLab ----
    swan = parser.add_argument_group("SwanLab")
    swan.add_argument("--no-swanlab", dest="swanlab", action="store_false", default=True)
    swan.add_argument("--swanlab-project", default="sketch-fusion")
    swan.add_argument("--swanlab-run-name", default=None)

    args = parser.parse_args(argv)

    if not args.img_dir:
        parser.error("必须提供 --img-dir（或设置环境变量 IMAGE_DIR）")
    if not args.model_dir:
        parser.error("必须提供 --model-dir（或设置环境变量 MODEL_DIR）")
    if args.folds < 2:
        parser.error("--folds 必须 >= 2")
    if not (0 <= args.fold < args.folds):
        parser.error(f"--fold 必须在 [0, {args.folds}) 内")
    if args.grad_accum < 1:
        parser.error("--grad-accum 必须 >= 1")
    if args.lora_alpha is None:
        args.lora_alpha = args.lora_rank * 2
    if args.vision_cache is not None and not str(args.vision_cache).strip():
        args.vision_cache = None
    if args.vision_cache and not os.path.exists(args.vision_cache):
        parser.error(f"vision cache 不存在: {args.vision_cache}")
    if not os.path.exists(args.model_dir):
        parser.error(f"Qwen 模型目录不存在: {args.model_dir}")
    if not os.path.exists(args.ssl_backbone):
        parser.error(f"SketchSiam backbone 不存在: {args.ssl_backbone}")
    return args


# ---------------------------------------------------------------------------
# 数据切分 / tag 词表 / pos_weight
# ---------------------------------------------------------------------------

def build_splits(
    csv_path: str,
    all_csv: Optional[str],
    fold: int,
    folds: int,
    seed: int,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """StratifiedKFold(按 total_score // 5)，同图严格隔离。"""
    from sklearn.model_selection import StratifiedKFold

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV 不存在: {csv_path}")
    df = pd.read_csv(csv_path)
    for col in ("图像名称", "tag", "dimension", "has_defect", "total_score"):
        if col not in df.columns:
            raise ValueError(f"{csv_path} 缺少列 {col}")

    if all_csv and os.path.exists(all_csv):
        df_split = pd.read_csv(all_csv)
        image_col = "image_name" if "image_name" in df_split.columns else "图像名称"
        score_col = "overall_score" if "overall_score" in df_split.columns else "total_score"
        if image_col not in df_split.columns or score_col not in df_split.columns:
            raise ValueError(f"{all_csv} 缺少 {image_col}/{score_col} 列")
        split_images = df_split[image_col].astype(str).tolist()
        split_labels = [int(float(v) // 5) for v in df_split[score_col].tolist()]
        print(f"[split] 使用 {all_csv} 分层: {len(split_images)} 张图")
    else:
        uniq = df.drop_duplicates(subset=["图像名称"], keep="first")
        split_images = uniq["图像名称"].astype(str).tolist()
        split_labels = [int(float(v) // 5) for v in uniq["total_score"].tolist()]
        print(f"[split] 未找到 all.csv，回退到 {csv_path} 去重图片: {len(split_images)} 张图")

    if len(set(split_images)) != len(split_images):
        raise ValueError("切分图片名存在重复，请检查 all.csv")

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    splits = list(skf.split(np.zeros(len(split_images)), split_labels))
    train_img_idx, val_img_idx = splits[fold]
    train_images = {split_images[i] for i in train_img_idx}
    val_images = {split_images[i] for i in val_img_idx}
    if train_images & val_images:
        raise RuntimeError(f"Fold {fold} 训练/验证图片重叠，切分泄露")

    names = df["图像名称"].astype(str)
    train_mask = names.isin(train_images).to_numpy()
    val_mask = names.isin(val_images).to_numpy()
    train_idx = np.flatnonzero(train_mask)
    val_idx = np.flatnonzero(val_mask)
    if len(train_idx) == 0 or len(val_idx) == 0:
        raise RuntimeError(
            f"Fold {fold} 切分后样本为空: train={len(train_idx)}, val={len(val_idx)}; "
            f"确认 CSV 中的图片名与 all.csv 一致"
        )
    print(
        f"[split] Fold {fold}/{folds}: train {len(train_images)} 图 / {len(train_idx)} 行, "
        f"val {len(val_images)} 图 / {len(val_idx)} 行"
    )
    return df, train_idx, val_idx


def build_tag_vocab(df: pd.DataFrame) -> Dict[str, int]:
    tags = sorted({str(t) for t in df["tag"].tolist()})
    if not tags:
        raise ValueError("CSV 中没有任何 tag")
    return {tag: i for i, tag in enumerate(tags)}


def calculate_tag_pos_weights(
    df: pd.DataFrame,
    train_indices: np.ndarray,
    tag_vocab: Dict[str, int],
    smoothing: float = 1.0,
    max_pos_weight: float = 10.0,
) -> List[float]:
    """当前 train fold 逐 tag 统计 (neg+s)/(pos+s)，截断到上限。"""
    subset = df.iloc[train_indices]
    tags = subset["tag"].astype(str).to_numpy()
    flags = subset["has_defect"].astype(float).to_numpy()
    weights: List[float] = []
    held_out: List[str] = []
    for tag in sorted(tag_vocab, key=tag_vocab.get):
        mask = tags == tag
        support = int(mask.sum())
        if support == 0:
            weights.append(1.0)
            held_out.append(tag)
            continue
        positives = int((flags[mask] > 0.5).sum())
        negatives = support - positives
        raw = (negatives + float(smoothing)) / (positives + float(smoothing))
        weights.append(float(min(raw, float(max_pos_weight))))
    if held_out:
        print(f"[MIL] train fold 缺失 tag（pos_weight=1.0）: {held_out}")
    return weights


# ---------------------------------------------------------------------------
# 序列占位符展开 / label 构造 / 语言 query
# ---------------------------------------------------------------------------

def _strip_padding(ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return ids[mask.to(torch.bool)]


def expand_image_placeholders(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    embeds_list: Sequence[torch.Tensor],
    pad_token_id: int,
    padding_side: str,
    image_pad_token_id: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    保证每条样本的 <|image_pad|> 数量 == 对应 vision embeds 的 patch 数。

    - 处理器已展开 → 直接保留
    - 处理器只留 1 个占位符 → 手动扩展到 patch 数
    - 其它数量 → 报错（cache 与占位符不匹配）
    """
    if len(embeds_list) != input_ids.size(0):
        raise ValueError(
            f"embeds 数量 {len(embeds_list)} 与 batch {input_ids.size(0)} 不一致"
        )
    padding_side = padding_side or "left"
    sequences: List[torch.Tensor] = []
    for i in range(input_ids.size(0)):
        ids = _strip_padding(input_ids[i], attention_mask[i])
        positions = (ids == int(image_pad_token_id)).nonzero(as_tuple=False).flatten()
        expected = int(embeds_list[i].size(0))
        if expected <= 0:
            raise ValueError(f"样本 {i} 的 vision embeds 为空")
        if positions.numel() == expected:
            sequences.append(ids)
        elif positions.numel() == 1:
            pos = int(positions.item())
            extra = ids.new_full((expected - 1,), int(image_pad_token_id))
            sequences.append(torch.cat([ids[:pos], ids[pos:pos + 1], extra, ids[pos + 1:]]))
        else:
            raise ValueError(
                f"样本 {i}: <|image_pad|> 数量 {positions.numel()} "
                f"!= vision patch 数 {expected}"
            )

    max_len = max(int(seq.numel()) for seq in sequences)
    out_ids = input_ids.new_full((input_ids.size(0), max_len), int(pad_token_id))
    out_mask = attention_mask.new_zeros((input_ids.size(0), max_len))
    for i, seq in enumerate(sequences):
        length = int(seq.numel())
        if padding_side == "right":
            out_ids[i, :length] = seq
            out_mask[i, :length] = 1
        else:
            out_ids[i, max_len - length:] = seq
            out_mask[i, max_len - length:] = 1
    return out_ids, out_mask


def build_answer_labels(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    pad_token_id: int,
    prompt_lengths: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """labels: pad → -100；assistant header 之前全部 -100。"""
    labels = input_ids.clone()
    labels[attention_mask == 0] = -100
    if prompt_lengths is not None:
        lengths = prompt_lengths.to(device=input_ids.device).reshape(-1)
        if lengths.numel() != input_ids.size(0):
            raise ValueError("prompt_lengths must contain one value per sample")
        active_positions = attention_mask.long().cumsum(dim=1)
        labels[active_positions <= lengths.unsqueeze(1)] = -100
        return labels
    for i in range(labels.size(0)):
        row = input_ids[i].tolist()
        starts = [j for j, token in enumerate(row) if token == DEFAULT_IM_START_TOKEN_ID]
        if starts:
            labels[i, : starts[-1] + 2] = -100
    return labels


def tokenize_language_strings(
    texts: Sequence[str],
    tokenizer,
    pad_token_id: int,
    max_length: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """MIL 语言 query：去重后统一 tokenize，再按原顺序取回。"""
    unique = list(dict.fromkeys(str(t) for t in texts))
    encoded = tokenizer(
        unique,
        add_special_tokens=False,
        truncation=True,
        max_length=int(max_length),
        padding=False,
        return_attention_mask=False,
    )["input_ids"]
    mapping = {text: ids for text, ids in zip(unique, encoded)}
    max_len = max(1, max(len(ids) for ids in encoded))
    out_ids = torch.full((len(texts), max_len), int(pad_token_id), dtype=torch.long)
    out_mask = torch.zeros((len(texts), max_len), dtype=torch.long)
    for i, text in enumerate(texts):
        ids = mapping.get(str(text)) or []
        if not ids:
            continue
        out_ids[i, : len(ids)] = torch.as_tensor(ids, dtype=torch.long)
        out_mask[i, : len(ids)] = 1
    return out_ids, out_mask


def build_language_strings(
    samples: Sequence[Dict[str, Any]], lang_source: str
) -> List[str]:
    strings: List[str] = []
    for sample in samples:
        tag = str(sample["tag"])
        if lang_source == "tag":
            strings.append(tag)
        elif lang_source == "tag_dim":
            strings.append(f"{sample['dimension']}：{tag}")
        elif lang_source == "prompt":
            strings.append(str(sample["prompt"]))
        else:
            raise ValueError(f"未知 lang_source: {lang_source}")
    return strings


# ---------------------------------------------------------------------------
# Collator
# ---------------------------------------------------------------------------

class FusionCollator:
    """
    - generation=False：user 问题 + assistant 答案（训练 / 验证）
    - generation=True ：user 问题 + assistant 起始符（生成评估，无答案泄露）

    vision cache 存在时在 collate 内展开 <|image_pad|>；在线视觉编码路径
    由于此时还没有 embeds，推迟到 `materialize_batch` 展开。
    """

    def __init__(self, processor, lang_source: str = "tag",
                 generation: bool = False, lang_max_length: int = 256):
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.lang_source = lang_source
        self.generation = bool(generation)
        self.lang_max_length = int(lang_max_length)

        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            pad_id = self.tokenizer.pad_token_id
        self.pad_token_id = int(pad_id)
        self.padding_side = self.tokenizer.padding_side or "left"

        image_pad_id = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        if image_pad_id is None or int(image_pad_id) < 0:
            image_pad_id = DEFAULT_IMAGE_PAD_TOKEN_ID
        self.image_pad_token_id = int(image_pad_id)

    def _chat_text(self, sample: Dict[str, Any], generation: Optional[bool] = None) -> str:
        generation = self.generation if generation is None else generation
        messages = [{
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": str(sample["prompt"])},
            ],
        }]
        if not generation:
            messages.append({
                "role": "assistant",
                "content": [{"type": "text", "text": str(sample["target_text"])}],
            })
        return self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=generation,
        )

    def __call__(self, samples: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        texts = [self._chat_text(sample) for sample in samples]

        has_raw_image = samples[0].get("image") is not None
        if has_raw_image:
            inputs = self.processor(
                text=texts,
                images=[sample["image"] for sample in samples],
                return_tensors="pt",
                padding=True,
            )
        else:
            inputs = self.processor(
                text=texts,
                return_tensors="pt",
                padding=True,
            )

        input_ids = inputs["input_ids"].long()
        attention_mask = inputs["attention_mask"].long()

        vision_embeds: Optional[List[torch.Tensor]] = None
        vision_grid_thw: Optional[torch.Tensor] = None
        if samples[0].get("vision_embeds") is not None:
            vision_embeds = [sample["vision_embeds"].clone() for sample in samples]
            vision_grid_thw = torch.stack(
                [sample["vision_grid_thw"] for sample in samples], dim=0
            )
            input_ids, attention_mask = expand_image_placeholders(
                input_ids, attention_mask, vision_embeds,
                self.pad_token_id, self.padding_side, self.image_pad_token_id,
            )

        lang_strings = build_language_strings(samples, self.lang_source)
        # Derive answer boundaries from the actual template, including the
        # assistant newline; fixed offsets can supervise part of the header.
        prefix_texts = [self._chat_text(sample, generation=True) for sample in samples]
        prefixes = self.tokenizer(prefix_texts, add_special_tokens=False,
                                  padding=True, return_tensors="pt")
        counts = (input_ids == self.image_pad_token_id).sum(dim=1).tolist()
        prefix_ids, prefix_mask = expand_image_placeholders(
            prefixes["input_ids"], prefixes["attention_mask"],
            [torch.empty(int(count), 0) for count in counts],
            self.pad_token_id, self.padding_side, self.image_pad_token_id,
        )
        for i in range(len(samples)):
            expected = prefix_ids[i][prefix_mask[i].bool()]
            actual = input_ids[i][attention_mask[i].bool()]
            if not torch.equal(expected, actual[:len(expected)]):
                raise ValueError("Generation prefix differs from the training chat template")
        lang_ids, lang_mask = tokenize_language_strings(
            lang_strings, self.tokenizer, self.pad_token_id, self.lang_max_length
        )

        group_index: Dict[str, int] = {}
        group_ids: List[int] = []
        for sample in samples:
            name = str(sample["image_name"])
            group_ids.append(group_index.setdefault(name, len(group_index)))

        batch: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "scores": torch.stack([sample["scores"] for sample in samples], dim=0),
            "has_defect": torch.stack([sample["has_defect"] for sample in samples], dim=0),
            "sgin_images": torch.stack([sample["sgin_image"] for sample in samples], dim=0),
            "vision_embeds": vision_embeds,
            "vision_grid_thw": vision_grid_thw,
            "pixel_values": inputs.get("pixel_values"),
            "image_grid_thw": inputs.get("image_grid_thw"),
            "lang_ids": lang_ids,
            "lang_mask": lang_mask,
            "tag_names": [str(sample["tag"]) for sample in samples],
            "image_names": [str(sample["image_name"]) for sample in samples],
            "dim_names": [str(sample["dimension"]) for sample in samples],
            "prompts": [str(sample["prompt"]) for sample in samples],
            "target_texts": [str(sample["target_text"]) for sample in samples],
            "group_ids": torch.as_tensor(group_ids, dtype=torch.long),
            "prompt_lengths": prefix_mask.sum(dim=1),
        }
        return batch


# ---------------------------------------------------------------------------
# SGIN：SketchSiam backbone 加载
# ---------------------------------------------------------------------------

_RESNET_PREFIXES = (
    "module.", "model.", "backbone.", "encoder.", "resnet50.", "visual.",
)


def _unwrap_state_dict(state: Any) -> Any:
    if isinstance(state, dict):
        for key in ("state_dict", "model", "backbone", "teacher"):
            value = state.get(key)
            if isinstance(value, dict):
                return value
    return state


def _strip_resnet_prefixes(key: str) -> str:
    changed = True
    while changed:
        changed = False
        for prefix in _RESNET_PREFIXES:
            if key.startswith(prefix):
                key = key[len(prefix):]
                changed = True
    return key


def load_sketchsiam_backbone(model, ssl_path: str, log=print) -> Tuple[int, int]:
    """
    SketchSiam 100 epoch SSL backbone → SGINet.backbone。

    checkpoint 可能来自不同训练脚本，key 前缀不统一（module./model./backbone.），
    这里做前缀剥离 + conv1 3→1 通道均值映射，其余按 shape 严格对齐。
    """
    state = torch.load(ssl_path, map_location="cpu", weights_only=False)
    state = _unwrap_state_dict(state)
    target = model.backbone.state_dict()

    mapped: Dict[str, torch.Tensor] = {}
    skipped: List[str] = []
    for key, value in state.items():
        if not torch.is_tensor(value):
            continue
        clean = _strip_resnet_prefixes(str(key))
        if clean not in target:
            skipped.append(str(key))
            continue
        if target[clean].shape == value.shape:
            mapped[clean] = value
        elif (
            clean == "conv1.weight"
            and value.dim() == 4
            and value.size(1) == 3
            and target[clean].size(1) == 1
        ):
            mapped[clean] = value.mean(dim=1, keepdim=True)
        else:
            skipped.append(str(key))

    model.backbone.load_state_dict(mapped, strict=False)
    total = len(target)
    matched = len(mapped)
    log(
        f"[SGIN] SketchSiam backbone: 匹配 {matched}/{total} 个参数张量 "
        f"(ssl={ssl_path})"
    )
    if matched < int(0.8 * total):
        raise RuntimeError(
            f"SketchSiam backbone 仅匹配 {matched}/{total}，"
            f"疑似 checkpoint 结构不符: {ssl_path}; 未匹配示例 {skipped[:8]}"
        )
    if skipped:
        log(f"[SGIN] 忽略 key 示例: {skipped[:5]}")
    return matched, total


def build_sgin(args: argparse.Namespace, device: torch.device):
    sgin_root = os.path.abspath(args.sgin_root)
    if not os.path.isdir(sgin_root):
        raise FileNotFoundError(f"SGIN 目录不存在: {sgin_root}")
    if sgin_root not in sys.path:
        sys.path.insert(0, sgin_root)
    from models.sgin_network import SGINet  # noqa: E402

    model = SGINet(pretrained=False)
    load_sketchsiam_backbone(model, args.ssl_backbone)
    if args.freeze_sgin:
        for param in model.parameters():
            param.requires_grad_(False)
        model.eval()
    model.to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"[SGIN] 参数量 {num_params / 1e6:.2f}M, freeze={args.freeze_sgin}")
    return model


# ---------------------------------------------------------------------------
# Qwen：LoRA 构建 / 在线视觉编码
# ---------------------------------------------------------------------------

def _resolve_vlm_inner(model):
    """PeftModel -> 原始 Qwen 模型（带 get_image_features / visual）。"""
    current = model
    for _ in range(8):
        if hasattr(current, "get_image_features") and hasattr(current, "visual"):
            return current
        if hasattr(current, "base_model"):
            current = current.base_model
        elif hasattr(current, "model"):
            current = current.model
        else:
            return None
    return None


@torch.no_grad()
def encode_vision_embeds(vlm_model, pixel_values, image_grid_thw,
                         merge_size: int = 2) -> List[torch.Tensor]:
    """调用冻结 vision encoder 得到 merger patch embeddings（list，逐图）。"""
    inner = _resolve_vlm_inner(vlm_model)
    if inner is None:
        raise AttributeError("找不到带 get_image_features/visual 的 Qwen 视觉模块")

    visual = getattr(inner, "visual", None)
    if visual is not None:
        for param in visual.parameters():
            pixel_values = pixel_values.to(dtype=param.dtype)
            break

    output = inner.get_image_features(pixel_values, image_grid_thw)
    if hasattr(output, "vision_embeds"):
        embeds = output.vision_embeds
    elif hasattr(output, "pooler_output"):
        embeds = output.pooler_output
    elif isinstance(output, (list, tuple)) and not torch.is_tensor(output):
        embeds = output
    else:
        embeds = output

    grid_list = image_grid_thw.detach().cpu().tolist()
    counts = [
        (int(h) // int(merge_size)) * (int(w) // int(merge_size))
        for _, h, w in grid_list
    ]

    if isinstance(embeds, torch.Tensor):
        embeds = embeds.reshape(-1, embeds.size(-1))
        if embeds.size(0) != sum(counts):
            raise ValueError(
                f"vision embeds {embeds.size(0)} != 期望 patch 数 {sum(counts)}"
            )
        return list(torch.split(embeds, counts, dim=0))

    per_image: List[torch.Tensor] = []
    for i, item in enumerate(embeds):
        if not torch.is_tensor(item):
            raise TypeError(f"vision embeds[{i}] 不是 Tensor: {type(item)}")
        item = item.reshape(-1, item.size(-1))
        if item.size(0) != counts[i]:
            raise ValueError(
                f"图 {i} vision embeds {item.size(0)} != 期望 patch 数 {counts[i]}"
            )
        per_image.append(item)
    return per_image


def build_vlm(args: argparse.Namespace, device: torch.device):
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from peft import LoraConfig, get_peft_model

    processor = AutoProcessor.from_pretrained(args.model_dir, trust_remote_code=True)
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_dir,
        torch_dtype=torch.bfloat16,
    )
    model.to(device)

    lora_config = LoraConfig(
        r=int(args.lora_rank),
        lora_alpha=int(args.lora_alpha),
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=float(args.lora_dropout),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.to(device)

    inner = _resolve_vlm_inner(model)
    visual = getattr(inner, "visual", None) if inner is not None else None
    if visual is not None:
        for param in visual.parameters():
            param.requires_grad_(False)
        print("[Qwen] vision encoder 已冻结（LoRA 仅作用于 LLM 注意力投影）")

    try:
        model.base_model.model.config.use_cache = False
    except AttributeError:
        model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    return processor, model


# ---------------------------------------------------------------------------
# batch 落地：device / placeholder 展开 / labels
# ---------------------------------------------------------------------------

def materialize_batch(
    batch: Dict[str, Any],
    model: SketchFusionFramework,
    device: torch.device,
    pad_token_id: int,
    padding_side: str,
    image_pad_token_id: int,
) -> Dict[str, Any]:
    out = dict(batch)
    embeds = batch.get("vision_embeds")
    grid = batch.get("vision_grid_thw")

    if embeds is None and batch.get("pixel_values") is not None:
        grid = batch["image_grid_thw"].to(device)
        embeds = encode_vision_embeds(
            model.vlm_model,
            batch["pixel_values"].to(device),
            grid,
            merge_size=model.merge_size,
        )

    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    if embeds is not None:
        embeds = [embed.to(device) for embed in embeds]
        input_ids, attention_mask = expand_image_placeholders(
            input_ids, attention_mask, embeds,
            pad_token_id, padding_side, image_pad_token_id,
        )
        if torch.is_tensor(grid):
            grid = grid.to(device)

    labels = build_answer_labels(input_ids, attention_mask, pad_token_id,
                                 batch.get("prompt_lengths"))
    out.update({
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "sgin_images": batch["sgin_images"].to(device, non_blocking=True),
        "scores": batch["scores"].to(device, non_blocking=True),
        "has_defect": batch["has_defect"].to(device, non_blocking=True),
        "vision_embeds": embeds,
        "vision_grid_thw": grid,
        "pixel_values": None,
        "image_grid_thw": None,
    })
    if batch.get("lang_ids") is not None:
        out["lang_ids"] = batch["lang_ids"].to(device)
        out["lang_mask"] = batch["lang_mask"].to(device)
    if batch.get("group_ids") is not None:
        out["group_ids"] = batch["group_ids"].to(device)
    return out


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------

def _safe_corr(fn, y: np.ndarray, p: np.ndarray) -> float:
    if y.size < 3 or float(np.std(y)) < 1e-8 or float(np.std(p)) < 1e-8:
        return float("nan")
    try:
        return float(fn(y, p)[0])
    except Exception:
        return float("nan")


def regression_metrics(targets, preds) -> Dict[str, float]:
    y = np.asarray(targets, dtype=float).reshape(-1)
    p = np.asarray(preds, dtype=float).reshape(-1)
    if y.size == 0:
        return {"rmse": float("nan"), "mae": float("nan"), "bias": float("nan"),
                "srocc": float("nan"), "plcc": float("nan"), "n": 0}
    err = p - y
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
        "srocc": _safe_corr(spearmanr, y, p),
        "plcc": _safe_corr(pearsonr, y, p),
        "n": int(y.size),
    }


def image_level_metrics(df: pd.DataFrame, pred_col: str, how: str) -> Dict[str, float]:
    grouped = df.groupby("image_name", sort=False).agg(
        {"total_gt": how, pred_col: how}
    )
    return regression_metrics(grouped["total_gt"].values, grouped[pred_col].values)


def binary_metrics(labels, probs, threshold: float = 0.5) -> Dict[str, float]:
    y = np.asarray(labels, dtype=float).reshape(-1)
    p = np.asarray(probs, dtype=float).reshape(-1)
    if y.size == 0:
        return {"ap": float("nan"), "auroc": float("nan"), "f1": float("nan"), "n": 0}
    y_int = (y > 0.5).astype(int)
    pred = (p >= threshold).astype(int)
    result = {
        "f1": float(f1_score(y_int, pred, zero_division=0)),
        "ap": float("nan"),
        "auroc": float("nan"),
        "n": int(y.size),
    }
    if 0 < int(y_int.sum()) < y_int.size:
        result["ap"] = float(average_precision_score(y_int, p))
        result["auroc"] = float(roc_auc_score(y_int, p))
    return result


class PredictionStore:
    """收集逐行预测，同时给出 row 与 image 聚合指标。"""

    def __init__(self):
        self.records: List[Dict[str, Any]] = []

    def add_batch(self, out: Dict[str, Any], batch: Dict[str, Any]) -> None:
        targets = out["targets"]
        total_gt = targets["total"].float().cpu().numpy()
        attr_gt = targets["attr"].float().cpu().numpy()
        has_defect = targets["has_defect"].float().cpu().numpy()
        fused_total = out["pred_total"].float().cpu().numpy()
        sgin_total = out["sgin_total"].float().cpu().numpy()
        qwen_total = out["qwen_total"].float().cpu().numpy()
        fused_attr = out["pred_attr"].float().cpu().numpy()
        sgin_attr = out["sgin_attr"].float().cpu().numpy()
        qwen_attr = out["qwen_attr"].float().cpu().numpy()
        mil_prob = None
        if out.get("mil_logits") is not None:
            mil_prob = torch.sigmoid(out["mil_logits"].float()).cpu().numpy()

        image_names = batch.get("image_names") or [str(i) for i in range(len(total_gt))]
        tag_names = batch.get("tag_names") or [""] * len(total_gt)
        for i in range(len(total_gt)):
            self.records.append({
                "image_name": str(image_names[i]),
                "tag": str(tag_names[i]),
                "total_gt": float(total_gt[i]),
                "has_defect": float(has_defect[i]),
                "fused_total": float(fused_total[i]),
                "sgin_total": float(sgin_total[i]),
                "qwen_total": float(qwen_total[i]),
                "mil_prob": None if mil_prob is None else float(mil_prob[i]),
                "attr_gt": [float(x) for x in attr_gt[i]],
                "fused_attr": [float(x) for x in fused_attr[i]],
                "sgin_attr": [float(x) for x in sgin_attr[i]],
                "qwen_attr": [float(x) for x in qwen_attr[i]],
            })

    def compute(self) -> Dict[str, Any]:
        if not self.records:
            return {}
        df = pd.DataFrame(self.records)
        result: Dict[str, Any] = {
            "num_rows": int(len(df)),
            "num_images": int(df["image_name"].nunique()),
        }
        attr_gt = np.asarray([rec["attr_gt"] for rec in self.records], dtype=float)
        for source in ("fused", "sgin", "qwen"):
            attr_pred = np.asarray(
                [rec[f"{source}_attr"] for rec in self.records], dtype=float
            )
            result[source] = {
                "total_row": regression_metrics(df["total_gt"], df[f"{source}_total"]),
                "total_image_mean": image_level_metrics(
                    df, f"{source}_total", "mean"
                ),
                "total_image_median": image_level_metrics(
                    df, f"{source}_total", "median"
                ),
                "attr_row": {
                    name: regression_metrics(attr_gt[:, j], attr_pred[:, j])
                    for j, name in enumerate(DATASET_ATTR_ORDER)
                },
            }
        if df["mil_prob"].notna().any():
            valid = df.dropna(subset=["mil_prob"])
            result["mil"] = binary_metrics(
                valid["has_defect"].values, valid["mil_prob"].values
            )
        return result


def best_metric_value(metrics: Dict[str, Any], mode: str) -> float:
    fused = metrics.get("fused", {}) if metrics else {}
    if mode == "row":
        return float(fused.get("total_row", {}).get("rmse", float("inf")))
    key = "total_image_median" if mode == "image_median" else "total_image_mean"
    return float(fused.get(key, {}).get("rmse", float("inf")))


def format_metrics(metrics: Dict[str, Any]) -> str:
    if not metrics:
        return "(no metrics)"
    fused = metrics.get("fused", {})
    row = fused.get("total_row", {})
    img = fused.get("total_image_mean", {})
    sgin = metrics.get("sgin", {}).get("total_row", {})
    qwen = metrics.get("qwen", {}).get("total_row", {})
    parts = [
        f"loss={metrics.get('loss', float('nan')):.4f}",
        f"fused RMSE row={row.get('rmse', float('nan')):.3f} "
        f"img={img.get('rmse', float('nan')):.3f}",
        f"SROCC img={img.get('srocc', float('nan')):.4f}",
        f"SGIN RMSE={sgin.get('rmse', float('nan')):.3f}",
        f"Qwen RMSE={qwen.get('rmse', float('nan')):.3f}",
    ]
    mil = metrics.get("mil") or {}
    if mil:
        parts.append(f"MIL AP={mil.get('ap', float('nan')):.4f}")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# SwanLab（可选）
# ---------------------------------------------------------------------------

class SwanLogger:
    def __init__(self, enabled: bool, project: str, run_name: Optional[str],
                 config: Dict[str, Any]):
        self.backend = None
        if not enabled:
            return
        try:
            import swanlab
        except Exception as exc:
            print(f"[swanlab] 未安装，关闭日志: {exc}")
            return
        try:
            swanlab.init(project=project, experiment_name=run_name, config=config)
            self.backend = swanlab
            print(f"[swanlab] 已连接: project={project}, run={run_name}")
        except Exception as exc:
            print(f"[swanlab] 初始化失败，关闭日志: {exc}")
            self.backend = None

    def log(self, payload: Dict[str, Any], step: Optional[int] = None) -> None:
        if self.backend is None:
            return
        try:
            if step is None:
                self.backend.log(payload)
            else:
                self.backend.log(payload, step=int(step))
        except Exception:
            pass

    def finish(self) -> None:
        if self.backend is None:
            return
        try:
            self.backend.finish()
        except Exception:
            pass


def autocast_context(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


# ---------------------------------------------------------------------------
# 学习率调度
# ---------------------------------------------------------------------------

def build_scheduler(optimizer, total_steps: int, warmup_ratio: float,
                    scheduler_type: str):
    """1% warmup 后 constant（默认）或 linear decay。"""
    total_steps = max(1, int(total_steps))
    warmup_steps = int(round(total_steps * max(0.0, min(1.0, float(warmup_ratio)))))
    warmup_steps = min(warmup_steps, total_steps)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if scheduler_type == "linear":
            remain = total_steps - warmup_steps
            if remain <= 0:
                return 1.0
            return max(0.0, float(total_steps - step) / float(remain))
        return 1.0

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# 训练一个 epoch
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: SketchFusionFramework,
    loader: DataLoader,
    optimizer,
    scheduler,
    device: torch.device,
    args: argparse.Namespace,
    pad_token_id: int,
    padding_side: str,
    image_pad_token_id: int,
    epoch: int,
    logger: SwanLogger,
    global_step: int,
    log_every: int = 20,
):
    model.train()
    limit = len(loader)
    if args.smoke_steps > 0:
        limit = min(limit, int(args.smoke_steps))
    if limit <= 0:
        raise RuntimeError("train loader 为空，无法训练")

    accum = max(1, int(args.grad_accum))
    trainable = [p for p in model.parameters() if p.requires_grad]
    running: Dict[str, float] = defaultdict(float)

    progress = tqdm(total=limit, desc=f"train fold{args.fold} ep{epoch}",
                    dynamic_ncols=True)
    try:
        for step, batch in enumerate(loader):
            if step >= limit:
                break
            batch_m = materialize_batch(
                batch, model, device, pad_token_id, padding_side,
                image_pad_token_id,
            )

            with autocast_context(device, args.amp):
                out = model(batch_m, compute_generation=True)
                loss = out["loss"]

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"训练 step {step} loss 非有限值: {out['loss_terms']}"
                )

            # The final partial accumulation window must have the same mean
            # gradient scale as a complete window.
            window_size = min(accum, limit - (step // accum) * accum)
            (loss / window_size).backward()

            for key, value in out["loss_terms"].items():
                running[key] += float(value)

            should_step = ((step + 1) % accum == 0) or (step + 1 == limit)
            if should_step:
                if args.max_grad_norm and args.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        trainable, float(args.max_grad_norm), error_if_nonfinite=True,
                    )
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

            done = step + 1
            if done % log_every == 0 or done == limit:
                avg = {key: value / done for key, value in running.items()}
                lr = (scheduler.get_last_lr()[0]
                      if scheduler is not None else float(args.lr))
                logger.log({f"train/{key}": value for key, value in avg.items()},
                           step=global_step)
                logger.log({"train/lr": float(lr), "train/epoch": float(epoch)},
                           step=global_step)
                progress.set_postfix({
                    "loss": f"{avg.get('loss_total_all', float('nan')):.3f}",
                    "gen": f"{avg.get('loss_gen', float('nan')):.3f}",
                    "mil": f"{avg.get('loss_mil', float('nan')):.3f}",
                })
            progress.update(1)
    finally:
        progress.close()

    stats = {key: value / max(1, limit) for key, value in running.items()}
    stats["lr"] = (float(scheduler.get_last_lr()[0])
                   if scheduler is not None else float(args.lr))
    return stats, global_step


# ---------------------------------------------------------------------------
# 验证（无生成，走 prompt 位置，无答案泄露）
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(
    model: SketchFusionFramework,
    loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
    pad_token_id: int,
    padding_side: str,
    image_pad_token_id: int,
) -> Dict[str, Any]:
    model.eval()
    store = PredictionStore()

    limit = len(loader)
    if args.smoke_eval_batches > 0:
        limit = min(limit, int(args.smoke_eval_batches))
    if limit <= 0:
        return {}

    loss_sum, count = 0.0, 0
    for step, batch in enumerate(loader):
        if step >= limit:
            break
        batch_m = materialize_batch(
            batch, model, device, pad_token_id, padding_side, image_pad_token_id
        )
        with autocast_context(device, args.amp):
            out = model(batch_m, compute_generation=False)
        store.add_batch(out, batch_m)
        loss_sum += float(out["loss"].detach().float().item())
        count += 1

    metrics = store.compute()
    if metrics:
        metrics["loss"] = loss_sum / max(1, count)
    return metrics


# ---------------------------------------------------------------------------
# 生成评估：Qwen 生成描述，评分沿用训练时的无答案上下文条件
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_generation(
    model: SketchFusionFramework,
    loader: DataLoader,
    tokenizer,
    device: torch.device,
    args: argparse.Namespace,
    max_batches: Optional[int] = None,
) -> Dict[str, Any]:
    model.eval()
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
    pad_token_id = int(pad_token_id)
    padding_side = tokenizer.padding_side or "left"
    image_pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    if image_pad_id is None or int(image_pad_id) < 0:
        image_pad_id = DEFAULT_IMAGE_PAD_TOKEN_ID
    image_pad_id = int(image_pad_id)

    limit = len(loader)
    if max_batches is None:
        max_batches = int(args.gen_eval_batches)
    if max_batches and int(max_batches) > 0:
        limit = min(limit, int(max_batches))
    if limit <= 0:
        return {"records": [], "metrics": {}}

    records: List[Dict[str, Any]] = []
    total_gt: List[float] = []
    total_pred: List[float] = []
    attr_gt: List[List[float]] = []
    attr_pred: List[List[float]] = []

    for step, batch in enumerate(loader):
        if step >= limit:
            break
        batch_m = materialize_batch(
            batch, model, device, pad_token_id, padding_side, image_pad_id
        )

        # 生成前先拿到完整 ids，用于剥离 prompt（不同 transformers 版本的
        # generate(inputs_embeds=...) 返回是否含 prompt 不一致，这里两种都兼容）
        built = model.build_multimodal_inputs(batch_m)
        prompt_len = int(built["full_ids"].size(1))
        generated = model.generate(
            batch_m, max_new_tokens=int(args.max_new_tokens), use_cache=True
        )
        if generated.size(1) >= prompt_len and torch.equal(
            generated[:, :prompt_len].detach().cpu(),
            built["full_ids"].detach().cpu(),
        ):
            new_ids = generated[:, prompt_len:]
        else:
            new_ids = generated

        texts = [
            text.strip()
            for text in tokenizer.batch_decode(
                new_ids.detach().cpu().tolist(), skip_special_tokens=True
            )
        ]

        # Scoring uses the same contextual prompt evidence as training.
        out = model(batch_m, compute_generation=False)

        batch_total_pred = out["pred_total"].float().cpu().tolist()
        batch_attr_pred = out["pred_attr"].float().cpu().tolist()
        batch_total_gt = out["targets"]["total"].float().cpu().tolist()
        batch_attr_gt = out["targets"]["attr"].float().cpu().tolist()

        image_names = batch_m.get("image_names") or [""] * len(texts)
        tag_names = batch_m.get("tag_names") or [""] * len(texts)
        dim_names = batch_m.get("dim_names") or [""] * len(texts)
        prompts = batch_m.get("prompts") or [""] * len(texts)
        references = batch_m.get("target_texts") or [""] * len(texts)

        for i, text in enumerate(texts):
            records.append({
                "image_name": str(image_names[i]),
                "dimension": str(dim_names[i]),
                "tag": str(tag_names[i]),
                "prompt": str(prompts[i]),
                "generated": text,
                "reference": str(references[i]),
                "total_gt": float(batch_total_gt[i]),
                "total_pred": float(batch_total_pred[i]),
            })
            total_gt.append(float(batch_total_gt[i]))
            total_pred.append(float(batch_total_pred[i]))
            attr_gt.append([float(v) for v in batch_attr_gt[i]])
            attr_pred.append([float(v) for v in batch_attr_pred[i]])

    metrics: Dict[str, Any] = {"total": regression_metrics(total_gt, total_pred)}
    attr_gt_arr = np.asarray(attr_gt, dtype=float)
    attr_pred_arr = np.asarray(attr_pred, dtype=float)
    if (attr_gt_arr.ndim == 2
            and attr_gt_arr.shape[1] == len(DATASET_ATTR_ORDER)):
        metrics["attr"] = {
            name: regression_metrics(attr_gt_arr[:, j], attr_pred_arr[:, j])
            for j, name in enumerate(DATASET_ATTR_ORDER)
        }
    return {"records": records, "metrics": metrics}


def dump_generation_records(records: Sequence[Dict[str, Any]], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# checkpoint
# ---------------------------------------------------------------------------

FUSION_STATE_PREFIXES = ("soft_prompt", "score_router", "aligner",
                         "qwen_heads", "mil")


def save_checkpoint(
    model: SketchFusionFramework,
    optimizer,
    scheduler,
    epoch: int,
    metrics: Dict[str, Any],
    args: argparse.Namespace,
    run_dir: str,
    name: str,
) -> str:
    ckpt_dir = os.path.join(run_dir, name)
    os.makedirs(ckpt_dir, exist_ok=True)

    model.vlm_model.save_pretrained(os.path.join(ckpt_dir, "lora_adapter"))

    heads: Dict[str, torch.Tensor] = {}
    for prefix in FUSION_STATE_PREFIXES:
        module = getattr(model, prefix, None)
        if module is None:
            continue
        for key, value in module.state_dict().items():
            heads[f"{prefix}.{key}"] = value.detach().cpu()
    heads["mil_pos_weight"] = model.mil_pos_weight.detach().cpu()
    torch.save(heads, os.path.join(ckpt_dir, "custom_heads.pt"))

    sgin_state = {
        key: value.detach().cpu()
        for key, value in model.sgin_branch.sgin.state_dict().items()
    }
    torch.save(sgin_state, os.path.join(ckpt_dir, "sgin.pt"))

    if args.save_optimizer:
        torch.save({
            "optimizer": optimizer.state_dict(),
            "scheduler": None if scheduler is None else scheduler.state_dict(),
            "epoch": int(epoch),
        }, os.path.join(ckpt_dir, "trainer_state.pt"))

    meta = {
        "architecture": "sketch_fusion_prompt_v2",
        "fold": int(args.fold),
        "epoch": int(epoch),
        "metrics": metrics,
        "args": vars(args),
    }
    with open(os.path.join(ckpt_dir, "meta.json"), "w", encoding="utf-8") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2)
    return ckpt_dir


# ---------------------------------------------------------------------------
# 指标展平（SwanLab）
# ---------------------------------------------------------------------------

def flatten_metrics(metrics: Dict[str, Any],
                    prefix: str = "") -> Dict[str, float]:
    flat: Dict[str, float] = {}
    for key, value in metrics.items():
        name = f"{prefix}/{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(flatten_metrics(value, name))
            continue
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            number = float(value)
            if math.isfinite(number):
                flat[name] = number
    return flat


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)
    if args.epochs < 1:
        raise ValueError("--epochs 必须 >= 1")
    if not torch.cuda.is_available():
        raise RuntimeError("融合训练需要 CUDA GPU（SGIN + Qwen2.5-VL）")
    device = torch.device("cuda")

    sgin_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    print(f"[data] CSV: {args.csv}")
    dataset = SketchFusionDataset(
        img_dir=args.img_dir,
        csv_file=args.csv,
        vision_cache_path=args.vision_cache,
        transform=None,
        sgin_transform=sgin_transform,
    )
    df, train_idx, val_idx = build_splits(
        args.csv, args.all_csv, args.fold, args.folds, args.seed
    )
    if len(df) != len(dataset):
        raise RuntimeError(
            f"CSV 行数 {len(df)} 与 dataset 长度 {len(dataset)} 不一致，"
            f"请检查读取逻辑与切分索引"
        )

    tag_vocab = build_tag_vocab(df)
    pos_weights = calculate_tag_pos_weights(
        df, train_idx, tag_vocab,
        smoothing=args.mil_pos_weight_smoothing,
        max_pos_weight=args.mil_pos_weight_max,
    )
    print(f"[MIL] tag 数 {len(tag_vocab)}, pos_weight 上限 {args.mil_pos_weight_max}")

    processor, vlm_model = build_vlm(args, device)
    sgin_model = build_sgin(args, device)

    text_config = getattr(vlm_model.config, "text_config", None)
    d_vl = int(getattr(text_config, "hidden_size", 0)
               or getattr(vlm_model.config, "hidden_size", 0) or 0)
    if d_vl <= 0:
        raise AttributeError("无法从 Qwen config 读取 text hidden_size")
    d_sgin = int(getattr(sgin_model, "reasoning_dim", 512))
    print(f"[model] d_sgin={d_sgin}, d_vl={d_vl}")

    loss_cfg = {
        "lambda_attr": args.lambda_attr,
        "lambda_total": args.lambda_total,
        "lambda_mil": args.lambda_mil,
        "kd_weight": args.kd_weight,
        "lambda_align": args.lambda_align,
        "lambda_router": args.lambda_router,
        "lambda_desc": args.lambda_desc,
        "lambda_rreg": args.lambda_rreg,
    }
    model = SketchFusionFramework(
        sgin_model,
        vlm_model,
        d_sgin=d_sgin,
        d_vl=d_vl,
        num_attrs=len(DATASET_ATTR_ORDER),
        num_tags=len(tag_vocab),
        merge_size=args.merge_size,
        freeze_sgin=args.freeze_sgin,
        freeze_vision_encoder=True,
        loss_cfg=loss_cfg,
    )
    model.set_tag_vocab(list(tag_vocab.keys()), pos_weights)
    model.to(device)

    train_collator = FusionCollator(
        processor, lang_source=args.lang_source, generation=False,
        lang_max_length=args.lang_max_length,
    )
    gen_collator = FusionCollator(
        processor, lang_source=args.lang_source, generation=True,
        lang_max_length=args.lang_max_length,
    )

    loader_generator = torch.Generator()
    loader_generator.manual_seed(args.seed)
    train_loader = DataLoader(
        Subset(dataset, train_idx.tolist()),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=train_collator,
        pin_memory=True,
        drop_last=False,
        worker_init_fn=seed_worker,
        generator=loader_generator,
    )
    val_loader = DataLoader(
        Subset(dataset, val_idx.tolist()),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=train_collator,
        pin_memory=True,
        drop_last=False,
        worker_init_fn=seed_worker,
    )
    print(
        f"[data] train {len(train_idx)} 行 / {len(train_loader)} batch, "
        f"val {len(val_idx)} 行 / {len(val_loader)} batch"
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    steps_per_epoch = math.ceil(len(train_loader) / max(1, args.grad_accum))
    if args.smoke_steps > 0:
        steps_per_epoch = math.ceil(
            min(len(train_loader), int(args.smoke_steps))
            / max(1, args.grad_accum)
        )
    total_steps = max(1, int(steps_per_epoch) * int(args.epochs))
    scheduler = build_scheduler(
        optimizer, total_steps, args.warmup_ratio, args.scheduler_type
    )
    print(
        f"[optim] steps/epoch={steps_per_epoch}, total_steps={total_steps}, "
        f"batch={args.batch_size}, accum={args.grad_accum}, lr={args.lr}"
    )

    run_name = args.swanlab_run_name or time.strftime(
        f"fold{args.fold}-%Y%m%d-%H%M%S"
    )
    run_dir = os.path.join(args.output_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, ensure_ascii=False, indent=2)
    print(f"[out] run dir: {run_dir}")

    logger = SwanLogger(args.swanlab, args.swanlab_project, run_name, vars(args))

    best_value = float("inf")
    global_step = 0
    metrics: Dict[str, Any] = {}

    for epoch in range(1, int(args.epochs) + 1):
        epoch_start = time.time()
        train_stats, global_step = train_one_epoch(
            model, train_loader, optimizer, scheduler, device, args,
            train_collator.pad_token_id, train_collator.padding_side,
            train_collator.image_pad_token_id,
            epoch, logger, global_step,
        )
        print("[train] epoch %d: %s" % (
            epoch,
            " ".join(f"{key}={value:.4f}" for key, value in train_stats.items()),
        ))
        logger.log({f"train_epoch/{key}": value
                    for key, value in train_stats.items()}, step=global_step)

        if not args.skip_validation:
            metrics = evaluate(
                model, val_loader, device, args,
                train_collator.pad_token_id, train_collator.padding_side,
                train_collator.image_pad_token_id,
            )
            if metrics:
                print(f"[eval] epoch {epoch}: {format_metrics(metrics)}")
                logger.log(flatten_metrics(metrics, "val"), step=global_step)
                value = best_metric_value(metrics, args.best_score_metric)
                if args.smoke_steps <= 0 and value < best_value:
                    best_value = value
                    ckpt = save_checkpoint(
                        model, optimizer, scheduler, epoch, metrics, args,
                        run_dir, "best",
                    )
                    print(
                        f"[ckpt] best ({args.best_score_metric} "
                        f"RMSE={value:.4f}) -> {ckpt}"
                    )
            else:
                print("[eval] 验证集为空，跳过本轮验证")

        if args.smoke_steps <= 0:
            ckpt = save_checkpoint(
                model, optimizer, scheduler, epoch, metrics, args, run_dir, "last"
            )
            print(f"[ckpt] last -> {ckpt}")
        print(f"[epoch {epoch}] 用时 {time.time() - epoch_start:.1f}s")

    if args.gen_eval_batches > 0:
        gen_loader = DataLoader(
            Subset(dataset, val_idx.tolist()),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=gen_collator,
            pin_memory=True,
            drop_last=False,
            worker_init_fn=seed_worker,
        )
        gen_result = evaluate_generation(
            model, gen_loader, processor.tokenizer, device, args
        )
        gen_metrics = gen_result.get("metrics") or {}
        if gen_metrics:
            total_metrics = gen_metrics.get("total", {})
            print(
                f"[gen-eval] {len(gen_result['records'])} 条 | "
                f"total RMSE={total_metrics.get('rmse', float('nan')):.3f} "
                f"SROCC={total_metrics.get('srocc', float('nan')):.4f}"
            )
            logger.log(flatten_metrics(gen_metrics, "gen_eval"), step=global_step)

        if args.dump_gen_batches > 0 and gen_result["records"]:
            dump_count = int(args.dump_gen_batches) * int(args.batch_size)
            dump_path = os.path.join(run_dir, f"gen_eval_fold{args.fold}.jsonl")
            dump_generation_records(gen_result["records"][:dump_count], dump_path)
            print(f"[gen-eval] 明细已导出: {dump_path}")

    logger.finish()

    if args.smoke_steps > 0:
        print("=" * 72)
        print("[SMOKE] train_fusion.py 冒烟路径完成（未保存正式 checkpoint）")
        print("[SMOKE] 正式训练前仍需在远程执行官方冒烟:")
        print('  python smoke_test.py --vision-cache "$CACHE_PATH" '
              '--steps 3 --eval-batches 4 --gen-batches 1')
        print("=" * 72)


if __name__ == "__main__":
    main()
