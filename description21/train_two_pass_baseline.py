"""
Legacy baseline：原始 Two-Pass Collaborative Framework 训练入口（单缺陷 Tag 行级）。

训练样本仍使用 005sketch_stage1_per_defect_train_002.csv 的一行一个 Tag 格式：
  - 当前 Tag 的 prompt_text / target_text 监督最终诊断文本；
  - 当前 Tag 的 has_defect 监督语言条件化 MIL 包特征；
  - 同图的 5 个属性分与总分从 all.csv 读取，作为共享评分监督。

为了避免同一图片的 Pass 1 视觉生成被 25 个 Tag 行重复执行，本脚本要求两个离线缓存：
  1. extract_pass1_grounding.py 生成的 Pass 1 Grounding 文本 JSON；
  2. sgin_teacher.py 生成的 SGIN graph_nodes 教师缓存 PT。

运行顺序：
  python sgin_teacher.py
  python extract_pass1_grounding.py
  python train_two_pass.py --small --max-train-steps 2 --max-val-batches 1
  python train_two_pass.py
"""

from __future__ import annotations

import argparse
import csv
import datetime as datetime_module
import json
import math
import os
import random
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

os.environ.setdefault("SWANLAB_API_KEY", "akPc4AqIbhnPXb5lhZjd6")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from sklearn.model_selection import StratifiedKFold
from torch import Tensor, nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    get_linear_schedule_with_warmup,
)
try:
    from transformers import get_constant_schedule_with_warmup
except ImportError:
    get_constant_schedule_with_warmup = None

from sgin_teacher import (
    gather_two_pass_batch,
    load_teacher_cache,
    normalize_image_key,
)
from two_pass_collaborative_framework import TwoPassCollaborativeFramework


ATTRIBUTE_COLUMNS = (
    "artistic_infectivity",
    "composition",
    "details_and_texture",
    "light",
    "structure",
)
DEFAULT_MODEL_ID = "/app/model_cache/pretrained/Qwen2.5-VL-7B-Instruct"


def set_seed(seed: int) -> None:
    """固定所有本训练入口控制的随机源。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id: int) -> None:
    """DataLoader worker 的确定性随机种子。"""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


@dataclass(frozen=True)
class ImageScoreTarget:
    """all.csv 中一张图片的五属性分与总分。"""

    attributes: Tuple[float, float, float, float, float]
    total_score: float


def load_image_score_targets(
    all_csv_path: str,
) -> Tuple[pd.DataFrame, Dict[str, ImageScoreTarget]]:
    """读取图片级 all.csv，并构造规范化图片键到完整评分目标的映射。"""
    dataframe = pd.read_csv(all_csv_path)
    required = {"image_name", "overall_score", *ATTRIBUTE_COLUMNS}
    missing = required - set(dataframe.columns)
    if missing:
        raise ValueError(
            f"{all_csv_path} 缺少图片级评分列 {sorted(missing)}；"
            f"实际列为 {list(dataframe.columns)}"
        )

    dataframe = dataframe.copy()
    dataframe["image_key"] = dataframe["image_name"].map(normalize_image_key)
    targets: Dict[str, ImageScoreTarget] = {}
    for row in dataframe.itertuples(index=False):
        image_key = str(row.image_key)
        attributes = tuple(
            float(getattr(row, column)) for column in ATTRIBUTE_COLUMNS
        )
        total_score = float(row.overall_score)
        target = ImageScoreTarget(
            attributes=attributes,  # type: ignore[arg-type]
            total_score=total_score,
        )
        previous = targets.get(image_key)
        if previous is not None and previous != target:
            raise ValueError(
                f"all.csv 中图片 {image_key} 出现互相冲突的评分目标"
            )
        targets[image_key] = target

    if not targets:
        raise ValueError(f"{all_csv_path} 中没有有效图片级评分记录")
    return dataframe, targets


def load_tag_rows(
    per_defect_csv_path: str,
    image_targets: Mapping[str, ImageScoreTarget],
) -> pd.DataFrame:
    """读取单缺陷 Tag 行，并验证每一行都能回连到 all.csv 的五维评分。"""
    dataframe = pd.read_csv(per_defect_csv_path)
    required = {
        "图像名称",
        "dimension",
        "tag",
        "has_defect",
        "prompt_text",
        "target_text",
    }
    missing = required - set(dataframe.columns)
    if missing:
        raise ValueError(
            f"{per_defect_csv_path} 缺少单缺陷列 {sorted(missing)}；"
            f"实际列为 {list(dataframe.columns)}"
        )

    dataframe = dataframe.copy()
    dataframe["image_key"] = dataframe["图像名称"].map(normalize_image_key)
    unmatched = sorted(set(dataframe["image_key"]) - set(image_targets))
    if unmatched:
        raise KeyError(
            f"单缺陷 CSV 中有 {len(unmatched)} 张图无法在 all.csv 找到五维评分，"
            f"前几个: {unmatched[:5]}"
        )

    has_defect = pd.to_numeric(dataframe["has_defect"], errors="raise")
    invalid_labels = sorted(set(has_defect[~has_defect.isin([0, 1])].tolist()))
    if invalid_labels:
        raise ValueError(
            f"has_defect 必须只包含 0/1，实际发现 {invalid_labels[:5]}"
        )
    dataframe["has_defect"] = has_defect.astype(np.float32)
    return dataframe.reset_index(drop=True)


def calculate_tag_pos_weights(
    train_rows: pd.DataFrame,
    smoothing: float,
    max_pos_weight: float,
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    """仅由当前 train fold 计算每个 Tag 的平滑且截断的 BCE 正例权重。"""
    if smoothing <= 0.0 or not np.isfinite(smoothing):
        raise ValueError("tag pos_weight smoothing 必须是有限正数")
    if max_pos_weight <= 0.0 or not np.isfinite(max_pos_weight):
        raise ValueError("tag pos_weight max 必须是有限正数")

    weights: Dict[str, float] = {}
    records: List[Dict[str, float]] = []
    for tag, group in train_rows.groupby("tag", sort=True):
        positive_count = int((group["has_defect"] == 1).sum())
        support = int(len(group))
        negative_count = support - positive_count
        raw_weight = (negative_count + smoothing) / (positive_count + smoothing)
        applied_weight = min(raw_weight, max_pos_weight)
        weights[str(tag)] = float(applied_weight)
        records.append(
            {
                "tag": str(tag),
                "support": float(support),
                "positive_count": float(positive_count),
                "negative_count": float(negative_count),
                "raw_pos_weight": float(raw_weight),
                "applied_pos_weight": float(applied_weight),
            }
        )
    if not weights:
        raise ValueError("当前 train fold 没有 Tag 行，无法计算 tag pos_weight")
    return weights, records


class TwoPassTagDataset(Dataset):
    """不读取原始图片的 Tag 行级数据集；视觉信息来自两个离线缓存。"""

    def __init__(
        self,
        rows: pd.DataFrame,
        image_targets: Mapping[str, ImageScoreTarget],
    ) -> None:
        self.rows = rows.reset_index(drop=True)
        self.image_targets = image_targets

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Dict[str, object]:
        row = self.rows.iloc[index]
        image_key = str(row["image_key"])
        target = self.image_targets[image_key]
        return {
            "image_name": str(row["图像名称"]),
            "image_key": image_key,
            "dimension": str(row["dimension"]),
            "tag": str(row["tag"]),
            "prompt": str(row["prompt_text"]),
            "target_text": str(row["target_text"]),
            "has_defect": torch.tensor(float(row["has_defect"]), dtype=torch.float32),
            "gt_scores": torch.tensor(target.attributes, dtype=torch.float32),
            "gt_total_score": torch.tensor(target.total_score, dtype=torch.float32),
        }


def collate_two_pass_tag_rows(batch: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """保留文本列表并堆叠所有数值监督。"""
    return {
        "image_names": [str(item["image_name"]) for item in batch],
        "image_keys": [str(item["image_key"]) for item in batch],
        "dimensions": [str(item["dimension"]) for item in batch],
        "tags": [str(item["tag"]) for item in batch],
        "prompts": [str(item["prompt"]) for item in batch],
        "target_texts": [str(item["target_text"]) for item in batch],
        "has_defect": torch.stack(
            [item["has_defect"] for item in batch]  # type: ignore[list-item]
        ),  # [B]
        "gt_scores": torch.stack(
            [item["gt_scores"] for item in batch]  # type: ignore[list-item]
        ),  # [B, 5]
        "gt_total_scores": torch.stack(
            [item["gt_total_score"] for item in batch]  # type: ignore[list-item]
        ),  # [B]
    }


def load_pass1_text_cache(path: str) -> Dict[str, str]:
    """读取 Pass 1 Grounding JSON 缓存。"""
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"找不到 Pass 1 缓存: {path}；请先运行 extract_pass1_grounding.py"
        )
    with open(path, "r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict) or not isinstance(payload.get("texts"), dict):
        raise ValueError(
            f"Pass 1 缓存格式无效: {path}；期望顶层包含 texts 对象"
        )
    return {
        normalize_image_key(key): str(value)
        for key, value in payload["texts"].items()
    }


def ensure_cache_coverage(
    image_keys: Iterable[str],
    pass1_text_cache: Mapping[str, str],
    teacher_cache: Mapping[str, Mapping[str, Tensor]],
) -> None:
    """训练前一次性检查两类缓存覆盖全部图片，避免训练中途才报错。"""
    unique_keys = sorted(set(image_keys))
    missing_pass1 = [key for key in unique_keys if key not in pass1_text_cache]
    missing_teacher = [key for key in unique_keys if key not in teacher_cache]
    outdated_teacher = [
        key
        for key in unique_keys
        if key in teacher_cache and "graph_nodes" not in teacher_cache[key]
    ]
    if missing_pass1:
        raise KeyError(
            f"Pass 1 缓存缺少 {len(missing_pass1)} 张图，前几个: {missing_pass1[:5]}"
        )
    if missing_teacher:
        raise KeyError(
            f"SGIN 缓存缺少 {len(missing_teacher)} 张图，前几个: {missing_teacher[:5]}"
        )
    if outdated_teacher:
        raise KeyError(
            f"SGIN 缓存有 {len(outdated_teacher)} 张图缺少 graph_nodes，前几个: "
            f"{outdated_teacher[:5]}；请重新运行 sgin_teacher.py"
        )


class QwenPass2TextBatchBuilder:
    """
    使用 Qwen chat template 构造 Pass 2 文本和严格无泄漏的 CausalLM labels。

    labels 只覆盖 assistant 的 target_text；评分头的 score_attention_mask 只保留
    user Prompt 与 assistant header，因此不会读取训练答案 token。
    """

    def __init__(self, processor: AutoProcessor) -> None:
        self.processor = processor
        self.tokenizer = processor.tokenizer

    def _encode(self, text: str) -> List[int]:
        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            return_attention_mask=False,
        )
        input_ids = encoded["input_ids"]
        if input_ids and isinstance(input_ids[0], list):
            input_ids = input_ids[0]
        return [int(token_id) for token_id in input_ids]

    @staticmethod
    def _user_text(pass1_text: str, prompt: str) -> str:
        return (
            "初步视觉诊断（Pass 1 Grounding）：\n"
            f"{pass1_text}\n\n"
            "当前单缺陷诊断任务（Pass 2）：\n"
            f"{prompt}\n\n"
            "请基于专家软提示与上述 Grounding，给出准确、简洁的最终诊断。"
        )

    def _chat_text(
        self,
        pass1_text: str,
        prompt: str,
        target_text: Optional[str],
    ) -> Tuple[List[int], Optional[List[int]], List[int]]:
        user_message = {
            "role": "user",
            "content": [{"type": "text", "text": self._user_text(pass1_text, prompt)}],
        }
        generation_prefix = self.processor.apply_chat_template(
            [user_message],
            tokenize=False,
            add_generation_prompt=True,
        )
        prefix_ids = self._encode(generation_prefix)
        if target_text is None:
            return prefix_ids, None, [1] * len(prefix_ids)

        full_messages = [
            user_message,
            {
                "role": "assistant",
                "content": [{"type": "text", "text": target_text}],
            },
        ]
        full_text = self.processor.apply_chat_template(
            full_messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        full_ids = self._encode(full_text)
        if full_ids[: len(prefix_ids)] != prefix_ids:
            raise RuntimeError(
                "Qwen chat template 的 generation prefix 不是完整训练文本的前缀；"
                "无法安全构造无泄漏 labels"
            )

        labels = [-100] * len(prefix_ids) + full_ids[len(prefix_ids) :]
        score_mask = [1] * len(prefix_ids) + [0] * (
            len(full_ids) - len(prefix_ids)
        )
        return full_ids, labels, score_mask

    def __call__(
        self,
        pass1_texts: Sequence[str],
        prompts: Sequence[str],
        target_texts: Optional[Sequence[str]],
    ) -> Mapping[str, Tensor]:
        if target_texts is not None and len(target_texts) != len(pass1_texts):
            raise ValueError("target_texts 与 pass1_texts 的数量必须一致")
        if len(prompts) != len(pass1_texts):
            raise ValueError("prompts 与 pass1_texts 的数量必须一致")

        encoded_rows: List[List[int]] = []
        label_rows: List[Optional[List[int]]] = []
        score_mask_rows: List[List[int]] = []
        for index, (pass1_text, prompt) in enumerate(zip(pass1_texts, prompts)):
            target_text = target_texts[index] if target_texts is not None else None
            token_ids, labels, score_mask = self._chat_text(
                pass1_text=pass1_text,
                prompt=prompt,
                target_text=target_text,
            )
            encoded_rows.append(token_ids)
            label_rows.append(labels)
            score_mask_rows.append(score_mask)

        max_length = max(len(row) for row in encoded_rows)
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id
        if pad_token_id is None:
            raise ValueError("Qwen tokenizer 必须定义 pad_token_id 或 eos_token_id")

        batch_size = len(encoded_rows)
        input_ids = torch.full(
            (batch_size, max_length), int(pad_token_id), dtype=torch.long
        )  # [B, L_text]
        attention_mask = torch.zeros_like(input_ids)  # [B, L_text]
        score_attention_mask = torch.zeros_like(input_ids)  # [B, L_text]
        labels_tensor = (
            torch.full((batch_size, max_length), -100, dtype=torch.long)
            if target_texts is not None
            else None
        )

        left_padding = self.tokenizer.padding_side == "left"
        for row_index, token_ids in enumerate(encoded_rows):
            start = max_length - len(token_ids) if left_padding else 0
            stop = start + len(token_ids)
            input_ids[row_index, start:stop] = torch.tensor(token_ids, dtype=torch.long)
            attention_mask[row_index, start:stop] = 1
            score_attention_mask[row_index, start:stop] = torch.tensor(
                score_mask_rows[row_index], dtype=torch.long
            )
            if labels_tensor is not None:
                assert label_rows[row_index] is not None
                labels_tensor[row_index, start:stop] = torch.tensor(
                    label_rows[row_index], dtype=torch.long
                )

        result: Dict[str, Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "score_attention_mask": score_attention_mask,
        }
        if labels_tensor is not None:
            result["labels"] = labels_tensor
        return result


def select_fold_image_keys(
    all_dataframe: pd.DataFrame,
    valid_image_keys: Iterable[str],
    fold: int,
    seed: int,
    small: bool,
    small_n: int,
) -> Tuple[set[str], set[str]]:
    """严格按 all.csv 的 overall_score // 5 做图片级 5 折分层。"""
    valid_key_set = set(valid_image_keys)
    split_dataframe = all_dataframe[
        all_dataframe["image_key"].isin(valid_key_set)
    ].drop_duplicates("image_key")
    if len(split_dataframe) < 5:
        raise ValueError("可用于分层切分的图片数少于 5")

    labels = (split_dataframe["overall_score"].astype(float) // 5).astype(int)
    indices = np.arange(len(split_dataframe))
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    splits = list(splitter.split(indices, labels))
    if fold < 0 or fold >= len(splits):
        raise ValueError(f"--fold 必须在 [0, {len(splits) - 1}]，实际为 {fold}")

    train_indices, val_indices = splits[fold]
    image_keys = split_dataframe["image_key"].tolist()
    train_keys = {image_keys[index] for index in train_indices}
    val_keys = {image_keys[index] for index in val_indices}

    if small:
        if small_n < 5:
            raise ValueError("--small-n 至少为 5，保证 train/val 都有图片")
        rng = np.random.RandomState(seed)
        train_count = min(max(1, int(small_n * 0.8)), len(train_keys))
        val_count = min(max(1, small_n - train_count), len(val_keys))
        train_keys = set(rng.choice(sorted(train_keys), size=train_count, replace=False))
        val_keys = set(rng.choice(sorted(val_keys), size=val_count, replace=False))

    if train_keys & val_keys:
        raise RuntimeError("图片级 train/val 切分发生重叠")
    return train_keys, val_keys


def _safe_correlation(left: np.ndarray, right: np.ndarray, rank: bool) -> float:
    """无额外 SciPy 依赖的 Pearson/Spearman 相关系数。"""
    if left.size < 2:
        return float("nan")
    left_values = pd.Series(left).rank().to_numpy() if rank else left
    right_values = pd.Series(right).rank().to_numpy() if rank else right
    if np.isclose(np.std(left_values), 0.0) or np.isclose(np.std(right_values), 0.0):
        return float("nan")
    return float(np.corrcoef(left_values, right_values)[0, 1])


def _regression_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
    prefix: str,
) -> Dict[str, float]:
    """计算单标量目标的一组回归指标。"""
    errors = predictions - targets
    return {
        f"{prefix}_MAE": float(np.mean(np.abs(errors))),
        f"{prefix}_RMSE": float(np.sqrt(np.mean(np.square(errors)))),
        f"{prefix}_SROCC": _safe_correlation(predictions, targets, rank=True),
        f"{prefix}_PLCC": _safe_correlation(predictions, targets, rank=False),
    }


def aggregate_by_image(
    image_keys: Sequence[str],
    pred_scores: np.ndarray,
    gt_scores: np.ndarray,
    pred_totals: np.ndarray,
    gt_totals: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """将同一图片的 25 个 Tag 行预测均值聚合成图片级结果。"""
    grouped: Dict[str, Dict[str, List[np.ndarray]]] = defaultdict(
        lambda: {
            "pred_scores": [],
            "gt_scores": [],
            "pred_totals": [],
            "gt_totals": [],
        }
    )
    for index, image_key in enumerate(image_keys):
        group = grouped[image_key]
        group["pred_scores"].append(pred_scores[index])
        group["gt_scores"].append(gt_scores[index])
        group["pred_totals"].append(np.asarray(pred_totals[index]))
        group["gt_totals"].append(np.asarray(gt_totals[index]))

    image_pred_scores, image_gt_scores = [], []
    image_pred_totals, image_gt_totals = [], []
    for image_key, group in grouped.items():
        score_targets = np.stack(group["gt_scores"])
        total_targets = np.asarray(group["gt_totals"], dtype=np.float64)
        if not np.allclose(score_targets, score_targets[0]):
            raise ValueError(f"图片 {image_key} 的五属性 GT 在不同 Tag 行中不一致")
        if not np.allclose(total_targets, total_targets[0]):
            raise ValueError(f"图片 {image_key} 的总分 GT 在不同 Tag 行中不一致")
        image_pred_scores.append(np.mean(np.stack(group["pred_scores"]), axis=0))
        image_gt_scores.append(score_targets[0])
        image_pred_totals.append(float(np.mean(group["pred_totals"])))
        image_gt_totals.append(float(total_targets[0]))

    return (
        np.asarray(image_pred_scores, dtype=np.float64),
        np.asarray(image_gt_scores, dtype=np.float64),
        np.asarray(image_pred_totals, dtype=np.float64),
        np.asarray(image_gt_totals, dtype=np.float64),
    )


def calculate_validation_metrics(
    image_keys: Sequence[str],
    pred_scores: np.ndarray,
    gt_scores: np.ndarray,
    pred_totals: np.ndarray,
    gt_totals: np.ndarray,
    tag_logits: np.ndarray,
    tag_targets: np.ndarray,
) -> Dict[str, float]:
    """同时报告 Tag 行级和图片均值聚合后的评分指标。"""
    metrics: Dict[str, float] = {}
    for index, attribute_name in enumerate(ATTRIBUTE_COLUMNS):
        metrics.update(
            _regression_metrics(
                pred_scores[:, index],
                gt_scores[:, index],
                prefix=f"Val_Row_Attr_{attribute_name}",
            )
        )
    metrics.update(
        _regression_metrics(pred_totals, gt_totals, prefix="Val_Row_Total")
    )

    image_pred_scores, image_gt_scores, image_pred_totals, image_gt_totals = (
        aggregate_by_image(
            image_keys=image_keys,
            pred_scores=pred_scores,
            gt_scores=gt_scores,
            pred_totals=pred_totals,
            gt_totals=gt_totals,
        )
    )
    for index, attribute_name in enumerate(ATTRIBUTE_COLUMNS):
        metrics.update(
            _regression_metrics(
                image_pred_scores[:, index],
                image_gt_scores[:, index],
                prefix=f"Val_ImageMean_Attr_{attribute_name}",
            )
        )
    metrics.update(
        _regression_metrics(
            image_pred_totals,
            image_gt_totals,
            prefix="Val_ImageMean_Total",
        )
    )

    probabilities = 1.0 / (1.0 + np.exp(-np.clip(tag_logits, -80.0, 80.0)))
    predictions = probabilities >= 0.5
    targets = tag_targets.astype(bool)
    true_positive = int(np.logical_and(predictions, targets).sum())
    false_positive = int(np.logical_and(predictions, ~targets).sum())
    false_negative = int(np.logical_and(~predictions, targets).sum())
    denominator = 2 * true_positive + false_positive + false_negative
    metrics["Val_Tag_F1"] = (
        float(2 * true_positive / denominator) if denominator else 0.0
    )
    metrics["Val_Tag_BCE"] = float(
        F.binary_cross_entropy_with_logits(
            torch.from_numpy(tag_logits.astype(np.float32)),
            torch.from_numpy(tag_targets.astype(np.float32)),
        ).item()
    )
    metrics["Val_Images"] = float(len(image_pred_totals))
    metrics["Val_TagRows"] = float(len(tag_logits))
    return metrics


def prepare_model(
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[TwoPassCollaborativeFramework, AutoProcessor]:
    """加载 Qwen、应用 LoRA，并组装 Two-Pass 主模型。"""
    processor = AutoProcessor.from_pretrained(args.model_id)
    processor.tokenizer.padding_side = "left"
    qwen_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_id,
        torch_dtype=qwen_dtype,
    )
    if hasattr(base_model.config, "text_config") and hasattr(base_model.config.text_config, "hidden_size"):
        d_vl = int(base_model.config.text_config.hidden_size)
    else:
        d_vl = int(base_model.config.hidden_size)

    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_rank * 2,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    base_model = get_peft_model(base_model, lora_config)
    base_model.config.use_cache = False
    if hasattr(base_model, "gradient_checkpointing_enable"):
        base_model.gradient_checkpointing_enable()
    if hasattr(base_model, "enable_input_require_grads"):
        base_model.enable_input_require_grads()

    framework = TwoPassCollaborativeFramework(
        vlm_model=base_model,
        tokenizer=processor.tokenizer,
        d_sgin=args.d_sgin,
        d_vl=d_vl,
        num_prefix_tokens=args.num_prefix_tokens,
        num_attributes=5,
        mil_attention_dim=args.mil_attention_dim,
        adapter_hidden_dim=args.adapter_hidden_dim,
        lambda_score=args.lambda_score,
        lambda_align=args.lambda_align,
        lambda_total=args.lambda_total,
        lambda_tag=args.lambda_tag,
        pass2_text_batch_builder=QwenPass2TextBatchBuilder(processor),
    ).to(device)

    visual_parameter_count = 0
    for name, parameter in framework.vlm_model.named_parameters():
        if "visual" in name:
            parameter.requires_grad = False
            visual_parameter_count += parameter.numel()
    print(
        f"[Model] Qwen hidden={d_vl}, LoRA r={args.lora_rank}, "
        f"冻结视觉参数={visual_parameter_count:,}"
    )
    return framework, processor


def prepare_two_pass_batch(
    batch: Mapping[str, object],
    pass1_text_cache: Mapping[str, str],
    teacher_cache: Mapping[str, Mapping[str, Tensor]],
    device: torch.device,
    tag_pos_weights: Optional[Mapping[str, float]] = None,
) -> Dict[str, object]:
    """将 DataLoader 的 Tag 行转换为框架所需的离线专家输入。"""
    image_names = batch["image_names"]
    image_keys = batch["image_keys"]
    dimensions = batch["dimensions"]
    tags = batch["tags"]
    prompts = batch["prompts"]
    if not all(
        isinstance(value, list)
        for value in (image_names, image_keys, dimensions, tags, prompts)
    ):
        raise TypeError("文本 batch 字段必须由 collate_two_pass_tag_rows 返回 list")

    graph_nodes, sgin_scores = gather_two_pass_batch(
        teacher_cache,
        image_names,  # type: ignore[arg-type]
        device=device,
        dtype=torch.float32,
    )
    condition_texts = [
        (
            f"{pass1_text_cache[str(image_key)]}\n\n"
            f"当前语言查询：维度={dimension}；单缺陷标签={tag}。"
        )
        for image_key, dimension, tag in zip(image_keys, dimensions, tags)
    ]

    prepared_batch: Dict[str, object] = {
        "condition_texts": condition_texts,
        "prompts": prompts,
        "target_texts": batch["target_texts"],
        "graph_nodes": graph_nodes,  # [B, 6, 512]
        "sgin_scores": sgin_scores,  # [B, 5]
        "gt_scores": batch["gt_scores"].to(device),  # type: ignore[union-attr]
        "gt_total_scores": batch["gt_total_scores"].to(device),  # type: ignore[union-attr]
        "has_defect": batch["has_defect"].to(device),  # type: ignore[union-attr]
        "image_keys": image_keys,
        "tags": tags,
    }
    if tag_pos_weights is not None:
        missing_tags = [str(tag) for tag in tags if str(tag) not in tag_pos_weights]
        if missing_tags:
            raise KeyError(
                f"当前 batch 的 Tag 未配置 pos_weight，前几个: {missing_tags[:5]}"
            )
        prepared_batch["tag_pos_weight"] = torch.tensor(
            [tag_pos_weights[str(tag)] for tag in tags],
            dtype=torch.float32,
            device=device,
        )  # [B]
    return prepared_batch


def forward_two_pass(
    model: TwoPassCollaborativeFramework,
    prepared_batch: Mapping[str, object],
    train: bool,
    generate_text: bool = False,
    max_new_tokens: int = 128,
):
    """执行一批训练或评估的 Two-Pass 前向传播。"""
    return model.forward_pass2(
        image=None,
        T1_text=prepared_batch["condition_texts"],  # type: ignore[arg-type]
        graph_nodes=prepared_batch["graph_nodes"],  # type: ignore[arg-type]
        sgin_scores=prepared_batch["sgin_scores"],  # type: ignore[arg-type]
        secondary_prompt=prepared_batch["prompts"],  # type: ignore[arg-type]
        target_text=prepared_batch["target_texts"] if train else None,  # type: ignore[arg-type]
        gt_scores=prepared_batch["gt_scores"],  # type: ignore[arg-type]
        gt_total_score=prepared_batch["gt_total_scores"],  # type: ignore[arg-type]
        has_defect=prepared_batch["has_defect"],  # type: ignore[arg-type]
        tag_pos_weight=prepared_batch.get("tag_pos_weight"),  # type: ignore[arg-type]
        generate_text=generate_text,
        max_new_tokens=max_new_tokens,
        generation_kwargs={"do_sample": False, "use_cache": True},
    )


def train_epoch(
    model: TwoPassCollaborativeFramework,
    dataloader: DataLoader,
    pass1_text_cache: Mapping[str, str],
    teacher_cache: Mapping[str, Mapping[str, Tensor]],
    optimizer: AdamW,
    scheduler,
    device: torch.device,
    epoch: int,
    max_train_steps: int,
    tag_pos_weights: Mapping[str, float],
    step_log_fn: Optional[Callable[[Dict[str, float], int], None]] = None,
) -> Dict[str, float]:
    """训练一个 epoch，并返回均值损失。"""
    model.train()
    running_losses: Dict[str, float] = defaultdict(float)
    completed_steps = 0
    autocast_enabled = device.type == "cuda"

    progress = tqdm(dataloader, desc=f"Train epoch {epoch}", leave=False)
    for step, batch in enumerate(progress):
        if max_train_steps > 0 and completed_steps >= max_train_steps:
            break
        prepared_batch = prepare_two_pass_batch(
            batch=batch,
            pass1_text_cache=pass1_text_cache,
            teacher_cache=teacher_cache,
            device=device,
            tag_pos_weights=tag_pos_weights,
        )

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=autocast_enabled,
        ):
            output = forward_two_pass(model, prepared_batch, train=True)
            if output.loss is None:
                raise RuntimeError("训练前向没有返回 loss")

        output.loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            max_norm=1.0,
        )
        optimizer.step()
        scheduler.step()
        completed_steps += 1

        running_losses["loss_total"] += float(output.loss.detach().float().item())
        if output.loss_components is not None:
            for name, value in output.loss_components.items():
                if name != "loss_total":
                    running_losses[name] += float(value.float().item())

        progress.set_postfix(
            loss=f"{float(output.loss.detach().float().item()):.4f}",
            lr=f"{optimizer.param_groups[0]['lr']:.2e}",
        )

        # 🚀 step 级 SwanLab 日志（冒烟测试验证 step 上传链路）
        if step_log_fn is not None:
            step_log_fn(
                {
                    "loss": float(output.loss.detach().float().item()),
                    "lr": optimizer.param_groups[0]['lr'],
                    **{k: float(v.float().item()) for k, v in (output.loss_components or {}).items() if k != "loss_total"},
                },
                step=completed_steps,
            )

    if completed_steps == 0:
        raise RuntimeError("训练 DataLoader 没有产生任何 batch")
    return {
        name: value / completed_steps for name, value in running_losses.items()
    }


@torch.no_grad()
def evaluate_epoch(
    model: TwoPassCollaborativeFramework,
    dataloader: DataLoader,
    pass1_text_cache: Mapping[str, str],
    teacher_cache: Mapping[str, Mapping[str, Tensor]],
    device: torch.device,
    max_val_batches: int,
    gen_eval_batches: int,
    max_new_tokens: int,
) -> Tuple[Dict[str, float], List[Dict[str, str]]]:
    """评估评分、Tag BCE，并抽取有限数量的最终诊断文本。"""
    model.eval()
    pred_scores, gt_scores = [], []
    pred_totals, gt_totals = [], []
    tag_logits, tag_targets = [], []
    image_keys: List[str] = []
    generations: List[Dict[str, str]] = []
    autocast_enabled = device.type == "cuda"

    for batch_index, batch in enumerate(tqdm(dataloader, desc="Validation", leave=False)):
        if max_val_batches > 0 and batch_index >= max_val_batches:
            break
        prepared_batch = prepare_two_pass_batch(
            batch=batch,
            pass1_text_cache=pass1_text_cache,
            teacher_cache=teacher_cache,
            device=device,
        )
        should_generate = batch_index < gen_eval_batches
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=autocast_enabled,
        ):
            output = forward_two_pass(
                model,
                prepared_batch,
                train=False,
                generate_text=should_generate,
                max_new_tokens=max_new_tokens,
            )

        pred_scores.append(output.pred_scores.float().cpu().numpy())
        gt_scores.append(
            prepared_batch["gt_scores"].float().cpu().numpy()  # type: ignore[union-attr]
        )
        pred_totals.append(output.pred_total.float().cpu().numpy())
        gt_totals.append(
            prepared_batch["gt_total_scores"].float().cpu().numpy()  # type: ignore[union-attr]
        )
        tag_logits.append(output.tag_logits.float().cpu().numpy())
        tag_targets.append(
            prepared_batch["has_defect"].float().cpu().numpy()  # type: ignore[union-attr]
        )
        image_keys.extend(prepared_batch["image_keys"])  # type: ignore[arg-type]

        if output.generated_text is not None:
            for image_key, tag, generated_text in zip(
                prepared_batch["image_keys"],  # type: ignore[arg-type]
                prepared_batch["tags"],  # type: ignore[arg-type]
                output.generated_text,
            ):
                generations.append(
                    {
                        "image_key": str(image_key),
                        "tag": str(tag),
                        "generated_text": generated_text,
                    }
                )

    if not pred_scores:
        raise RuntimeError("验证 DataLoader 没有产生任何 batch")
    metrics = calculate_validation_metrics(
        image_keys=image_keys,
        pred_scores=np.concatenate(pred_scores, axis=0),
        gt_scores=np.concatenate(gt_scores, axis=0),
        pred_totals=np.concatenate(pred_totals, axis=0),
        gt_totals=np.concatenate(gt_totals, axis=0),
        tag_logits=np.concatenate(tag_logits, axis=0),
        tag_targets=np.concatenate(tag_targets, axis=0),
    )
    model.train()
    return metrics, generations


def save_checkpoint(
    output_dir: str,
    model: TwoPassCollaborativeFramework,
    processor: AutoProcessor,
    optimizer: AdamW,
    scheduler,
    epoch: int,
    metrics: Mapping[str, float],
    args: argparse.Namespace,
) -> None:
    """保存 LoRA 与所有 Two-Pass 自定义头；恢复时两者必须一起加载。"""
    os.makedirs(output_dir, exist_ok=True)
    model.vlm_model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    torch.save(
        {
            "mil_pooling": model.mil_pooling.state_dict(),
            "soft_prompt_adapter": model.soft_prompt_adapter.state_dict(),
            "sgin_score_embedder": model.sgin_score_embedder.state_dict(),
            "score_head": model.score_head.state_dict(),
            "total_score_head": model.total_score_head.state_dict(),
            "tag_defect_head": model.tag_defect_head.state_dict(),
            "epoch": epoch,
            "metrics": dict(metrics),
            "args": vars(args),
        },
        os.path.join(output_dir, "two_pass_heads.pt"),
    )
    torch.save(
        {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
        },
        os.path.join(output_dir, "trainer_state.pt"),
    )


"""------------------ SwanLab 安全封装 ------------------"""
_swanlab_logger = None


def _load_dotenv() -> None:
    """自动加载脚本同目录下的 .env 文件到环境变量（零依赖）。"""
    dotenv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.isfile(dotenv_path):
        return
    with open(dotenv_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key, value = key.strip(), value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


def _init_swanlab(args, run_dir: str) -> None:
    """安全初始化 SwanLab：失败自动降级为纯日志，不影响主流程。"""
    global _swanlab_logger
    if args.no_swanlab:
        return
    _load_dotenv()
    try:
        import swanlab
        # 版本兼容保护（照搬smoke_test.py的坑位）
        if not hasattr(swanlab, "Text"):
            swanlab.Text = lambda text, caption=None: str(text)
        if not hasattr(swanlab, "Table"):
            def _fallback_table(columns, data):
                return {columns[i]: [row[i] for row in data] for i in range(len(columns))}
            swanlab.Table = _fallback_table
        # 实验名自动用run_dir时间戳，避免和其他实验重名
        name = args.swanlab_name or os.path.basename(run_dir)
        swanlab.init(
            project=args.swanlab_project,
            name=name,
            config=vars(args),
            mode="cloud",
            logdir=run_dir,
            console=False,
        )
        _swanlab_logger = swanlab
        print(f"[SwanLab] ✅ 已启用: project={args.swanlab_project}, name={name}")
    except ImportError:
        print("[SwanLab] ⚠️ 未安装 swanlab，自动降级为纯日志（请 pip install swanlab）")
        _swanlab_logger = None
    except Exception as e:
        print(f"[SwanLab] ⚠️ 初始化失败（{e.__class__.__name__}: {str(e)}），自动降级为纯日志")
        _swanlab_logger = None


def _log_to_swanlab(metrics: Dict[str, float], step: Optional[int] = None, prefix: str = "") -> None:
    """安全写日志到 SwanLab：失败自动跳过，不影响主流程。"""
    global _swanlab_logger
    if _swanlab_logger is None:
        return
    try:
        log_dict = {f"{prefix}/{k}": v for k, v in metrics.items()} if prefix else metrics
        if step is not None:
            _swanlab_logger.log(log_dict, step=step)
        else:
            _swanlab_logger.log(log_dict)
    except Exception as e:
        print(f"[SwanLab] ⚠️ 写日志失败（{e.__class__.__name__}: {str(e)}），跳过本次")


def _finish_swanlab() -> None:
    """安全结束 SwanLab：失败自动忽略。"""
    global _swanlab_logger
    if _swanlab_logger is None:
        return
    try:
        _swanlab_logger.finish()
        print("[SwanLab] ✅ 实验已提交，链接请查看控制台输出")
    except Exception as e:
        print(f"[SwanLab] ⚠️ 结束时出错（{e.__class__.__name__}: {str(e)}），忽略")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="训练 Small-Teaches-Large Two-Pass 单缺陷 Tag 行级模型"
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--per-defect-csv",
        default="/workspace/data/csv_data/005sketch_stage1_per_defect_train_002.csv",
    )
    parser.add_argument(
        "--all-csv",
        default="/workspace/data/csv_data/all.csv",
    )
    parser.add_argument(
        "--pass1-cache",
        default="/workspace/cache/pass1_grounding.json",
    )
    parser.add_argument(
        "--teacher-cache",
        default="/workspace/cache/sgin_teacher_fold0.pt",
    )
    parser.add_argument(
        "--output-dir",
        default="/app/trained_models/two_pass_collaborative",
    )
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--warmup-ratio", type=float, default=0.01)
    parser.add_argument(
        "--scheduler-type",
        choices=("constant", "linear"),
        default="constant",
    )
    parser.add_argument("--d-sgin", type=int, default=512)
    parser.add_argument("--mil-attention-dim", type=int, default=256)
    parser.add_argument("--adapter-hidden-dim", type=int, default=1024)
    parser.add_argument("--num-prefix-tokens", type=int, default=8)
    parser.add_argument("--lambda-score", type=float, default=1.5)
    parser.add_argument("--lambda-align", type=float, default=0.1)
    parser.add_argument("--lambda-total", type=float, default=0.5)
    parser.add_argument("--lambda-tag", type=float, default=0.3)
    parser.add_argument("--tag-pos-weight-smoothing", type=float, default=1.0)
    parser.add_argument("--tag-pos-weight-max", type=float, default=10.0)
    parser.add_argument(
        "--max-train-steps",
        type=int,
        default=0,
        help="每个 epoch 最多 optimizer steps；0 表示不限制",
    )
    parser.add_argument(
        "--max-val-batches",
        type=int,
        default=0,
        help="验证最多 batch；0 表示完整验证集",
    )
    parser.add_argument(
        "--gen-eval-batches",
        type=int,
        default=1,
        help="验证时生成最终诊断的 batch 数；0 表示跳过生成",
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--small-n", type=int, default=10)
    parser.add_argument("--no-save", action="store_true")
    # ---- SwanLab 参数（默认开启；加 --no-swanlab 可临时关闭） ----
    parser.add_argument(
        "--no-swanlab",
        action="store_true",
        help="关闭 SwanLab 实验记录（默认开启）",
    )
    parser.add_argument(
        "--swanlab-project",
        default=os.environ.get("SWANLAB_PROJECT", "two_pass_collaborative"),
        help="SwanLab 项目名，默认读环境变量 SWANLAB_PROJECT，否则用 two_pass_collaborative",
    )
    parser.add_argument(
        "--swanlab-name",
        default=None,
        help="SwanLab 实验名，默认自动用 run_dir 时间戳避免重名",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("--epochs 与 --batch-size 必须为正整数")
    if args.num_prefix_tokens <= 0 or args.d_sgin <= 0:
        raise ValueError("--num-prefix-tokens 与 --d-sgin 必须为正整数")
    if args.max_new_tokens <= 0:
        raise ValueError("--max-new-tokens 必须为正整数")
    if not 0.0 <= args.warmup_ratio < 1.0:
        raise ValueError("--warmup-ratio 必须在 [0, 1) 内")
    if any(
        value < 0.0
        for value in (
            args.lambda_score,
            args.lambda_align,
            args.lambda_total,
            args.lambda_tag,
        )
    ):
        raise ValueError("所有 lambda 权重都不可为负数")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Setup] device={device}, fold={args.fold}, seed={args.seed}")

    all_dataframe, image_targets = load_image_score_targets(args.all_csv)
    tag_rows = load_tag_rows(args.per_defect_csv, image_targets)
    valid_image_keys = set(tag_rows["image_key"].tolist())
    train_keys, val_keys = select_fold_image_keys(
        all_dataframe=all_dataframe,
        valid_image_keys=valid_image_keys,
        fold=args.fold,
        seed=args.seed,
        small=args.small,
        small_n=args.small_n,
    )
    train_rows = tag_rows[tag_rows["image_key"].isin(train_keys)].reset_index(drop=True)
    val_rows = tag_rows[tag_rows["image_key"].isin(val_keys)].reset_index(drop=True)
    if train_rows.empty or val_rows.empty:
        raise RuntimeError("训练或验证 Tag 行为空，请检查图片级切分与 CSV 键")
    tag_pos_weights, tag_pos_weight_records = calculate_tag_pos_weights(
        train_rows=train_rows,
        smoothing=args.tag_pos_weight_smoothing,
        max_pos_weight=args.tag_pos_weight_max,
    )
    print(
        f"[Split] train images={len(train_keys)}, rows={len(train_rows)}; "
        f"val images={len(val_keys)}, rows={len(val_rows)}; "
        f"tag weights={len(tag_pos_weights)}"
    )

    pass1_text_cache = load_pass1_text_cache(args.pass1_cache)
    teacher_cache = load_teacher_cache(args.teacher_cache)

    needed_keys = set(train_rows["image_key"]) | set(val_rows["image_key"])
    missing_or_outdated = [
        k for k in needed_keys
        if k not in teacher_cache or "graph_nodes" not in teacher_cache[k]
    ]
    if missing_or_outdated:
        print(
            f"[AutoFix] teacher_cache 缺 {len(missing_or_outdated)} 张 graph_nodes，"
            f"自动重跑 sgin_teacher.py ..."
        )
        teacher_dir = os.path.dirname(os.path.abspath(__file__))
        ret = subprocess.run(
            [sys.executable, os.path.join(teacher_dir, "sgin_teacher.py")],
            check=True,
        )
        teacher_cache = load_teacher_cache(args.teacher_cache)
        print("[AutoFix] ✅ teacher_cache 已重新生成")

    ensure_cache_coverage(
        image_keys=needed_keys,
        pass1_text_cache=pass1_text_cache,
        teacher_cache=teacher_cache,
    )

    train_dataset = TwoPassTagDataset(train_rows, image_targets)
    val_dataset = TwoPassTagDataset(val_rows, image_targets)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker if args.num_workers > 0 else None,
        generator=generator,
        collate_fn=collate_two_pass_tag_rows,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker if args.num_workers > 0 else None,
        collate_fn=collate_two_pass_tag_rows,
    )

    model, processor = prepare_model(args, device)
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    if not trainable_parameters:
        raise RuntimeError("没有可训练参数；请检查 LoRA 与 Two-Pass 自定义头配置")
    optimizer = AdamW(
        trainable_parameters,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    batches_per_epoch = min(
        len(train_loader),
        args.max_train_steps if args.max_train_steps > 0 else len(train_loader),
    )
    total_steps = max(1, args.epochs * batches_per_epoch)
    warmup_steps = int(total_steps * args.warmup_ratio)
    if args.scheduler_type == "constant":
        if get_constant_schedule_with_warmup is None:
            raise RuntimeError(
                "当前 Transformers 不支持 get_constant_schedule_with_warmup；"
                "请升级 Transformers 或传入 --scheduler-type linear"
            )
        scheduler = get_constant_schedule_with_warmup(optimizer, warmup_steps)
    else:
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )
    print(
        f"[Schedule] type={args.scheduler_type}, total_steps={total_steps}, "
        f"warmup_steps={warmup_steps}, trainable_params="
        f"{sum(parameter.numel() for parameter in trainable_parameters):,}"
    )

    run_dir = os.path.join(
        args.output_dir,
        f"fold{args.fold}_{datetime_module.datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "run_config.json"), "w", encoding="utf-8") as file:
        json.dump(vars(args), file, ensure_ascii=False, indent=2)
    with open(
        os.path.join(run_dir, "tag_pos_weights.json"), "w", encoding="utf-8"
    ) as file:
        json.dump(tag_pos_weight_records, file, ensure_ascii=False, indent=2)

    # ---- SwanLab 初始化（冒烟测试必加 --use-swanlab） ----
    _init_swanlab(args, run_dir)
    global_step = 0  # 全局 step 计数器（跨 epoch）
    step_log_fn = lambda metrics, step: _log_to_swanlab(
        metrics, step=global_step + step, prefix="train_step"
    ) if _swanlab_logger else None

    best_rmse = math.inf
    metrics_history: List[Dict[str, float]] = []
    try:
        for epoch in range(1, args.epochs + 1):
            train_losses = train_epoch(
                model=model,
                dataloader=train_loader,
                pass1_text_cache=pass1_text_cache,
                teacher_cache=teacher_cache,
                optimizer=optimizer,
                scheduler=scheduler,
                device=device,
                epoch=epoch,
                max_train_steps=args.max_train_steps,
                tag_pos_weights=tag_pos_weights,
                step_log_fn=step_log_fn,  # 🔥 冒烟测试验证 step 级 swanlab 上传
            )
            global_step += batches_per_epoch  # 更新全局 step
            val_metrics, generations = evaluate_epoch(
                model=model,
                dataloader=val_loader,
                pass1_text_cache=pass1_text_cache,
                teacher_cache=teacher_cache,
                device=device,
                max_val_batches=args.max_val_batches,
                gen_eval_batches=args.gen_eval_batches,
                max_new_tokens=args.max_new_tokens,
            )
            epoch_metrics = {"epoch": float(epoch), **train_losses, **val_metrics}
            metrics_history.append(epoch_metrics)
            print(
                f"[Epoch {epoch}] train_loss={train_losses.get('loss_total', float('nan')):.4f}; "
                f"Val_ImageMean_Total_RMSE={val_metrics['Val_ImageMean_Total_RMSE']:.4f}; "
                f"Val_Tag_F1={val_metrics['Val_Tag_F1']:.4f}"
            )
            # 🎯 epoch 级 SwanLab 日志（冒烟测试验证 train+val 上传链路）
            _log_to_swanlab(
                metrics={
                    "loss_total": train_losses.get("loss_total", float("nan")),
                    **{k: v for k, v in train_losses.items() if k != "loss_total"},
                },
                step=epoch,
                prefix="train_epoch",
            )
            _log_to_swanlab(
                metrics={
                    "Val_ImageMean_Total_RMSE": val_metrics.get("Val_ImageMean_Total_RMSE", float("nan")),
                    "Val_Tag_F1": val_metrics.get("Val_Tag_F1", float("nan")),
                    **{k: v for k, v in val_metrics.items() if k not in ("Val_ImageMean_Total_RMSE", "Val_Tag_F1")},
                },
                step=epoch,
                prefix="val",
            )

            with open(
                os.path.join(run_dir, "epoch_metrics.json"), "w", encoding="utf-8"
            ) as file:
                json.dump(metrics_history, file, ensure_ascii=False, indent=2)
            if generations:
                generation_path = os.path.join(
                    run_dir, f"val_generations_epoch{epoch}.jsonl"
                )
                with open(generation_path, "w", encoding="utf-8") as file:
                    for record in generations:
                        file.write(json.dumps(record, ensure_ascii=False) + "\n")

            current_rmse = val_metrics["Val_ImageMean_Total_RMSE"]
            if current_rmse < best_rmse:
                best_rmse = current_rmse
                if not args.no_save:
                    checkpoint_dir = os.path.join(run_dir, "best")
                    save_checkpoint(
                        output_dir=checkpoint_dir,
                        model=model,
                        processor=processor,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        epoch=epoch,
                        metrics=val_metrics,
                        args=args,
                    )
                    print(f"[Checkpoint] 新 best 保存至 {checkpoint_dir}")
    finally:
        # 🔥 无论训练成功还是中途炸了，都保证 SwanLab 实验被正确结束
        _finish_swanlab()
        print(f"[Done] best Val_ImageMean_Total_RMSE={best_rmse:.4f}; run_dir={run_dir}")


if __name__ == "__main__":
    main()