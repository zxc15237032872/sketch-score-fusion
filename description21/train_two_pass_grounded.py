"""
SGIN 最终评分、Qwen 缺陷描述与完整 Q-Former 双向交互的训练入口。

训练单位是“图片”，而非独立 Tag 行：
  - 每张图的 25 个 Tag 先分别完成文字诊断、稠密 Patch 局部证据路由和 Tag BCE；
  - SGIN 原图节点通过作者 Q-Former 查询同图全部 Tag 的无答案上下文表征；
  - 五属性分与总分只在图片级计算一次，避免同一全局标签被复制 25 次。

Pass 1 缓存兼容：
  - 旧版与新版缓存都只读取 ``texts`` 作为全图视觉摘要；
  - 当前 Tag 直接从完整 SGIN F4 [2048, 7, 7] 的 49 个空间 Patch 中选择证据；
  - 不依赖无监督生成框，因此不要求候选框覆盖或定位准确。
"""

from __future__ import annotations

import argparse
import datetime as datetime_module
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

if TYPE_CHECKING:
    from transformers import AutoProcessor

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score, cohen_kappa_score, f1_score, roc_auc_score
from torch import Tensor
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

try:
    from transformers import get_constant_schedule_with_warmup
except ImportError:
    get_constant_schedule_with_warmup = None

from grounded_two_pass_framework import GroundedTwoPassCollaborativeFramework
from checkpoint_selection import QWK_KEY, SCORE_KEY, SELECTION_RULE, selection_score, with_selection_metrics
from training_resume import (capture_training_state, prepare_resume, restore_optimizer_scheduler,
                             restore_training_randomness, seed_resume_outputs)
from training_protocol import accumulation_groups, optimizer_parameter_groups, optimizer_steps_per_epoch
from semantic_defect import classification_metrics, prior_probabilities, validate_custom_state_migration
from feedback_diagnostics import (feedback_summary, sgin_state_digest, begin_backbone_freeze_audit,
                                  backbone_gradient_metrics, update_backbone_freeze_audit)
from pass1_grounding import GroundingRecord, load_grounding_records
from sgin_teacher import (
    gather_grounded_two_pass_batch,
    load_teacher_cache,
    normalize_image_key,
)


ATTRIBUTE_COLUMNS = (
    "artistic_infectivity",
    "composition",
    "details_and_texture",
    "light",
    "structure",
)
DEFAULT_MODEL_ID = "/app/model_cache/pretrained/Qwen2.5-VL-7B-Instruct"


def set_seed(seed: int) -> None:
    """固定训练入口控制的随机源。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id: int) -> None:
    """设置 DataLoader worker 的确定性随机种子。"""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


@dataclass(frozen=True)
class ImageScoreTarget:
    """一张图的五属性真值和总分真值。"""

    attributes: Tuple[float, float, float, float, float]
    total_score: float


def load_image_score_targets(
    all_csv_path: str,
) -> Tuple[pd.DataFrame, Dict[str, ImageScoreTarget]]:
    """读取图片级 all.csv，并构造规范化图片键到评分目标的映射。"""
    dataframe = pd.read_csv(all_csv_path)
    required = {"image_name", "overall_score", *ATTRIBUTE_COLUMNS}
    missing = required - set(dataframe.columns)
    if missing:
        raise ValueError(
            f"{all_csv_path} 缺少图片级评分列 {sorted(missing)}；"
            f"实际列为 {list(dataframe.columns)}"
        )
    dataframe = dataframe.copy()
    score_values = dataframe[["overall_score", *ATTRIBUTE_COLUMNS]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(score_values.to_numpy()).all():
        raise ValueError("all.csv contains non-finite scores")
    if not score_values[list(ATTRIBUTE_COLUMNS)].apply(lambda c: c.between(1, 5)).all().all():
        raise ValueError("Attribute scores must be in [1,5]")
    if not score_values["overall_score"].between(60, 100).all():
        raise ValueError("Total scores must be in [60,100]")
    dataframe[score_values.columns] = score_values
    dataframe["image_key"] = dataframe["image_name"].map(normalize_image_key)

    targets: Dict[str, ImageScoreTarget] = {}
    for row in dataframe.itertuples(index=False):
        image_key = str(row.image_key)
        target = ImageScoreTarget(
            attributes=tuple(
                float(getattr(row, column)) for column in ATTRIBUTE_COLUMNS
            ),  # type: ignore[arg-type]
            total_score=float(row.overall_score),
        )
        previous = targets.get(image_key)
        if previous is not None and previous != target:
            raise ValueError(f"all.csv 中图片 {image_key} 存在冲突评分目标")
        targets[image_key] = target
    if not targets:
        raise ValueError(f"{all_csv_path} 中没有有效图片级评分记录")
    return dataframe, targets


def load_tag_rows(
    per_defect_csv_path: str,
    image_targets: Mapping[str, ImageScoreTarget],
) -> pd.DataFrame:
    """读取单缺陷 Tag 行，并验证每一行可回连到图片级评分。"""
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
    if dataframe[list(required)].isna().any().any():
        raise ValueError("Tag CSV contains missing values")
    if dataframe.duplicated(["image_key", "tag"]).any():
        raise ValueError("Each image/tag pair must occur exactly once")
    if not set(dataframe["dimension"]).issubset({"构图", "明暗", "质感", "结构"}):
        raise ValueError("Only four description dimensions are supported; appeal has no defect tags")
    if (dataframe.groupby("tag")["dimension"].nunique() > 1).any():
        raise ValueError("One tag cannot belong to multiple description dimensions")
    unmatched = sorted(set(dataframe["image_key"]) - set(image_targets))
    if unmatched:
        raise KeyError(
            f"单缺陷 CSV 有 {len(unmatched)} 张图无法在 all.csv 找到评分，"
            f"前几个: {unmatched[:5]}"
        )
    has_defect = pd.to_numeric(dataframe["has_defect"], errors="raise")
    invalid = sorted(set(has_defect[~has_defect.isin([0, 1])].tolist()))
    if invalid:
        raise ValueError(f"has_defect 必须只包含 0/1，实际发现 {invalid[:5]}")
    dataframe["has_defect"] = has_defect.astype(np.float32)
    return dataframe.reset_index(drop=True)


def calculate_tag_pos_weights(
    train_rows: pd.DataFrame,
    smoothing: float,
    max_pos_weight: float,
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    """只使用当前训练 fold 统计每个 Tag 的平滑 BCE 正例权重。"""
    if smoothing <= 0.0 or not np.isfinite(smoothing):
        raise ValueError("tag pos_weight smoothing 必须是有限正数")
    if max_pos_weight <= 0.0 or not np.isfinite(max_pos_weight):
        raise ValueError("tag pos_weight max 必须是有限正数")
    weights: Dict[str, float] = {}
    records: List[Dict[str, float]] = []
    for tag, group in train_rows.groupby("tag", sort=True):
        positives = int((group["has_defect"] == 1).sum())
        support = int(len(group))
        negatives = support - positives
        raw_weight = (negatives + smoothing) / (positives + smoothing)
        applied_weight = min(raw_weight, max_pos_weight)
        weights[str(tag)] = float(applied_weight)
        records.append(
            {
                "tag": str(tag),
                "support": float(support),
                "positive_count": float(positives),
                "negative_count": float(negatives),
                "raw_pos_weight": float(raw_weight),
                "applied_pos_weight": float(applied_weight),
            }
        )
    if not weights:
        raise ValueError("当前训练 fold 没有 Tag 行，无法计算 pos_weight")
    return weights, records


def select_fold_image_keys(
    all_dataframe: pd.DataFrame,
    valid_image_keys: Iterable[str],
    fold: int,
    seed: int,
    small: bool,
    small_n: int,
) -> Tuple[set[str], set[str]]:
    """按图片级 overall_score // 5 做 5 折分层，严格隔离 train / val 图片。"""
    valid_key_set = set(valid_image_keys)
    # Match the SGIN protocol: split the complete all.csv first, then intersect
    # with available tag images. Filtering before StratifiedKFold changes folds.
    split_dataframe = all_dataframe.drop_duplicates("image_key")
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
    train_keys = {image_keys[index] for index in train_indices} & valid_key_set
    val_keys = {image_keys[index] for index in val_indices} & valid_key_set
    if not train_keys or not val_keys:
        raise ValueError("No train/validation images remain after intersecting tag images")

    if small:
        if small_n < 5:
            raise ValueError("--small-n 至少为 5，保证 train/val 都有图片")
        rng = np.random.RandomState(seed)
        train_count = min(max(1, int(small_n * 0.8)), len(train_keys))
        val_count = min(max(1, small_n - train_count), len(val_keys))
        train_keys = set(
            rng.choice(sorted(train_keys), size=train_count, replace=False)
        )
        val_keys = set(
            rng.choice(sorted(val_keys), size=val_count, replace=False)
        )
    if train_keys & val_keys:
        raise RuntimeError("图片级 train/val 切分发生重叠")
    return train_keys, val_keys


class TwoPassImageDataset(Dataset):
    """
    图片级数据集。

    每个 item 保留该图所有 Tag 行，确保图片级评分损失只在聚合所有 Tag 表征后计算。
    """

    def __init__(
        self,
        rows: pd.DataFrame,
        image_targets: Mapping[str, ImageScoreTarget],
    ) -> None:
        self.samples: List[Dict[str, object]] = []
        for image_key, group in rows.groupby("image_key", sort=False):
            image_names = group["图像名称"].astype(str).unique().tolist()
            if len(image_names) != 1:
                raise ValueError(f"图片键 {image_key} 对应多个原始文件名: {image_names}")
            target = image_targets[str(image_key)]
            tag_rows = [
                {
                    "dimension": str(row.dimension),
                    "tag": str(row.tag),
                    "prompt": str(row.prompt_text),
                    "target_text": str(row.target_text),
                    "has_defect": float(row.has_defect),
                }
                for row in group.itertuples(index=False)
            ]
            if not tag_rows:
                raise ValueError(f"图片 {image_key} 没有 Tag 行")
            self.samples.append(
                {
                    "image_name": image_names[0],
                    "image_key": str(image_key),
                    "tag_rows": tag_rows,
                    "gt_scores": torch.tensor(target.attributes, dtype=torch.float32),
                    "gt_total_score": torch.tensor(
                        target.total_score,
                        dtype=torch.float32,
                    ),
                }
            )
        if not self.samples:
            raise ValueError("图片级数据集为空")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, object]:
        return self.samples[index]


def collate_two_pass_images(batch: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """图片级 batch 不扁平化，训练循环按 Tag 微批次显式展开。"""
    return {"samples": list(batch)}


def build_tag_plan(batch: Mapping[str, object]) -> Dict[str, object]:
    """将图片 batch 展开为稳定顺序的 Tag 计划，但不复制评分监督。"""
    samples = batch.get("samples")
    if not isinstance(samples, list) or not samples:
        raise TypeError("图片级 collate 必须返回非空 samples 列表")

    image_names: List[str] = []
    image_keys: List[str] = []
    gt_scores: List[Tensor] = []
    gt_total_scores: List[Tensor] = []
    dimensions: List[str] = []
    tags: List[str] = []
    prompts: List[str] = []
    target_texts: List[str] = []
    has_defects: List[float] = []
    image_indices: List[int] = []

    for image_index, sample in enumerate(samples):
        if not isinstance(sample, Mapping):
            raise TypeError("samples 中每一项必须是 Mapping")
        image_name = sample.get("image_name")
        image_key = sample.get("image_key")
        tag_rows = sample.get("tag_rows")
        sample_scores = sample.get("gt_scores")
        sample_total = sample.get("gt_total_score")
        if (
            not isinstance(image_name, str)
            or not isinstance(image_key, str)
            or not isinstance(tag_rows, list)
            or not torch.is_tensor(sample_scores)
            or not torch.is_tensor(sample_total)
        ):
            raise TypeError("图片样本字段类型不符合 TwoPassImageDataset 输出")
        image_names.append(image_name)
        image_keys.append(image_key)
        gt_scores.append(sample_scores)
        gt_total_scores.append(sample_total)
        for tag_row in tag_rows:
            if not isinstance(tag_row, Mapping):
                raise TypeError("tag_rows 中每一项必须是 Mapping")
            dimensions.append(str(tag_row["dimension"]))
            tags.append(str(tag_row["tag"]))
            prompts.append(str(tag_row["prompt"]))
            target_texts.append(str(tag_row["target_text"]))
            has_defects.append(float(tag_row["has_defect"]))
            image_indices.append(image_index)

    return {
        "image_names": image_names,
        "image_keys": image_keys,
        "gt_scores": torch.stack(gt_scores),  # [B_img, 5]
        "gt_total_scores": torch.stack(gt_total_scores),  # [B_img]
        "dimensions": dimensions,
        "tags": tags,
        "prompts": prompts,
        "target_texts": target_texts,
        "has_defects": torch.tensor(has_defects, dtype=torch.float32),  # [T]
        "image_indices": torch.tensor(image_indices, dtype=torch.long),  # [T]
    }


def prepare_image_evidence(
    plan: Mapping[str, object],
    pass1_records: Mapping[str, GroundingRecord],
    teacher_cache: Mapping[str, Mapping[str, Tensor]],
    device: torch.device,
    model=None,
) -> Dict[str, object]:
    """按图片读取一次完整 F4 网格、图节点和 Pass 1 文字摘要。"""
    image_names = plan.get("image_names")
    image_keys = plan.get("image_keys")
    if not isinstance(image_names, list) or not isinstance(image_keys, list):
        raise TypeError("tag plan 缺少图片名称或图片键列表")
    pass1_texts = []
    for image_key in image_keys:
        record = pass1_records.get(str(image_key))
        if record is None:
            raise KeyError(f"Pass 1 缓存缺少图片 {image_key}")
        pass1_texts.append(record.text)
    if hasattr(model, "prepare_sgin_evidence"):
        return {"pass1_texts": pass1_texts,
                'tag_dimensions': plan['dimensions'],
                **model.prepare_sgin_evidence(image_names, device)}
    f4, graph_nodes, sgin_scores = gather_grounded_two_pass_batch(
        teacher_cache,
        image_names,
        device=device,
        dtype=torch.float32,
    )
    return {
        "pass1_texts": pass1_texts,
        "f4": f4,  # [B_img, 2048, 7, 7]
        "graph_nodes": graph_nodes,  # [B_img, 6, 512]
        "sgin_scores": sgin_scores,  # [B_img, 5]
    }


def prepare_tag_microbatch(
    plan: Mapping[str, object],
    evidence: Mapping[str, object],
    start: int,
    stop: int,
    device: torch.device,
    tag_pos_weights: Optional[Mapping[str, float]],
    train: bool,
) -> Dict[str, object]:
    """从图片级证据取出一个 Tag 微批次，保持 Tag→图片索引关系。"""
    dimensions = plan["dimensions"]
    tags = plan["tags"]
    prompts = plan["prompts"]
    target_texts = plan["target_texts"]
    image_indices = plan["image_indices"]
    has_defects = plan["has_defects"]
    if not all(
        isinstance(value, list)
        for value in (dimensions, tags, prompts, target_texts)
    ) or not torch.is_tensor(image_indices) or not torch.is_tensor(has_defects):
        raise TypeError("tag plan 结构不完整")
    if not (0 <= start < stop <= len(tags)):
        raise ValueError(f"无效 Tag 微批次范围 [{start}, {stop})")

    local_indices = image_indices[start:stop].to(device=device, dtype=torch.long)
    pass1_texts = evidence["pass1_texts"]
    if not isinstance(pass1_texts, list):
        raise TypeError("图片证据缺少 Pass 1 文本摘要")
    f4 = evidence["f4"]
    graph_nodes = evidence["graph_nodes"]
    sgin_scores = evidence["sgin_scores"]
    if not all(torch.is_tensor(value) for value in (f4, graph_nodes, sgin_scores)):
        raise TypeError("图片证据张量不完整")

    local_tags = [str(tag) for tag in tags[start:stop]]
    local_dimensions = [str(dimension) for dimension in dimensions[start:stop]]
    local_prompts = [str(prompt) for prompt in prompts[start:stop]]
    tag_queries = [
        (
            f"当前 Tag 查询：维度={dimension}；标签={tag}。"
            "请直接从完整空间 Patch 网格与 SGIN 语义图证据中选择相关证据进行核验。"
        )
        for dimension, tag in zip(local_dimensions, local_tags)
    ]
    prepared: Dict[str, object] = {
        "T1_text": [str(pass1_texts[int(index)]) for index in local_indices.tolist()],
        "tag_query": tag_queries,
        "secondary_prompt": local_prompts,
        "sgin_f4": f4.index_select(0, local_indices),  # [B_tag, 2048, 7, 7]
        "graph_nodes": graph_nodes.index_select(0, local_indices),  # [B_tag, 6, 512]
        "sgin_scores": sgin_scores.index_select(0, local_indices),  # [B_tag, 5]
        "tags": local_tags,
        "image_indices": local_indices,
    }
    if train:
        prepared["target_text"] = [str(text) for text in target_texts[start:stop]]
        prepared["has_defect"] = has_defects[start:stop].to(device=device)
        if tag_pos_weights is None:
            raise ValueError("训练阶段必须提供 tag_pos_weights")
        missing_tags = [tag for tag in local_tags if tag not in tag_pos_weights]
        if missing_tags:
            raise KeyError(f"Tag 缺少 pos_weight，前几个: {missing_tags[:5]}")
        prepared["tag_pos_weight"] = torch.tensor(
            [tag_pos_weights[tag] for tag in local_tags],
            dtype=torch.float32,
            device=device,
        )
    return prepared


def forward_grounded_two_pass(
    model: GroundedTwoPassCollaborativeFramework,
    prepared: Mapping[str, object],
    train: bool,
    generate_text: bool = False,
    max_new_tokens: int = 128,
):
    """调用主模型，确保训练和验证均使用完整 F4 Patch MIL 路径。"""
    return model.forward_pass2(
        T1_text=prepared["T1_text"],  # type: ignore[arg-type]
        tag_query=prepared["tag_query"],  # type: ignore[arg-type]
        sgin_f4=prepared["sgin_f4"],  # type: ignore[arg-type]
        graph_nodes=prepared["graph_nodes"],  # type: ignore[arg-type]
        sgin_scores=prepared["sgin_scores"],  # type: ignore[arg-type]
        secondary_prompt=prepared["secondary_prompt"],  # type: ignore[arg-type]
        target_text=prepared.get("target_text") if train else None,  # type: ignore[arg-type]
        has_defect=prepared.get("has_defect") if train else None,  # type: ignore[arg-type]
        tag_pos_weight=prepared.get("tag_pos_weight") if train else None,  # type: ignore[arg-type]
        generate_text=generate_text,
        max_new_tokens=max_new_tokens,
        generation_kwargs={"do_sample": False, "use_cache": True},
    )


@dataclass(frozen=True)
class RngState:
    """用于 score-gradient replay 的随机状态快照。"""

    cpu_state: Tensor
    cuda_state: Optional[Tensor]


def capture_rng_state(device: torch.device) -> RngState:
    """捕获 Tag 前向前的 RNG，重算时保证 LoRA dropout 使用相同掩码。"""
    cuda_state = (
        torch.cuda.get_rng_state(device=device)
        if device.type == "cuda"
        else None
    )
    return RngState(cpu_state=torch.get_rng_state(), cuda_state=cuda_state)


def restore_rng_state(state: RngState, device: torch.device) -> None:
    """恢复 RNG 状态以精确重算 Tag 特征。"""
    torch.set_rng_state(state.cpu_state)
    if device.type == "cuda":
        if state.cuda_state is None:
            raise RuntimeError("CUDA replay 缺少 CUDA RNG state")
        torch.cuda.set_rng_state(state.cuda_state, device=device)


@dataclass(frozen=True)
class ReplaySlice:
    """一个 Tag 微批次的范围和首次前向 RNG 状态。"""

    start: int
    stop: int
    rng_state: RngState


def _safe_correlation(left: np.ndarray, right: np.ndarray, rank: bool) -> float:
    """无额外 SciPy 依赖的 Pearson / Spearman。"""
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
    """计算一个图片级标量回归目标的指标。"""
    errors = predictions - targets
    return {
        f"{prefix}_MAE": float(np.mean(np.abs(errors))),
        f"{prefix}_RMSE": float(np.sqrt(np.mean(np.square(errors)))),
        f"{prefix}_SROCC": _safe_correlation(predictions, targets, rank=True),
        f"{prefix}_PLCC": _safe_correlation(predictions, targets, rank=False),
    }


def calculate_validation_metrics(
    pred_scores: np.ndarray,
    gt_scores: np.ndarray,
    pred_totals: np.ndarray,
    gt_totals: np.ndarray,
    tag_logits: np.ndarray,
    tag_targets: np.ndarray,
    tag_names: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """报告图片级评分指标和 Tag 行级二分类指标。"""
    if pred_scores.shape != gt_scores.shape or pred_scores.ndim != 2:
        raise ValueError("图片级 pred_scores 与 gt_scores 必须是相同的 [N, 5]")
    metrics: Dict[str, float] = {}
    for index, attribute_name in enumerate(ATTRIBUTE_COLUMNS):
        metrics.update(
            _regression_metrics(
                pred_scores[:, index],
                gt_scores[:, index],
                prefix=f"Val_Image_Attr_{attribute_name}",
            )
        )
        rounded = np.rint(pred_scores[:, index]).clip(1, 5)
        prefix = f"Val_Image_Attr_{attribute_name}"
        truth = gt_scores[:, index].round()
        metrics[f"{prefix}_QWK"] = (float(cohen_kappa_score(
            truth, rounded, labels=[1, 2, 3, 4, 5], weights="quadratic",
        )) if len(np.unique(np.concatenate([truth, rounded]))) > 1 else float('nan'))
        metrics[f"{prefix}_ACC"] = float((np.abs(pred_scores[:, index] - gt_scores[:, index]) <= .5).mean())
    metrics.update(
        _regression_metrics(pred_totals, gt_totals, prefix="Val_Image_Total")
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
    metrics["Val_Images"] = float(len(pred_totals))
    metrics["Val_TagRows"] = float(len(tag_logits))
    if tag_names is not None:
        if len(tag_names) != len(tag_targets):
            raise ValueError("tag_names and tag_targets must align")
        names = np.asarray(tag_names)
        per_tag = {"F1": [], "AP": [], "AUROC": []}
        for name in sorted(set(tag_names)):
            mask = names == name
            y, p = tag_targets[mask], probabilities[mask]
            values = {"F1": float(f1_score(y, p >= .5, zero_division=0)),
                      "AP": float(average_precision_score(y, p)) if np.any(y == 1) else float("nan"),
                      "AUROC": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")}
            for metric, value in values.items():
                metrics[f"Val_Tag/{name}/{metric}"] = value
                if math.isfinite(value):
                    per_tag[metric].append(value)
            metrics[f"Val_Tag/{name}/support"] = float(mask.sum())
        for metric, values in per_tag.items():
            metrics[f"Val_Tag_Macro_{metric}"] = float(np.mean(values)) if values else float("nan")
    return metrics


def character_rouge_l(prediction: str, reference: str) -> float:
    """Chinese character LCS F1, with an explicit, reproducible tokenization."""
    pred, ref = "".join(prediction.split()), "".join(reference.split())
    if not pred or not ref:
        return float(pred == ref)
    previous = [0] * (len(ref) + 1)
    for char in pred:
        current = [0]
        for j, other in enumerate(ref):
            current.append(previous[j] + 1 if char == other else max(previous[j + 1], current[-1]))
        previous = current
    return 2.0 * previous[-1] / (len(pred) + len(ref))


class QwenPass2TextBatchBuilder:
    """
    用 Qwen chat template 构造无泄漏 labels。

    评分表征仅池化 user prompt 与 assistant header，绝不读取 target_text token。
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
            "初步视觉候选证据（Pass 1）：\n"
            f"{pass1_text}\n\n"
            "当前单缺陷诊断任务（Pass 2）：\n"
            f"{prompt}\n\n"
            "专家软提示已融合候选区域的局部视觉特征与 SGIN 语义图证据。"
            "请仅根据可见证据给出准确、简洁的最终诊断。"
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
        if len(pass1_texts) != len(prompts):
            raise ValueError("pass1_texts 与 prompts 数量必须一致")
        if target_texts is not None and len(target_texts) != len(pass1_texts):
            raise ValueError("target_texts 与 pass1_texts 数量必须一致")

        encoded_rows: List[List[int]] = []
        label_rows: List[Optional[List[int]]] = []
        score_masks: List[List[int]] = []
        for index, (pass1_text, prompt) in enumerate(zip(pass1_texts, prompts)):
            target_text = target_texts[index] if target_texts is not None else None
            token_ids, labels, score_mask = self._chat_text(
                pass1_text=pass1_text,
                prompt=prompt,
                target_text=target_text,
            )
            encoded_rows.append(token_ids)
            label_rows.append(labels)
            score_masks.append(score_mask)

        maximum = max(len(row) for row in encoded_rows)
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id
        if pad_token_id is None:
            raise ValueError("Qwen tokenizer 必须定义 pad_token_id 或 eos_token_id")

        batch_size = len(encoded_rows)
        input_ids = torch.full((batch_size, maximum), int(pad_token_id), dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        score_attention_mask = torch.zeros_like(input_ids)
        labels_tensor = (
            torch.full((batch_size, maximum), -100, dtype=torch.long)
            if target_texts is not None
            else None
        )
        left_padding = self.tokenizer.padding_side == "left"
        for row_index, token_ids in enumerate(encoded_rows):
            start = maximum - len(token_ids) if left_padding else 0
            stop = start + len(token_ids)
            input_ids[row_index, start:stop] = torch.tensor(token_ids, dtype=torch.long)
            attention_mask[row_index, start:stop] = 1
            score_attention_mask[row_index, start:stop] = torch.tensor(
                score_masks[row_index],
                dtype=torch.long,
            )
            if labels_tensor is not None:
                row_labels = label_rows[row_index]
                if row_labels is None:
                    raise RuntimeError("监督训练缺少 labels")
                labels_tensor[row_index, start:stop] = torch.tensor(
                    row_labels,
                    dtype=torch.long,
                )
        result: Dict[str, Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "score_attention_mask": score_attention_mask,
        }
        if labels_tensor is not None:
            result["labels"] = labels_tensor
        return result


def load_live_sgin(args):
    from SGIN.models.sgin_network import SGINet
    model = SGINet(pretrained=False)
    if getattr(args, 'visual_warmup_checkpoint', None):
        from visual_to_qwen import load_sgin_parent
        load_sgin_parent(model, args.visual_warmup_checkpoint)
        print('[SGIN] Selected visual warmup epoch4, including original score heads: '
              + args.visual_warmup_checkpoint, flush=True)
        return model
    if args.sgin_init == "checkpoint":
        if not os.path.isfile(args.sgin_checkpoint):
            raise FileNotFoundError(f"完整 SGIN checkpoint 不存在: {args.sgin_checkpoint}")
        matches = re.findall(r"fold(\d+?)(?=(?:20\d{6})|[^0-9]|$)",
                             os.path.basename(args.sgin_checkpoint), flags=re.IGNORECASE)
        if len(matches) != 1 or int(matches[0]) != args.fold:
            raise ValueError("SGIN checkpoint 的 Fold 必须与当前训练 Fold 一致")
        state = torch.load(args.sgin_checkpoint, map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=True)
        print(f"[SGIN] 恢复完整评分模型（含原属性头和总分头）: {args.sgin_checkpoint}")
    else:
        from train_fusion import load_sketchsiam_backbone
        load_sketchsiam_backbone(model, args.ssl_backbone)
        print("[SGIN] SketchSiam epoch100 骨干初始化；图网络和评分头需从头训练")
    return model


def prepare_model(
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[GroundedTwoPassCollaborativeFramework, AutoProcessor]:
    """加载 Qwen、配置文本 LoRA，并组装空间 Grounded 主模型。"""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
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

    framework_class = GroundedTwoPassCollaborativeFramework
    sgin_options = {}
    if args.scoring_model == "sgin":
        from sgin_qwen_framework import SGINQwenCollaborativeFramework
        framework_class = SGINQwenCollaborativeFramework
        sgin_options = dict(sgin_model=load_live_sgin(args), image_dir=args.img_dir,
                            language_feedback=not args.disable_language_feedback,
                            feedback_strength=args.sgin_feedback_strength,
                            baseline_loss_weight=args.sgin_base_loss_weight,
                            interaction_mode=args.interaction_mode,
                            qformer_hidden_dim=args.qformer_hidden_dim,
                            qformer_layers=args.qformer_layers, qformer_heads=args.qformer_heads,
                            qformer_cross_attention_freq=args.qformer_cross_attention_freq,
                            qformer_dropout=args.qformer_dropout,
                            visual_bridge=not args.disable_visual_bridge,
                            sgin_attr_weight=args.sgin_attr_weight,
                            sgin_total_weight=args.sgin_total_weight,
                            sgin_label_smoothing=args.sgin_label_smoothing,
                            sgin_train_augmentation=getattr(args, 'sgin_train_augmentation', 'none'),
                            freeze_sgin=getattr(args, 'freeze_sgin', False),
                            sgin_frozen_eval=getattr(args, 'sgin_frozen_eval', False),
                            freeze_sgin_backbone=getattr(args, 'freeze_sgin_backbone', False))
        sgin_options.update(attribute_gated_feedback=getattr(args, 'attribute_gated_feedback', False),
                            sgin_graph_only=getattr(args, 'sgin_graph_only', False), variant_seed=args.seed)
    framework = framework_class(
        **sgin_options,
        vlm_model=base_model,
        tokenizer=processor.tokenizer,
        d_sgin=args.d_sgin,
        d_vl=d_vl,
        d_f4=args.d_f4,
        num_prefix_tokens=args.num_prefix_tokens,
        mil_attention_dim=args.mil_attention_dim,
        adapter_hidden_dim=args.adapter_hidden_dim,
        lambda_score=args.lambda_score,
        lambda_total=args.lambda_total,
        lambda_tag=args.lambda_tag,
        lambda_semantic_tag=getattr(args, 'lambda_semantic_tag', 0.0),
        semantic_defect_seed=args.seed,
        lambda_text=getattr(args, 'lambda_text', 1.0),
        lambda_kd=args.lambda_kd,
        lambda_align=args.lambda_align,
        patch_context=args.patch_context,
        tag_aggregator=args.tag_aggregator,
        set_hidden_dim=args.set_hidden_dim,
        set_num_heads=args.set_num_heads,
        set_num_inds=args.set_num_inds,
        pass2_text_batch_builder=QwenPass2TextBatchBuilder(processor),
    )
    if getattr(args, 'visual_warmup_checkpoint', None) and not getattr(args, 'resume_checkpoint', None):
        from visual_to_qwen import transfer_visual
        framework.visual_ablation = getattr(args, 'visual_ablation', None)
        framework.visual_loss_ablation = getattr(args, 'visual_loss_ablation', None)
        transfer_visual(framework, args.visual_warmup_checkpoint, processor.tokenizer)
    framework = framework.to(device)
    frozen_visual_parameters = 0
    for name, parameter in framework.vlm_model.named_parameters():
        if "visual" in name:
            parameter.requires_grad = False
            frozen_visual_parameters += parameter.numel()
    print(
        f"[Model] Qwen hidden={d_vl}, LoRA r={args.lora_rank}, "
        f"冻结视觉参数={frozen_visual_parameters:,}"
    )
    print(f"[ScoreSource] {getattr(framework, 'score_source', 'Qwen hidden -> legacy score heads')}")
    return framework, processor


def _add_weighted_components(
    accumulator: Dict[str, float],
    components: Mapping[str, Tensor],
    weight: float,
) -> None:
    """将 Tag 微批次均值按样本数权重累积为图片 batch 均值。"""
    for name, value in components.items():
        accumulator[name] += float(value.detach().float().item()) * weight


def train_epoch(
    model: GroundedTwoPassCollaborativeFramework,
    dataloader: DataLoader,
    pass1_records: Mapping[str, GroundingRecord],
    teacher_cache: Mapping[str, Mapping[str, Tensor]],
    optimizer: AdamW,
    scheduler,
    device: torch.device,
    epoch: int,
    max_train_steps: int,
    tag_micro_batch_size: int,
    tag_pos_weights: Mapping[str, float],
    score_gradient_mode: str,
    step_offset: int,
    step_log_fn: Optional[Callable[[Dict[str, float], int], None]] = None,
    verify_replay: bool = False,
    gradient_accumulation_steps: int = 1,
) -> Tuple[Dict[str, float], int]:
    """
    训练一个 epoch。

    ``replay`` 模式先对 Tag 文本/分类损失反向传播，再从聚合后的图片级评分损失获取
    dL/d(Tag feature)，以相同 RNG 重算 Tag 微批次并回传该梯度。这样在显存只保留
    一个 Qwen 微批次图的前提下，图片级评分仍可端到端训练 Dense Patch MIL、
    Soft Prompt 与 Qwen。
    """
    if gradient_accumulation_steps <= 0:
        raise ValueError('gradient_accumulation_steps must be positive')
    if tag_micro_batch_size <= 0:
        raise ValueError("tag_micro_batch_size 必须为正整数")
    if score_gradient_mode not in {"replay", "detached"}:
        raise ValueError("score_gradient_mode 必须是 replay 或 detached")

    model.train()
    running_losses: Dict[str, float] = defaultdict(float)
    completed_steps = 0
    completed_micro_batches = 0
    images_seen = 0
    autocast_enabled = device.type == "cuda"
    micro_batches = min(len(dataloader), max_train_steps) if max_train_steps > 0 else len(dataloader)
    progress = tqdm(total=micro_batches, desc=f"Train epoch {epoch}", leave=False)
    for batches in accumulation_groups(dataloader, gradient_accumulation_steps, max_train_steps):
        optimizer.zero_grad(set_to_none=True)
        group_images = sum(len(batch['samples']) for batch in batches)
        group_losses: Dict[str, float] = defaultdict(float)
        for batch in batches:
            image_count = len(batch['samples'])
            # Normalize by actual images, including an incomplete final group.
            accumulation_weight = image_count / group_images
            plan = build_tag_plan(batch)
            evidence = prepare_image_evidence(
                plan=plan,
                pass1_records=pass1_records,
                teacher_cache=teacher_cache,
                device=device,
                model=model,
            )
            tags = plan["tags"]
            image_indices = plan["image_indices"]
            gt_scores = plan["gt_scores"]
            gt_total_scores = plan["gt_total_scores"]
            if (
                not isinstance(tags, list)
                or not torch.is_tensor(image_indices)
                or not torch.is_tensor(gt_scores)
                or not torch.is_tensor(gt_total_scores)
            ):
                raise TypeError("tag plan 缺少训练所需字段")
            total_tags = len(tags)
            if total_tags == 0:
                raise RuntimeError("当前图片 batch 没有 Tag")

            tag_features: List[Tensor] = []
            replay_slices: List[ReplaySlice] = []
            batch_components: Dict[str, float] = defaultdict(float)
            tag_loss_value = 0.0
            for start in range(0, total_tags, tag_micro_batch_size):
                stop = min(start + tag_micro_batch_size, total_tags)
                if score_gradient_mode == "replay":
                    replay_slices.append(
                        ReplaySlice(start, stop, capture_rng_state(device))
                    )
                prepared = prepare_tag_microbatch(
                    plan=plan,
                    evidence=evidence,
                    start=start,
                    stop=stop,
                    device=device,
                    tag_pos_weights=tag_pos_weights,
                    train=True,
                )
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=autocast_enabled,
                ):
                    output = forward_grounded_two_pass(
                        model,
                        prepared,
                        train=True,
                    )
                    if output.loss is None:
                        raise RuntimeError("Tag 微批次没有返回语言/分类损失")
                    micro_weight = (stop - start) / total_tags
                    weighted_tag_loss = output.loss * micro_weight
                if not torch.isfinite(weighted_tag_loss):
                    raise FloatingPointError(f"Non-finite tag loss: {output.loss_components}")
                (weighted_tag_loss * accumulation_weight).backward()
                tag_features.append(output.tag_feature.detach())
                tag_loss_value += float(weighted_tag_loss.detach().float().item())
                _add_weighted_components(
                    batch_components,
                    output.loss_components,
                    micro_weight,
                )

            feature_bank = torch.cat(tag_features, dim=0).detach().requires_grad_(True)
            # [T, D_vl]，只在图片级 loss 图中保留轻量 Tag 表征。
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=autocast_enabled,
            ):
                image_loss, image_components, _, _, _ = model.compute_image_score_loss(
                    tag_features=feature_bank,
                    image_indices=image_indices.to(device=device),
                    num_images=len(plan["image_names"]),  # type: ignore[arg-type]
                    gt_scores=gt_scores.to(device=device),
                    gt_total_scores=gt_total_scores.to(device=device),
                    teacher_scores=evidence["sgin_scores"],  # type: ignore[arg-type]
                    score_evidence=evidence,
                )
            if not torch.isfinite(image_loss):
                raise FloatingPointError(f"Non-finite image loss: {image_components}")
            (image_loss * accumulation_weight).backward()
            post_image_rng_state = capture_rng_state(device)
            feature_gradients = feature_bank.grad
            if feature_gradients is None:
                raise RuntimeError("图片级评分损失没有产生 Tag feature 梯度")

            if score_gradient_mode == "replay":
                for replay_slice in replay_slices:
                    restore_rng_state(replay_slice.rng_state, device)
                    # Exact replay requires identical padding, sequence length and
                    # dropout consumption. Keep the training sequence and labels;
                    # only the feature VJP is backpropagated on this second pass.
                    prepared = prepare_tag_microbatch(
                        plan=plan,
                        evidence=evidence,
                        start=replay_slice.start,
                        stop=replay_slice.stop,
                        device=device,
                        tag_pos_weights=tag_pos_weights,
                        train=True,
                    )
                    with torch.autocast(
                        device_type=device.type,
                        dtype=torch.bfloat16,
                        enabled=autocast_enabled,
                    ):
                        replay_output = forward_grounded_two_pass(
                            model,
                            prepared,
                            train=True,
                        )
                        if verify_replay and not torch.allclose(
                            replay_output.tag_feature.detach().float(),
                            feature_bank[replay_slice.start:replay_slice.stop].detach().float(),
                            atol=1e-5, rtol=1e-4,
                        ):
                            raise RuntimeError("Replay features differ; cannot propagate an exact score gradient")
                        feature_gradient = feature_gradients[
                            replay_slice.start : replay_slice.stop
                        ].to(dtype=replay_output.tag_feature.dtype)
                        replay_objective = torch.sum(
                            replay_output.tag_feature * feature_gradient
                        )
                    replay_objective.backward()
                restore_rng_state(post_image_rng_state, device)

            total_loss_value = tag_loss_value + float(image_loss.detach().float().item())
            components = {"loss_total": total_loss_value, "loss_tag_stage": tag_loss_value,
                          **batch_components,
                          **{name: float(value.detach().float().item())
                             for name, value in image_components.items()}}
            for name, value in components.items():
                running_losses[name] += value * image_count
                group_losses[name] += value * accumulation_weight
            completed_micro_batches += 1
            images_seen += image_count
            progress.update(1)
            progress.set_postfix(loss=f"{total_loss_value:.4f}",
                                 lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                                 updates=completed_steps, tags=total_tags)

        partial_freeze_metrics = (backbone_gradient_metrics(model)
                                 if getattr(model, 'freeze_sgin_backbone', False) else {})
        if getattr(model, 'sgin_graph_only', False):
            from followup_variants import graph_only_gradient_metrics
            partial_freeze_metrics.update(graph_only_gradient_metrics(model))
        if getattr(model, 'attribute_gated_feedback', False):
            gradients = [p.grad for p in model.feedback.attribute_gate.parameters() if p.grad is not None]
            if len(gradients) != 4:
                raise RuntimeError('属性门控未收到完整梯度')
            partial_freeze_metrics['attribute_gate_gradient_tensors'] = float(len(gradients))
            partial_freeze_metrics['attribute_gate_gradient_norm'] = float(
                sum(g.detach().float().square().sum() for g in gradients).sqrt())
        semantic_head = getattr(model, 'semantic_defect_head', None)
        if semantic_head is not None:
            gradients = [p.grad for p in semantic_head.parameters() if p.grad is not None]
            if len(gradients) != 4:
                raise RuntimeError('语义缺陷头没有收到完整梯度')
            partial_freeze_metrics['semantic_head_gradient_tensors'] = float(len(gradients))
            partial_freeze_metrics['semantic_head_gradient_norm'] = float(
                sum(g.detach().float().square().sum() for g in gradients).sqrt())
        torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            max_norm=1.0,
            error_if_nonfinite=True,
        )
        used_learning_rates = [group['lr'] for group in optimizer.param_groups]
        optimizer.step()
        scheduler.step()
        completed_steps += 1
        if step_log_fn is not None:
            step_metrics = {"loss": group_losses.pop('loss_total'), **group_losses,
                            "lr": used_learning_rates[0],
                            "lr_bridge": used_learning_rates[0],
                            "optimizer_step": step_offset + completed_steps,
                            "micro_batches": completed_micro_batches,
                            "images_seen": images_seen, "effective_batch_images": group_images}
            if len(optimizer.param_groups) > 1:
                step_metrics['lr_sgin'] = used_learning_rates[1]
            if getattr(model, 'freeze_sgin', False):
                step_metrics['sgin_frozen'] = 1.
                step_metrics['sgin_gradient_tensors'] = float(sum(p.grad is not None for p in model.sgin.parameters()))
            step_metrics.update(partial_freeze_metrics)
            step_log_fn(step_metrics, step_offset + completed_steps)
    progress.close()
    if completed_steps == 0:
        raise RuntimeError("Training DataLoader produced no image batches")
    statistics = {name: value / images_seen for name, value in running_losses.items()}
    statistics.update(optimizer_steps=float(completed_steps),
                      micro_batches=float(completed_micro_batches), images_seen=float(images_seen))
    return statistics, completed_steps


@torch.no_grad()
def evaluate_epoch(
    model: GroundedTwoPassCollaborativeFramework,
    dataloader: DataLoader,
    pass1_records: Mapping[str, GroundingRecord],
    teacher_cache: Mapping[str, Mapping[str, Tensor]],
    device: torch.device,
    tag_micro_batch_size: int,
    max_val_batches: int,
    gen_eval_batches: int,
    max_new_tokens: int,
    prediction_records: Optional[List[Dict]] = None,
    diagnostic_cache: Optional[List[Dict]] = None,
    classification_records: Optional[List[Dict]] = None,
) -> Tuple[Dict[str, float], List[Dict[str, str]]]:
    """评估图片级评分和 Tag 级诊断；生成仅覆盖有限个 Tag 微批次。"""
    if tag_micro_batch_size <= 0:
        raise ValueError("tag_micro_batch_size 必须为正整数")
    was_training = model.training
    model.eval()
    pred_scores, gt_scores = [], []
    pred_totals, gt_totals = [], []
    initial_totals, unconditioned_totals = [], []
    initial_attributes, unconditioned_attributes, ordinal_attributes = [], [], []
    tag_logits, tag_targets = [], []
    semantic_logits = []
    all_tag_names: List[str] = []
    generations: List[Dict[str, str]] = []
    language_image_vectors = []
    generated_microbatches = 0
    autocast_enabled = device.type == "cuda"

    for batch_index, batch in enumerate(tqdm(dataloader, desc="Validation", leave=False)):
        if max_val_batches > 0 and batch_index >= max_val_batches:
            break
        plan = build_tag_plan(batch)
        evidence = prepare_image_evidence(
            plan=plan,
            pass1_records=pass1_records,
            teacher_cache=teacher_cache,
            device=device,
            model=model,
        )
        tags = plan["tags"]
        image_indices = plan["image_indices"]
        has_defects = plan["has_defects"]
        image_keys = plan["image_keys"]
        gt_score_batch = plan["gt_scores"]
        gt_total_batch = plan["gt_total_scores"]
        if (
            not isinstance(tags, list)
            or not torch.is_tensor(image_indices)
            or not torch.is_tensor(has_defects)
            or not isinstance(image_keys, list)
            or not torch.is_tensor(gt_score_batch)
            or not torch.is_tensor(gt_total_batch)
        ):
            raise TypeError("验证 Tag plan 不完整")

        tag_features: List[Tensor] = []
        batch_tag_logits: List[Tensor] = []
        batch_semantic_logits: List[Tensor] = []
        for start in range(0, len(tags), tag_micro_batch_size):
            stop = min(start + tag_micro_batch_size, len(tags))
            prepared = prepare_tag_microbatch(
                plan=plan,
                evidence=evidence,
                start=start,
                stop=stop,
                device=device,
                tag_pos_weights=None,
                train=False,
            )
            should_generate = gen_eval_batches < 0 or generated_microbatches < gen_eval_batches
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=autocast_enabled,
            ):
                output = forward_grounded_two_pass(
                    model,
                    prepared,
                    train=False,
                    generate_text=should_generate,
                    max_new_tokens=max_new_tokens,
                )
            tag_features.append(output.tag_feature)
            batch_tag_logits.append(output.tag_logits)
            if output.semantic_tag_logits is not None:
                batch_semantic_logits.append(output.semantic_tag_logits)
            if should_generate:
                generated_microbatches += 1
                if output.generated_text is not None:
                    local_image_indices = prepared["image_indices"]
                    if not torch.is_tensor(local_image_indices):
                        raise TypeError("prepared batch 缺少 image_indices")
                    for local_index, (tag, generated_text) in enumerate(
                        zip(prepared["tags"], output.generated_text)  # type: ignore[arg-type]
                    ):
                        image_index = int(local_image_indices[local_index].item())
                        generations.append(
                            {
                                "image_key": str(image_keys[image_index]),
                                "tag": str(tag),
                                "generated_text": generated_text,
                            }
                        )

        all_tag_features = torch.cat(tag_features, dim=0)  # [T, D_vl]
        all_tag_names.extend(str(tag) for tag in tags)
        # 聚合头与评分头是 fp32，而 autocast 内的 tag_feature 是 bf16，必须同上下文聚合
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=autocast_enabled,
        ):
            image_features, _ = model.aggregate_tag_features(
                tag_features=all_tag_features,
                image_indices=image_indices.to(device=device),
                num_images=len(image_keys),
                score_evidence=evidence,
            )
            if hasattr(model, 'predict_image_outputs'):
                score_output = model.predict_image_outputs(image_features, score_evidence=evidence)
                score_batch, total_batch = score_output['attributes'], score_output['total']
                ordinal_attributes.append(score_output['ordinal_attributes'].cpu().numpy())
            else:
                score_output = None
                score_batch, total_batch = model.predict_image_scores(image_features, score_evidence=evidence)
        if "initial_total" in evidence:
            initial_totals.append(evidence["initial_total"].float().cpu().numpy())
            unconditioned_totals.append(evidence["base_total"].float().cpu().numpy())
            initial_attributes.append(evidence['initial_attrs'].float().cpu().numpy())
            unconditioned_attributes.append(evidence['base_attrs'].float().cpu().numpy())
        if prediction_records is not None:
            for i, key in enumerate(image_keys):
                record = {'image_key': str(key), 'total_gt': float(gt_total_batch[i]),
                          'total_pred': float(total_batch[i]), 'attributes_gt': gt_score_batch[i].tolist(),
                          'attributes_pred': score_batch[i].float().cpu().tolist()}
                if score_output is not None:
                    record.update(score_source=model.score_source,
                                  attributes_ordinal=score_output['ordinal_attributes'][i].cpu().tolist(),
                                  feedback_norm=float(score_output['feedback_norm'][i]))
                    if 'attribute_gates' in score_output:
                        record['attribute_gates'] = score_output['attribute_gates'][i].cpu().tolist()
                        record['attribute_feedback_active'] = score_output['attribute_feedback_active'][i].cpu().tolist()
                if 'initial_total' in evidence:
                    record.update(initial_sgin_total=float(evidence['initial_total'][i]),
                                  unconditioned_sgin_total=float(evidence['base_total'][i]))
                    hard_base = 1 + (evidence['base_logits'][i].float().clamp(-12., 12.).sigmoid() > .5).sum(-1)
                    record.update(unconditioned_attributes_pred=evidence['base_attrs'][i].float().cpu().tolist(),
                                  unconditioned_attributes_ordinal=hard_base.cpu().tolist(),
                                  feedback_total_delta=float(total_batch[i] - evidence['base_total'][i]))
                    bag = all_tag_features[image_indices.to(all_tag_features.device) == i].float().mean(0)
                    language_image_vectors.append(bag.cpu().numpy())
                prediction_records.append(record)
        if diagnostic_cache is not None:
            for i, key in enumerate(image_keys):
                positions = (image_indices == i).nonzero(as_tuple=False).flatten().tolist()
                diagnostic_cache.append({'image_key': str(key), 'tag_names': [str(tags[j]) for j in positions],
                    'tag_dimensions': [str(plan['dimensions'][j]) for j in positions],
                    'tag_features': all_tag_features[positions].detach().cpu(),
                    'graph_nodes': evidence['score_nodes'][i].detach().float().cpu(),
                    'gt_scores': gt_score_batch[i].tolist(), 'gt_total': float(gt_total_batch[i]),
                    'matched_total': float(total_batch[i]),
                    'matched_ordinal': score_output['ordinal_attributes'][i].cpu().tolist()})
        pred_scores.append(score_batch.float().cpu().numpy())
        pred_totals.append(total_batch.float().cpu().numpy())
        gt_scores.append(gt_score_batch.float().cpu().numpy())
        gt_totals.append(gt_total_batch.float().cpu().numpy())
        tag_logits.append(torch.cat(batch_tag_logits, dim=0).float().cpu().numpy())
        current_semantic = None
        if batch_semantic_logits:
            current_semantic = torch.cat(batch_semantic_logits).float().cpu().numpy()
            if len(current_semantic) != len(tags):
                raise RuntimeError('语义分类预测必须覆盖全部Tag')
            semantic_logits.append(current_semantic)
        if classification_records is not None:
            visual = torch.cat(batch_tag_logits).float().sigmoid().cpu().tolist()
            semantic = None if current_semantic is None else 1 / (1 + np.exp(-np.clip(current_semantic, -80, 80)))
            priors = getattr(model, 'semantic_tag_priors', {})
            for j, tag in enumerate(tags):
                classification_records.append({'image_key': str(image_keys[int(image_indices[j])]),
                    'tag': str(tag), 'has_defect_gt': int(has_defects[j]),
                    'visual_probability': visual[j], 'semantic_probability': None if semantic is None else float(semantic[j]),
                    'train_prior_probability': priors.get(str(tag)), 'threshold': .5})
        tag_targets.append(has_defects.float().cpu().numpy())

    if not pred_scores:
        raise RuntimeError("验证 DataLoader 没有产生任何图片 batch")
    metrics = calculate_validation_metrics(
        pred_scores=np.concatenate(pred_scores, axis=0),
        gt_scores=np.concatenate(gt_scores, axis=0),
        pred_totals=np.concatenate(pred_totals, axis=0),
        gt_totals=np.concatenate(gt_totals, axis=0),
        tag_logits=np.concatenate(tag_logits, axis=0),
        tag_targets=np.concatenate(tag_targets, axis=0),
        tag_names=all_tag_names,
    )
    if semantic_logits:
        targets = np.concatenate(tag_targets)
        semantic = np.concatenate(semantic_logits)
        metrics.update(classification_metrics(semantic, targets, all_tag_names))
        metrics.update({key.replace('Val_Tag', 'Val_Visual_Tag', 1): value
                        for key, value in list(metrics.items()) if key.startswith('Val_Tag')})
        priors = getattr(model, 'semantic_tag_priors', None)
        if priors is not None:
            probabilities = np.asarray([priors[tag] for tag in all_tag_names])
            prior_logits = np.log(probabilities) - np.log1p(-probabilities)
            metrics.update(classification_metrics(prior_logits, targets, all_tag_names, 'Val_TrainPrior_Tag'))
    if getattr(model, 'attribute_gated_feedback', False) and prediction_records:
        gate_values = np.asarray([r['attribute_gates'] for r in prediction_records])
        for i, name in enumerate(['global'] + list(ATTRIBUTE_COLUMNS)):
            metrics['Val_Attribute_Gate/' + name] = float(gate_values[:, i].mean())
    if initial_totals:
        target = np.concatenate(gt_totals)
        for label, predictions in (("Initial", initial_totals), ("Unconditioned", unconditioned_totals)):
            values = np.concatenate(predictions)
            metrics.update(_regression_metrics(values, target, f'Val_SGIN_{label}_Total'))
        for label, predictions in (('Initial', initial_attributes), ('Unconditioned', unconditioned_attributes)):
            values = np.concatenate(predictions)
            truth = np.concatenate(gt_scores)
            for i, attribute in enumerate(ATTRIBUTE_COLUMNS):
                metrics.update(_regression_metrics(values[:, i], truth[:, i],
                                                    f'Val_SGIN_{label}_Attr_{attribute}'))
        metrics["Val_SGIN_RMSE_Improvement"] = (metrics["Val_SGIN_Initial_Total_RMSE"]
                                               - metrics["Val_Image_Total_RMSE"])
    if ordinal_attributes:
        values, truth = np.concatenate(ordinal_attributes), np.concatenate(gt_scores).astype(np.int64)
        for i, attribute in enumerate(ATTRIBUTE_COLUMNS):
            prefix = f'Val_SGIN_Ordinal_Attr_{attribute}'
            metrics[f'{prefix}_ACC'] = float((values[:, i] == truth[:, i]).mean())
            metrics[f'{prefix}_QWK'] = (float(cohen_kappa_score(
                truth[:, i], values[:, i], labels=[1, 2, 3, 4, 5], weights='quadratic'))
                if len(np.unique(np.concatenate([truth[:, i], values[:, i]]))) > 1 else 0.0)
            if not math.isfinite(metrics[f'{prefix}_QWK']):
                metrics[f'{prefix}_QWK'] = 0.0  # Match the original SGIN metric convention.
    else:
        # Explicit qwen_legacy runs use their own rounded attribute predictions.
        metrics[QWK_KEY] = float(np.mean([metrics[f'Val_Image_Attr_{a}_QWK'] for a in ATTRIBUTE_COLUMNS]))
    metrics = with_selection_metrics(metrics)
    references = {(str(sample["image_key"]), str(row["tag"])): str(row["target_text"])
                  for sample in getattr(dataloader.dataset, "samples", [])
                  for row in sample["tag_rows"]}
    text_scores = []
    for record in generations:
        reference = references.get((record["image_key"], record["tag"]))
        if reference is not None:
            record["reference_text"] = reference
            text_scores.append(character_rouge_l(record["generated_text"], reference))
    if text_scores:
        metrics["Val_Text_Char_ROUGE_L_F1"] = float(np.mean(text_scores))
        metrics["Val_Text_Samples"] = float(len(text_scores))
        metrics['Val_Text_Coverage'] = float(len(text_scores) / len(np.concatenate(tag_targets)))
    if prediction_records is not None:
        model.last_feedback_summary = feedback_summary(prediction_records, language_image_vectors)
        metrics.update(model.last_feedback_summary['metrics'])
    model.train(was_training)
    return metrics, generations


def save_checkpoint(
    output_dir: str,
    model: GroundedTwoPassCollaborativeFramework,
    processor: AutoProcessor,
    optimizer: AdamW,
    scheduler,
    epoch: int,
    metrics: Mapping[str, float],
    args: argparse.Namespace,
    *, global_step=None, data_generator=None, schedule_total_steps=None, schedule_warmup_steps=None,
) -> None:
    """保存 LoRA 和完整自定义空间/聚合模块状态。"""
    os.makedirs(output_dir, exist_ok=True)
    model.vlm_model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    custom_state = {
        name: tensor.detach().cpu()
        for name, tensor in model.state_dict().items()
        if not name.startswith("vlm_model.")
    }
    torch.save(
        {
            "architecture": model.architecture,
            "custom_state": custom_state,
            "epoch": epoch,
            "metrics": dict(metrics),
            "args": vars(args),
            "selection": {"rule": SELECTION_RULE, "direction": "maximize",
                          "score": selection_score(metrics)},
        },
        os.path.join(output_dir, "grounded_two_pass_heads.pt"),
    )
    trainer_state = capture_training_state(model, optimizer, scheduler, epoch, global_step,
                                          data_generator, schedule_total_steps, schedule_warmup_steps)
    trainer_state['selection'] = {"rule": SELECTION_RULE, "direction": "maximize",
                                  "score": selection_score(metrics)}
    torch.save(trainer_state, os.path.join(output_dir, "trainer_state.pt"))


def load_checkpoint_for_evaluation(model, checkpoint_dir: str, args, *, allow_semantic_fork=False) -> None:
    """Restore both adapter and custom heads; refuse incompatible architectures."""
    from peft.utils import load_peft_weights, set_peft_model_state_dict

    path = os.path.join(checkpoint_dir, "grounded_two_pass_heads.pt")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    migration = validate_custom_state_migration(model, saved, allow_semantic_fork)
    shape_options = ("fold", "lora_rank", "d_sgin", "d_f4", "mil_attention_dim",
                     "adapter_hidden_dim", "num_prefix_tokens", "patch_context",
                     "tag_aggregator", "set_hidden_dim", "set_num_heads", "set_num_inds")
    if getattr(model, "score_source", None):
        shape_options += ("scoring_model", "disable_language_feedback", "sgin_feedback_strength",
                          "interaction_mode", "qformer_hidden_dim", "qformer_layers", "qformer_heads",
                          "qformer_cross_attention_freq", "qformer_dropout", "disable_visual_bridge", "visual_ablation")
    for key in shape_options:
        if saved.get("args", {}).get(key) != getattr(args, key):
            raise ValueError(f"Evaluation option --{key.replace('_', '-')} differs from checkpoint")
    state = saved["custom_state"]
    model.load_state_dict(state, strict=False)  # Base VLM is restored separately.
    adapter_state = load_peft_weights(checkpoint_dir, device="cpu")
    set_peft_model_state_dict(model.vlm_model, adapter_state)
    if migration is not None:
        model.semantic_model_migration = migration
        print('[SemanticModelMigration] ' + json.dumps(migration), flush=True)


_swanlab_logger = None


def _init_swanlab(args: argparse.Namespace, run_dir: str) -> None:
    """在线初始化失败时停止；每个标量先写本地日志。"""
    global _swanlab_logger
    from swanlab_tracking import SwanLabTracker
    _swanlab_logger = SwanLabTracker(args, run_dir)


def _log_to_swanlab(metrics: Mapping[str, float], step: int, prefix: str) -> None:
    """向已初始化的 SwanLab 写入标量。"""
    if _swanlab_logger is None:
        return
    _swanlab_logger.log(metrics, step=step, prefix=prefix)


def _finish_swanlab() -> None:
    """正常结束 SwanLab 运行。"""
    global _swanlab_logger
    if _swanlab_logger is not None:
        _swanlab_logger.finish()
        _swanlab_logger = None


def _teacher_manifest_path(teacher_cache: str) -> str:
    return teacher_cache + ".manifest.json"


def validate_teacher_provenance(
    teacher_cache: str,
    fold: int,
    allow_unverified: bool,
) -> None:
    """
    防止 Fold k 训练误用 Fold 0 教师。

    manifest 由 sgin_teacher.py 导出。若显式允许未验证缓存，仍会打印明显警告。
    """
    manifest_path = _teacher_manifest_path(teacher_cache)
    if not os.path.isfile(manifest_path):
        if allow_unverified:
            print(f"[Teacher] 警告：未找到 manifest，跳过 Fold 来源校验: {manifest_path}")
            return
        raise FileNotFoundError(
            f"找不到教师 manifest: {manifest_path}。为避免 Fold 教师泄漏，请重新运行 "
            "sgin_teacher.py，或明确传入 --allow-unverified-teacher-cache。"
        )
    with open(manifest_path, "r", encoding="utf-8") as file:
        manifest = json.load(file)
    if not isinstance(manifest, Mapping):
        raise ValueError(f"教师 manifest 格式无效: {manifest_path}")
    checkpoint = str(manifest.get("checkpoint", ""))
    # Legacy checkpoint names concatenate Fold0 and a YYYYMMDD timestamp.
    # Do not accept Fold10 simply because it contains the substring Fold1.
    matches = re.findall(r"fold(\d+?)(?=(?:20\d{6})|[^0-9]|$)", checkpoint, flags=re.IGNORECASE)
    if len(matches) != 1 or int(matches[0]) != fold:
        raise ValueError(
            f"教师缓存可能与训练 Fold 不一致：训练 fold={fold}，"
            f"但 manifest checkpoint={checkpoint!r} 无法唯一匹配该 Fold。"
            "请使用同一 Fold 的 SGIN checkpoint 重新导出缓存，不能仅通过重命名 cache 绕过检查。"
        )


def ensure_dense_patch_cache_coverage(
    image_keys: Iterable[str],
    pass1_records: Mapping[str, GroundingRecord],
    teacher_cache: Mapping[str, Mapping[str, Tensor]],
    d_f4: int = 2048,
    d_sgin: int = 512,
) -> None:
    """在模型加载前检查 Pass 1 文本、完整 F4、图节点和教师 logits 的覆盖。"""
    keys = sorted(set(image_keys))
    missing_pass1 = [key for key in keys if key not in pass1_records]
    missing_teacher = [key for key in keys if key not in teacher_cache]
    invalid_teacher = [
        key
        for key in keys
        if key in teacher_cache
        and not {"F4", "graph_nodes", "attr_logits"}.issubset(teacher_cache[key])
    ]
    if missing_pass1:
        raise KeyError(
            f"Pass 1 缓存缺少 {len(missing_pass1)} 张图，前几个: {missing_pass1[:5]}"
        )
    if missing_teacher:
        raise KeyError(
            f"SGIN 缓存缺少 {len(missing_teacher)} 张图，前几个: {missing_teacher[:5]}"
        )
    if invalid_teacher:
        raise KeyError(
            f"SGIN 缓存有 {len(invalid_teacher)} 张图缺少 F4/graph_nodes/attr_logits，"
            f"前几个: {invalid_teacher[:5]}；请重新运行 sgin_teacher.py"
        )
    expected_shapes = {"F4": (d_f4, 7, 7), "graph_nodes": (6, d_sgin), "attr_logits": (5, 4)}
    for key in keys:
        if not pass1_records[key].text.strip():
            raise ValueError(f"Pass 1 summary is empty for {key}")
        for field, shape in expected_shapes.items():
            value = teacher_cache[key][field]
            if not torch.is_tensor(value) or tuple(value.shape) != shape:
                raise ValueError(f"Teacher cache {key}/{field} must have shape {shape}")
            if not torch.isfinite(value).all():
                raise ValueError(f"Teacher cache {key}/{field} contains non-finite values")


def _export_teacher_cache_if_missing(args: argparse.Namespace) -> None:
    """缓存缺失时显式调用同目录 SGIN 导出脚本。"""
    if os.path.isfile(args.teacher_cache):
        return
    if args.fold != 0 and not args.teacher_checkpoint:
        raise FileNotFoundError(
            f"缺少 Fold {args.fold} 教师缓存: {args.teacher_cache}。"
            "为避免跨 Fold 泄漏，必须通过 --teacher-checkpoint 指定对应 Fold 的 SGIN 权重。"
        )
    command = [
        sys.executable,
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "sgin_teacher.py"),
        "--out",
        args.teacher_cache,
        "--csv",
        args.all_csv,
        "--img-dir",
        args.img_dir,
    ]
    if args.teacher_checkpoint:
        command.extend(["--checkpoint", args.teacher_checkpoint])
    print(f"[Teacher] 缓存不存在，开始导出: {args.teacher_cache}")
    subprocess.run(command, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="训练 SGIN 评分 + Qwen 描述 + 作者 Q-Former 双向交互模型"
    )
    parser.add_argument("--model-id", default=os.environ.get("MODEL_DIR", DEFAULT_MODEL_ID))
    parser.add_argument(
        "--per-defect-csv",
        default=os.environ.get("CSV_PATH", "/workspace/data/csv_data/005sketch_stage1_per_defect_train_002.csv"),
    )
    parser.add_argument("--all-csv", default=os.environ.get("ALL_CSV_PATH", "/workspace/data/csv_data/all.csv"))
    parser.add_argument("--img-dir", default=os.environ.get("IMAGE_DIR", "/workspace/data/unpack_5be0a/alter_sketch1"),
                        help="实时 SGIN 评分分支每张图均读取原图")
    parser.add_argument("--scoring-model", choices=("sgin", "qwen_legacy"), default="sgin",
                        help="默认最终分数由实时 SGIN 原评分头输出；qwen_legacy 仅供历史实验")
    parser.add_argument("--sgin-init", choices=("checkpoint", "sketchsiam"), default="checkpoint")
    parser.add_argument("--sgin-checkpoint", default="/workspace/ckpt/_model_tavar_geye37_nossl_Fold020260308_133317_best_expert.pth",
                        help="checkpoint 初始化时恢复完整 SGIN，包括第一研究点的评分头")
    parser.add_argument("--ssl-backbone", default="/workspace/ckpt/resnet50_sketch_epoch100.pth",
                        help="仅 --sgin-init sketchsiam 时使用；只初始化骨干，评分头从头训练")
    parser.add_argument("--sgin-lr", type=float, default=1e-5)
    parser.add_argument('--sgin-weight-decay', type=float, default=None,
                        help='SGIN 专用 weight decay；None 保持历史实验的共享配置')
    parser.add_argument('--sgin-train-augmentation', choices=('none', 'photometric', 'first_point'), default='none',
                        help='first_point 使用原SGIN水平翻转及亮度/对比度增强；photometric仅后者，验证确定性')
    parser.add_argument('--gradient-accumulation-steps', type=int, default=1,
                        help='累计图片微批次后更新一次；有效图片 batch=物理 batch×累积次数')
    parser.add_argument('--check-training-protocol-only', action='store_true',
                        help='核对数据及有效 batch、更新次数、SGIN 参数后退出，不加载 7B 或训练')
    parser.add_argument("--disable-language-feedback", action="store_true", help="消融：关闭语言到 SGIN 图节点的反馈")
    parser.add_argument("--sgin-feedback-strength", type=float, default=0.1)
    parser.add_argument("--sgin-base-loss-weight", type=float, default=0.2)
    parser.add_argument("--interaction-mode", choices=("qformer", "residual"), default="qformer")
    parser.add_argument("--qformer-hidden-dim", type=int, default=256)
    parser.add_argument("--qformer-layers", type=int, default=12)
    parser.add_argument("--qformer-heads", type=int, default=8)
    parser.add_argument("--qformer-cross-attention-freq", type=int, default=2)
    parser.add_argument("--qformer-dropout", type=float, default=.1)
    parser.add_argument("--disable-visual-bridge", action="store_true", help="Q-Former 消融：关闭 SGIN→Qwen 视觉提示")
    parser.add_argument("--sgin-attr-weight", type=float, default=1., help="与第一研究点一致：五属性序数损失求和")
    parser.add_argument("--sgin-total-weight", type=float, default=.02, help="与第一研究点一致：原始总分 MSE 的系数")
    parser.add_argument("--sgin-label-smoothing", type=float, default=.05)
    parser.add_argument(
        "--pass1-cache",
        default="/workspace/cache/pass1_grounding.json",
    )
    parser.add_argument(
        "--teacher-cache",
        default=None,
        help="默认按 --fold 使用 /workspace/cache/sgin_teacher_fold<fold>.pt",
    )
    parser.add_argument(
        "--teacher-checkpoint",
        default=None,
        help="教师缓存不存在时用于导出的对应 Fold SGIN checkpoint",
    )
    parser.add_argument(
        "--allow-unverified-teacher-cache",
        action="store_true",
        help="允许不存在 manifest 的旧教师缓存；会失去 Fold 泄漏防护",
    )
    parser.add_argument(
        "--output-dir",
        default="/app/trained_models/two_pass_collaborative",
    )
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument('--resume-checkpoint', default=None,
                        help='恢复模型、LoRA、优化器与调度器；epochs 是累计目标轮数')
    parser.add_argument('--visual-warmup-checkpoint', default=None,
                        help='显式迁移视觉epoch4；新的Qwen联合阶段，仅授权一轮')
    parser.add_argument('--visual-ablation', choices=('no_A', 'no_B', 'no_AB'), default=None,
                        help='独立视觉epoch4消融协议；必须与禁用的A/B路径严格对应')
    parser.add_argument('--visual-loss-ablation', choices=('no_text_ce', 'no_tag_bce'), default=None,
                        help='相同视觉epoch4起点，仅移除指定的联合阶段辅助损失')
    parser.add_argument('--archive-each-epoch', action='store_true',
                        help='每轮保留完整模型/LoRA/训练器，额外保存epochN目录')
    parser.add_argument('--check-resume-only', action='store_true',
                        help='只核对续训配置和数据，不加载 Qwen、不训练')
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="每个 optimizer step 的图片数；不是 Tag 行数",
    )
    parser.add_argument(
        "--tag-micro-batch-size",
        type=int,
        default=4,
        help="每次 Qwen 前向处理的 Tag 行数；每图前向次数约为 2*ceil(25/该值)",
    )
    parser.add_argument(
        "--score-gradient-mode",
        choices=("replay", "detached"),
        default="replay",
        help="replay 端到端回传图片级评分梯度；detached 是省时但不回传的消融模式",
    )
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
    parser.add_argument("--d-f4", type=int, default=2048)
    parser.add_argument("--mil-attention-dim", type=int, default=256)
    parser.add_argument("--adapter-hidden-dim", type=int, default=1024)
    parser.add_argument("--num-prefix-tokens", type=int, default=8)
    parser.add_argument("--patch-context", choices=("set_transformer", "none"), default="set_transformer")
    parser.add_argument("--tag-aggregator", choices=("set_transformer", "attention"), default="set_transformer")
    parser.add_argument("--set-hidden-dim", type=int, default=256)
    parser.add_argument("--set-num-heads", type=int, default=4)
    parser.add_argument("--set-num-inds", type=int, default=16)
    parser.add_argument("--verify-replay", action="store_true", help="Compare replay features with the first pass")
    parser.add_argument("--check-data-only", action="store_true", help="Validate CSV and folds without loading caches or weights")
    parser.add_argument("--eval-checkpoint", default=None, help="恢复相同架构的完整 checkpoint 并验证，不继续训练")
    parser.add_argument("--lambda-score", type=float, default=1.5, help="历史 Qwen 评分头权重；SGIN 使用 --sgin-attr-weight")
    parser.add_argument("--lambda-total", type=float, default=0.5, help="历史 Qwen 总分头权重；SGIN 使用 --sgin-total-weight")
    parser.add_argument("--lambda-tag", type=float, default=0.3)
    parser.add_argument('--lambda-semantic-tag', type=float, default=0.,
                        help='对答案前Qwen反馈表征施加真实二值缺陷监督；默认关闭')
    parser.add_argument('--fork-semantic-defect', action='store_true',
                        help='显式新增语义头并迁移全部原状态；分类总预算保持不变')
    parser.add_argument('--attribute-gated-feedback', action='store_true', help='按Tag维度路由A桥并门控残差')
    parser.add_argument('--fork-attribute-feedback', action='store_true', help='从原epoch1显式迁移语义头及属性门控')
    parser.add_argument('--sgin-graph-only', action='store_true', help='SGIN内部仅aag图网络可训练')
    parser.add_argument('--fork-sgin-graph-only', action='store_true', help='独立改变SGIN图网络训练范围')
    parser.add_argument("--lambda-text", type=float, default=1.0,
                        help="文本生成 CE 系数；默认1保持历史训练行为")
    parser.add_argument("--fork-text-loss", action="store_true",
                        help="从完整断点另设对照，只允许改变文本损失系数")
    parser.add_argument('--freeze-sgin', action='store_true',
                        help='冻结全部SGIN参数，保留原训练增强/Dropout及固定BN统计')
    parser.add_argument('--fork-freeze-sgin', action='store_true',
                        help='从完整断点分叉，仅改变SGIN参数是否冻结')
    parser.add_argument('--freeze-sgin-backbone', action='store_true',
                        help='仅冻结SGIN的ResNet；图网络、属性模块与原评分头继续训练')
    parser.add_argument('--fork-freeze-sgin-backbone', action='store_true',
                        help='从完整断点独立分叉，仅改变ResNet冻结状态')
    parser.add_argument('--sgin-frozen-eval', action='store_true', help='冻结SGIN并固定其eval模式，其他模块仍训练')
    parser.add_argument('--fork-frozen-eval', action='store_true', help='从父断点分叉冻结SGIN eval对照')
    parser.add_argument('--fork-text-scope', action='store_true', help='只允许确定性的负例文本范围修正数据分叉')
    parser.add_argument('--feedback-counterfactuals', action='store_true', help='仅评估：缓存并错配语言证据，不训练或选模')
    parser.add_argument("--lambda-kd", type=float, default=0.2)
    parser.add_argument("--lambda-align", type=float, default=0.1)
    parser.add_argument("--tag-pos-weight-smoothing", type=float, default=1.0)
    parser.add_argument("--tag-pos-weight-max", type=float, default=10.0)
    parser.add_argument(
        "--max-train-steps",
        type=int,
        default=0,
        help="每个 epoch 最多图片微批次；0 表示完整训练集，累积后优化器步数相应减少",
    )
    parser.add_argument(
        "--max-val-batches",
        type=int,
        default=0,
        help="验证最多图片级 batch；0 表示完整验证集",
    )
    parser.add_argument(
        "--gen-eval-batches",
        type=int,
        default=1,
        help="验证时最多生成多少个 Tag 微批次；0 跳过，-1 全部生成以做完整文本评估",
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--small-n", type=int, default=10)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--no-swanlab", action="store_true")
    parser.add_argument(
        "--swanlab-project",
        default=os.environ.get("SWANLAB_PROJECT", "two_pass_collaborative"),
    )
    parser.add_argument("--swanlab-name", default=None)
    parser.set_defaults(selection_metric=SELECTION_RULE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if (args.visual_ablation or args.visual_loss_ablation) and not args.visual_warmup_checkpoint:
        raise ValueError('visual-ablation requires the common visual epoch4 checkpoint')
    if args.visual_warmup_checkpoint:
        from visual_to_qwen import validate_joint_stage_request
        validate_joint_stage_request(args)
    if args.attribute_gated_feedback and (args.lambda_semantic_tag <= 0 or args.interaction_mode != 'qformer'
                                         or not args.freeze_sgin or args.disable_language_feedback):
        raise ValueError('属性门控方案需要语义监督、完整A桥和冻结SGIN')
    if args.sgin_graph_only and (args.freeze_sgin or args.freeze_sgin_backbone or args.sgin_frozen_eval
                                or args.scoring_model != 'sgin'):
        raise ValueError('图网络独立训练不兼容其他冻结范围')
    for flag in (args.fork_attribute_feedback, args.fork_sgin_graph_only):
        if flag and (not args.resume_checkpoint or args.eval_checkpoint):
            raise ValueError('后续方案需要完整父断点且不能是仅评估模式')
    if not math.isfinite(args.lambda_semantic_tag) or args.lambda_semantic_tag < 0:
        raise ValueError('--lambda-semantic-tag 必须是有限非负数')
    if args.lambda_semantic_tag and args.scoring_model != 'sgin':
        raise ValueError('语义反馈监督仅适用于SGIN最终评分路径')
    if args.fork_semantic_defect and (not args.resume_checkpoint or args.eval_checkpoint
                                    or args.lambda_semantic_tag <= 0 or not args.freeze_sgin):
        raise ValueError('语义分叉需要父完整断点、冻结SGIN并启用语义缺陷损失')
    if args.resume_checkpoint and args.eval_checkpoint:
        raise ValueError('resume-checkpoint 和 eval-checkpoint 不能同时使用')
    if args.check_resume_only and not args.resume_checkpoint:
        raise ValueError('check-resume-only 需要指定 resume-checkpoint')
    if args.fork_text_loss and (not args.resume_checkpoint or args.eval_checkpoint):
        raise ValueError('文本权重分叉必须指定完整 resume-checkpoint')
    if args.fork_freeze_sgin and (not args.resume_checkpoint or not args.freeze_sgin or args.scoring_model != 'sgin'):
        raise ValueError('冻结SGIN分叉需要SGIN模式、完整断点及--freeze-sgin')
    if args.freeze_sgin and args.scoring_model != 'sgin':
        raise ValueError('--freeze-sgin只适用于SGIN评分模式')
    if args.freeze_sgin_backbone and (args.freeze_sgin or args.sgin_frozen_eval or args.scoring_model != 'sgin'):
        raise ValueError('只冻结ResNet需要SGIN模式，不能同时冻结整个SGIN或固定其eval模式')
    if args.fork_freeze_sgin_backbone and (not args.resume_checkpoint or not args.freeze_sgin_backbone or args.eval_checkpoint):
        raise ValueError('只冻结ResNet分叉需要完整父断点及--freeze-sgin-backbone')
    if args.sgin_frozen_eval and not args.freeze_sgin:
        raise ValueError('--sgin-frozen-eval需要--freeze-sgin')
    if args.fork_frozen_eval and (not args.resume_checkpoint or not args.sgin_frozen_eval):
        raise ValueError('固定专家模式分叉需要完整断点和--sgin-frozen-eval')
    if args.fork_text_scope and not args.resume_checkpoint:
        raise ValueError('文本范围修正分叉需要完整父断点')
    if args.feedback_counterfactuals and (not args.eval_checkpoint or args.scoring_model != 'sgin'):
        raise ValueError('语言证据错配仅支持SGIN checkpoint评估')
    if not math.isfinite(args.lambda_text) or args.lambda_text < 0:
        raise ValueError('--lambda-text 必须是有限的非负数')
    if args.teacher_cache is None:
        args.teacher_cache = f"/workspace/cache/sgin_teacher_fold{args.fold}.pt"
    if args.epochs <= 0 or args.batch_size <= 0 or args.tag_micro_batch_size <= 0:
        raise ValueError("--epochs、--batch-size 和 --tag-micro-batch-size 必须为正整数")
    if min(args.num_prefix_tokens, args.d_sgin, args.d_f4) <= 0:
        raise ValueError("模型维度参数必须为正整数")
    if args.max_new_tokens <= 0:
        raise ValueError("--max-new-tokens 必须为正整数")
    if not 0.0 <= args.warmup_ratio < 1.0:
        raise ValueError("--warmup-ratio 必须在 [0, 1) 内")
    if any(
        value < 0.0
        for value in (
            args.lambda_score,
            args.lambda_total,
            args.lambda_tag,
            args.lambda_kd,
            args.lambda_align,
        )
    ):
        raise ValueError("所有 lambda 权重都不可为负数")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[Setup] scoring_model={args.scoring_model}, device={device}, "
        f"fold={args.fold}, seed={args.seed}, score_gradient_mode={args.score_gradient_mode}"
    )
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
    tag_pos_weights, tag_pos_records = calculate_tag_pos_weights(
        train_rows=train_rows,
        smoothing=args.tag_pos_weight_smoothing,
        max_pos_weight=args.tag_pos_weight_max,
    )
    print(
        f"[Split] train images={len(train_keys)}, tag rows={len(train_rows)}; "
        f"val images={len(val_keys)}, tag rows={len(val_rows)}; "
        f"tag weights={len(tag_pos_weights)}"
    )
    if args.check_data_only:
        print("DATA CHECK PASSED (CSV/folds only; model and caches were not checked)")
        return

    if args.scoring_model == "qwen_legacy":
        _export_teacher_cache_if_missing(args)
        validate_teacher_provenance(
            teacher_cache=args.teacher_cache, fold=args.fold,
            allow_unverified=args.allow_unverified_teacher_cache,
        )
    pass1_records = load_grounding_records(
        path=args.pass1_cache,
        normalize_key=normalize_image_key,
        max_regions=1,
    )
    teacher_cache = load_teacher_cache(args.teacher_cache) if args.scoring_model == "qwen_legacy" else {}
    needed_keys = set(train_rows["image_key"]) | set(val_rows["image_key"])
    if args.scoring_model == "qwen_legacy":
        ensure_dense_patch_cache_coverage(
            image_keys=needed_keys, pass1_records=pass1_records,
            teacher_cache=teacher_cache, d_f4=args.d_f4, d_sgin=args.d_sgin,
        )
    else:
        missing = sorted(needed_keys - set(pass1_records))
        if missing:
            raise KeyError(f"Pass 1 缓存缺少图片: {missing[:5]}")
        if not os.path.isdir(args.img_dir):
            raise FileNotFoundError(args.img_dir)
        if args.sgin_lr <= 0 or args.sgin_feedback_strength < 0 or args.sgin_base_loss_weight < 0:
            raise ValueError("SGIN 学习率须为正数，反馈强度及基线损失权重不可为负数")
        if min(args.sgin_attr_weight, args.sgin_total_weight) < 0 or not 0 <= args.sgin_label_smoothing < .5:
            raise ValueError("SGIN 损失权重不可为负，标签平滑须在 [0, .5) 内")
        if args.interaction_mode == 'residual' and args.disable_visual_bridge:
            raise ValueError('--disable-visual-bridge 是 Q-Former 路线的受控消融；请使用 --interaction-mode qformer')
    pass1_text_lengths = [len(pass1_records[key].text) for key in sorted(needed_keys)]
    print(
        f"[Pass1] images={len(pass1_text_lengths)}, "
        f"mean_text_chars={float(np.mean(pass1_text_lengths)):.1f}; "
        "局部证据由 Tag 在完整 F4 7x7 Patch 网格中直接选择"
    )

    train_dataset = TwoPassImageDataset(train_rows, image_targets)
    val_dataset = TwoPassImageDataset(val_rows, image_targets)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker if args.num_workers > 0 else None,
        generator=generator,
        collate_fn=collate_two_pass_images,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker if args.num_workers > 0 else None,
        collate_fn=collate_two_pass_images,
    )

    if args.gradient_accumulation_steps < 1:
        raise ValueError('gradient-accumulation-steps 必须为正整数')
    if args.sgin_weight_decay is not None and args.sgin_weight_decay < 0:
        raise ValueError('sgin-weight-decay 不可为负数')
    batches_per_epoch = optimizer_steps_per_epoch(len(train_loader), args.max_train_steps,
                                                 args.gradient_accumulation_steps)
    if args.visual_warmup_checkpoint:
        from visual_to_qwen import parent_bundle
        parent_bundle(args.visual_warmup_checkpoint, args, train_keys, val_keys)
    if args.check_training_protocol_only:
        print('[ProtocolCheck] ' + json.dumps({'training': False, 'seed': args.seed, 'fold': args.fold,
              'train_images': len(train_dataset), 'val_images': len(val_dataset),
              'image_micro_batch': args.batch_size, 'gradient_accumulation_steps': args.gradient_accumulation_steps,
              'effective_image_batch': args.batch_size * args.gradient_accumulation_steps,
              'optimizer_steps_per_epoch': batches_per_epoch,
              'sgin_lr': args.sgin_lr, 'bridge_lr': args.lr,
              'sgin_weight_decay': args.weight_decay if args.sgin_weight_decay is None else args.sgin_weight_decay,
              'bridge_weight_decay': args.weight_decay,
              'sgin_train_augmentation': args.sgin_train_augmentation,
              'sgin_batchnorm': 'frozen_running_statistics',
              'selection_rule': SELECTION_RULE}, ensure_ascii=False))
        return
    resume = prepare_resume(args.resume_checkpoint, args, train_keys, val_keys, batches_per_epoch) if args.resume_checkpoint else None
    if args.visual_warmup_checkpoint and resume is not None:
        if (not resume['trainer'].get('rng_state')
                or resume['trainer'].get('data_generator_state') is None
                or not resume['trainer'].get('optimizer_parameter_names')):
            raise ValueError('Visual-origin joint continuation requires full RNG/loader/named optimizer state')
    if args.check_resume_only:
        print('[ResumeCheck] ' + json.dumps({'checkpoint': str(resume['checkpoint']),
              'completed_epoch': resume['epoch'], 'next_epoch': resume['epoch'] + 1,
              'target_epoch': args.epochs, 'global_step': resume['global_step'],
              'option_changes': resume['option_changes'],
              'previous_best_score': selection_score(resume['best_metrics']),
              'legacy_rng_missing': 'rng_state' not in resume['trainer'],
              'data_loader_state_saved': resume['trainer'].get('data_generator_state') is not None,
              'optimizer_states': len(resume['trainer']['optimizer']['state']),
              'scheduler_total_steps': resume['scheduler_total_steps'],
              'scheduler_warmup_steps': resume['scheduler_warmup_steps']}))
        return
    model, processor = prepare_model(args, device)
    if args.lambda_semantic_tag:
        model.semantic_tag_priors = prior_probabilities(tag_pos_records)
    if resume is not None:
        load_checkpoint_for_evaluation(model, str(resume['checkpoint']), args,
                                       allow_semantic_fork=args.fork_semantic_defect or args.fork_attribute_feedback)
        if args.visual_warmup_checkpoint:
            from visual_to_qwen import inherit_transfer_report
            model.visual_stage_transfer = inherit_transfer_report(resume['checkpoint'])
    if args.eval_checkpoint:
        load_checkpoint_for_evaluation(model, args.eval_checkpoint, args)
        evaluation_dir = os.path.join(
            args.output_dir, f"eval_fold{args.fold}_{datetime_module.datetime.now():%Y%m%d_%H%M%S}",
        )
        os.makedirs(evaluation_dir, exist_ok=True)
        _init_swanlab(args, evaluation_dir)
        try:
            prediction_records = []
            diagnostic_cache = [] if args.feedback_counterfactuals else None
            metrics, generations = evaluate_epoch(
                model, val_loader, pass1_records, teacher_cache, device,
                args.tag_micro_batch_size, args.max_val_batches,
                args.gen_eval_batches, args.max_new_tokens,
                prediction_records=prediction_records,
                diagnostic_cache=diagnostic_cache,
            )
            with open(os.path.join(evaluation_dir, "evaluation.json"), "w", encoding="utf-8") as handle:
                json.dump({"checkpoint": args.eval_checkpoint, "metrics": metrics,
                           "generations": generations, "scores": prediction_records,
                           "args": vars(args)}, handle, ensure_ascii=False, indent=2)
            _log_to_swanlab(metrics, step=1, prefix='evaluation')
            if args.feedback_counterfactuals:
                from semantic_counterfactuals import run_counterfactuals, save_counterfactuals
                summary, diagnostic_predictions = run_counterfactuals(model, diagnostic_cache, device, args.seed)
                save_counterfactuals(evaluation_dir, summary, diagnostic_predictions, diagnostic_cache)
                for name, values in summary['conditions'].items():
                    _log_to_swanlab(values, step=1, prefix='counterfactual/' + name)
                print('[Counterfactuals] ' + json.dumps(summary['conditions']), flush=True)
            print(f"[Evaluation] RMSE={metrics['Val_Image_Total_RMSE']:.4f}; {evaluation_dir}")
        finally:
            _finish_swanlab()
        return
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    if not trainable_parameters:
        raise RuntimeError("没有可训练参数；请检查 LoRA 与 Grounded Two-Pass 配置")
    parameter_groups = optimizer_parameter_groups(model, args)
    optimizer = AdamW(
        parameter_groups,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    if args.visual_warmup_checkpoint and resume is None:
        from visual_to_qwen import migrate_optimizer
        migrate_optimizer(model, optimizer, args.visual_warmup_checkpoint)
    total_steps = max(1, args.epochs * batches_per_epoch)
    warmup_steps = int(total_steps * args.warmup_ratio)
    if resume is not None:
        total_steps = resume['scheduler_total_steps']
        warmup_steps = resume['scheduler_warmup_steps']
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
    if resume is not None:
        restore_optimizer_scheduler(resume, optimizer, scheduler, model)
        if args.visual_warmup_checkpoint:
            model.visual_stage_transfer['restored_joint_optimizer_states'] = len(optimizer.state)
    print(
        f"[Schedule] type={args.scheduler_type}, optimizer_steps={total_steps}, "
        f"warmup_steps={warmup_steps}, trainable_params="
        f"{sum(parameter.numel() for parameter in trainable_parameters):,}"
    )
    print('[Protocol] ' + json.dumps({'image_micro_batch': args.batch_size,
          'gradient_accumulation_steps': args.gradient_accumulation_steps,
          'effective_image_batch': args.batch_size * args.gradient_accumulation_steps,
          'optimizer_steps_per_epoch': batches_per_epoch,
          'sgin_frozen': args.freeze_sgin,
              'sgin_graph_only': args.sgin_graph_only,
              'attribute_gated_feedback': args.attribute_gated_feedback,
          'sgin_backbone_frozen': args.freeze_sgin_backbone,
          'sgin_frozen_eval': args.sgin_frozen_eval,
          'sgin_trainable_parameters': sum(p.numel() for p in model.sgin.parameters() if p.requires_grad) if args.scoring_model == 'sgin' else None,
          'sgin_batchnorm': 'frozen_running_statistics',
          'sgin_train_augmentation': args.sgin_train_augmentation,
          'optimizer_groups': [{'lr': group['lr'], 'weight_decay': group['weight_decay']}
                               for group in optimizer.param_groups]}, ensure_ascii=False))

    run_dir = os.path.join(
        args.output_dir,
        f"grounded_fold{args.fold}_{datetime_module.datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )
    os.makedirs(run_dir, exist_ok=True)
    if args.visual_warmup_checkpoint:
        with open(os.path.join(run_dir, 'visual_stage_transfer.json'), 'w', encoding='utf-8') as file:
            json.dump(model.visual_stage_transfer, file, ensure_ascii=False, indent=2)
        print('[VisualToQwen] ' + json.dumps(model.visual_stage_transfer, ensure_ascii=False), flush=True)
    with open(os.path.join(run_dir, "run_config.json"), "w", encoding="utf-8") as file:
        json.dump(vars(args), file, ensure_ascii=False, indent=2)
    def sha256_file(path: str) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    with open(os.path.join(run_dir, "split_manifest.json"), "w", encoding="utf-8") as file:
        json.dump({"seed": args.seed, "fold": args.fold, "folds": 5,
                   "all_csv_sha256": sha256_file(args.all_csv),
                   "tag_csv_sha256": sha256_file(args.per_defect_csv),
                    "score_source": getattr(model, "score_source", "qwen_legacy"),
                    "teacher_cache_sha256": sha256_file(args.teacher_cache) if args.scoring_model == "qwen_legacy" else None,
                    "sgin_initialization": ('visual_warmup_epoch4' if args.visual_warmup_checkpoint else args.sgin_init) if args.scoring_model == "sgin" else None,
                    "sgin_initialization_sha256": sha256_file(os.path.join(args.visual_warmup_checkpoint, 'sgin_tag_warmup.pt') if args.visual_warmup_checkpoint else (args.sgin_checkpoint if args.sgin_init == "checkpoint" else args.ssl_backbone)) if args.scoring_model == "sgin" else None,
                   "pass1_cache_sha256": sha256_file(args.pass1_cache),
                   "source_sha256": {name: sha256_file(os.path.join(os.path.dirname(__file__), name))
                                     for name in ("grounded_two_pass_framework.py", "research_modules.py",
                                                  "train_two_pass_grounded.py", "swanlab_tracking.py", "checkpoint_selection.py", "training_resume.py", "training_protocol.py",
                                                  "third_party/set_transformer/modules.py",
                                                   "third_party/set_transformer/models.py",
                                                    "sgin_qwen_framework.py", "SGIN/models/sgin_network.py",
                                                  "query_bridges.py", "visual_to_qwen.py", "visual_ablation_audit.py", "visual_loss_ablation.py", "feedback_diagnostics.py", "text_scope_revision.py", "semantic_counterfactuals.py", "semantic_defect.py", "followup_variants.py", "third_party/lavis_qformer/Qformer.py",
                                                    "third_party/lavis_qformer/UPSTREAM.json")},
                   "train_images": sorted(train_keys), "val_images": sorted(val_keys)},
                  file, ensure_ascii=False, indent=2)
    with open(os.path.join(run_dir, "tag_pos_weights.json"), "w", encoding="utf-8") as file:
        json.dump(tag_pos_records, file, ensure_ascii=False, indent=2)
    if args.lambda_semantic_tag:
        with open(os.path.join(run_dir, 'semantic_defect_protocol.json'), 'w', encoding='utf-8') as file:
            json.dump({'architecture': model.architecture, 'feature': 'answer_free_context_masked_mean',
                       'lambda_visual_tag': args.lambda_tag, 'lambda_semantic_tag': args.lambda_semantic_tag,
                       'lambda_text': args.lambda_text, 'score_source': model.score_source,
                       'training_tag_priors': model.semantic_tag_priors,
                       'model_migration': getattr(model, 'semantic_model_migration', None),
                       'optimizer_migration': getattr(model, 'semantic_optimizer_migration', None),
                       'inherited_best_has_semantic_head': False if args.fork_semantic_defect else None},
                      file, ensure_ascii=False, indent=2)

    _init_swanlab(args, run_dir)
    best_score = -math.inf
    best_epoch_number = None
    metrics_history: List[Dict[str, float]] = []
    global_step = 0
    start_epoch = 1
    try:
        if resume is not None:
            seed_resume_outputs(resume, run_dir, save_models=not args.no_save,
                                archive_each_epoch=args.archive_each_epoch)
            metrics_history = resume['history']
            best_score = selection_score(resume['best_metrics'])
            best_epoch_number = int(resume['best_metrics']['epoch'])
            global_step = resume['global_step']
            start_epoch = resume['epoch'] + 1
            for previous in metrics_history:
                prior_epoch = int(previous['epoch'])
                _log_to_swanlab({key: value for key, value in previous.items() if key.startswith('Val_')},
                                prior_epoch, 'val')
                _log_to_swanlab({key: value for key, value in previous.items()
                                if key != 'epoch' and not key.startswith('Val_')}, prior_epoch, 'train_epoch')
            rng_report = restore_training_randomness(resume, train_loader, args.seed, args.max_train_steps)
            resume_record = {'checkpoint': str(resume['checkpoint']), 'completed_epoch': resume['epoch'],
                             'next_epoch': start_epoch, 'target_epoch': args.epochs, 'global_step': global_step,
                             'restored_optimizer_states': len(optimizer.state),
                             'learning_rates': [group['lr'] for group in optimizer.param_groups],
                             'option_changes': resume['option_changes'],
                             'semantic_optimizer_migration': getattr(model, 'semantic_optimizer_migration', None),
                             'selection_rule': SELECTION_RULE, 'previous_best_score': best_score, **rng_report}
            with open(os.path.join(run_dir, 'resume_manifest.json'), 'w', encoding='utf-8') as file:
                json.dump(resume_record, file, ensure_ascii=False, indent=2)
            print('[Resume] ' + json.dumps(resume_record, ensure_ascii=False), flush=True)
        freeze_audit = None
        if args.freeze_sgin:
            freeze_audit = {'parent_checkpoint': args.resume_checkpoint,
                            'before_sha256': sgin_state_digest(model), 'epochs': [],
                            'trainable_sgin_parameters': sum(p.numel() for p in model.sgin.parameters() if p.requires_grad),
                            'training_dropout': 'disabled' if args.sgin_frozen_eval else 'preserved',
                            'sgin_frozen_eval': args.sgin_frozen_eval, 'batchnorm_running_statistics': 'frozen'}
            if args.visual_warmup_checkpoint:
                freeze_audit['parent_checkpoint'] = args.resume_checkpoint or args.visual_warmup_checkpoint
            if freeze_audit['trainable_sgin_parameters']:
                raise RuntimeError('冻结实验仍存在可训练SGIN参数')
            with open(os.path.join(run_dir, 'sgin_freeze_audit.json'), 'w') as file:
                json.dump(freeze_audit, file, indent=2)
            print('[SGINFreeze] ' + json.dumps(freeze_audit), flush=True)
        ablation_audit = None
        if args.visual_ablation:
            from visual_ablation_audit import begin_audit
            ablation_audit = begin_audit(model, args.visual_ablation)
            with open(os.path.join(run_dir, 'visual_ablation_audit.json'), 'w') as file:
                json.dump(ablation_audit, file, indent=2)
            print('[VisualAblation] ' + json.dumps(ablation_audit), flush=True)
        backbone_freeze_audit = None
        loss_ablation_audit = None
        if args.visual_loss_ablation:
            from visual_loss_ablation import begin_audit
            loss_ablation_audit = begin_audit(model, args)
            with open(os.path.join(run_dir, 'visual_loss_ablation_audit.json'), 'w') as file:
                json.dump(loss_ablation_audit, file, indent=2)
            print('[VisualLossAblation] ' + json.dumps(loss_ablation_audit), flush=True)
        if args.freeze_sgin_backbone:
            backbone_freeze_audit = begin_backbone_freeze_audit(model, args.resume_checkpoint)
            with open(os.path.join(run_dir, 'sgin_backbone_freeze_audit.json'), 'w') as file:
                json.dump(backbone_freeze_audit, file, indent=2)
            print('[SGINBackboneFreeze] ' + json.dumps(backbone_freeze_audit), flush=True)
        graph_only_audit = None
        if args.sgin_graph_only:
            from followup_variants import begin_graph_only_audit
            graph_only_audit = begin_graph_only_audit(model, args.resume_checkpoint)
            with open(os.path.join(run_dir, 'sgin_graph_only_audit.json'), 'w') as file:
                json.dump(graph_only_audit, file, indent=2)
            print('[SGINGraphOnly] ' + json.dumps(graph_only_audit), flush=True)
        for epoch in range(start_epoch, args.epochs + 1):
            train_losses, completed_steps = train_epoch(
                model=model,
                dataloader=train_loader,
                pass1_records=pass1_records,
                teacher_cache=teacher_cache,
                optimizer=optimizer,
                scheduler=scheduler,
                device=device,
                epoch=epoch,
                max_train_steps=args.max_train_steps,
                tag_micro_batch_size=args.tag_micro_batch_size,
                tag_pos_weights=tag_pos_weights,
                score_gradient_mode=args.score_gradient_mode,
                step_offset=global_step,
                verify_replay=args.verify_replay,
                gradient_accumulation_steps=args.gradient_accumulation_steps,
                step_log_fn=(
                    lambda metrics, step: _log_to_swanlab(
                        metrics,
                        step=step,
                        prefix="train_step",
                    )
                ),
            )
            global_step += completed_steps
            prediction_records = []
            classification_records = [] if args.lambda_semantic_tag or args.sgin_graph_only or args.visual_warmup_checkpoint else None
            semantic_diagnostic_cache = [] if args.lambda_semantic_tag or args.sgin_graph_only or args.visual_warmup_checkpoint else None
            val_metrics, generations = evaluate_epoch(
                model=model,
                dataloader=val_loader,
                pass1_records=pass1_records,
                teacher_cache=teacher_cache,
                device=device,
                tag_micro_batch_size=args.tag_micro_batch_size,
                max_val_batches=args.max_val_batches,
                gen_eval_batches=args.gen_eval_batches,
                max_new_tokens=args.max_new_tokens,
                prediction_records=prediction_records,
                classification_records=classification_records,
                diagnostic_cache=semantic_diagnostic_cache,
            )
            if freeze_audit is not None:
                after = sgin_state_digest(model)
                unchanged = after == freeze_audit['before_sha256']
                freeze_audit['epochs'].append({'epoch': epoch, 'after_sha256': after, 'unchanged': unchanged})
                with open(os.path.join(run_dir, 'sgin_freeze_audit.json'), 'w') as file:
                    json.dump(freeze_audit, file, indent=2)
                if not unchanged:
                    raise RuntimeError('冻结SGIN的参数或缓冲区发生变化')
            if backbone_freeze_audit is not None:
                try:
                    update_backbone_freeze_audit(model, backbone_freeze_audit, epoch)
                finally:
                    with open(os.path.join(run_dir, 'sgin_backbone_freeze_audit.json'), 'w') as file:
                        json.dump(backbone_freeze_audit, file, indent=2)
            if graph_only_audit is not None:
                from followup_variants import update_graph_only_audit
                try:
                    update_graph_only_audit(model, graph_only_audit, epoch)
                finally:
                    with open(os.path.join(run_dir, 'sgin_graph_only_audit.json'), 'w') as file:
                        json.dump(graph_only_audit, file, indent=2)
            with open(os.path.join(run_dir, f'feedback_diagnostics_epoch{epoch}.json'), 'w') as file:
                json.dump(model.last_feedback_summary, file, indent=2)
            with open(os.path.join(run_dir, f'val_scores_epoch{epoch}.jsonl'), 'w', encoding='utf-8') as file:
                for record in prediction_records:
                    file.write(json.dumps(record, ensure_ascii=False) + '\n')
            if classification_records is not None:
                with open(os.path.join(run_dir, f'val_tag_predictions_epoch{epoch}.jsonl'), 'w', encoding='utf-8') as file:
                    for record in classification_records:
                        file.write(json.dumps(record, ensure_ascii=False) + '\n')
            if ablation_audit is not None:
                from visual_ablation_audit import update_audit
                update_audit(model, ablation_audit, epoch)
                with open(os.path.join(run_dir, 'visual_ablation_audit.json'), 'w') as file:
                    json.dump(ablation_audit, file, indent=2)
            epoch_metrics = {
                "epoch": float(epoch),
                **train_losses,
                **val_metrics,
            }
            if loss_ablation_audit is not None:
                from visual_loss_ablation import update_audit
                update_audit(model, loss_ablation_audit, epoch, train_losses)
                with open(os.path.join(run_dir, 'visual_loss_ablation_audit.json'), 'w') as file:
                    json.dump(loss_ablation_audit, file, indent=2)
            metrics_history.append(epoch_metrics)
            current_score = selection_score(val_metrics)
            selection_label = f'{current_score:.6f}' if current_score is not None else 'unavailable'
            print(
                f"[Epoch {epoch}] train_loss={train_losses['loss_total']:.4f}; "
                f"{SCORE_KEY}={selection_label}; "
                f"Val_Image_Total_RMSE={val_metrics['Val_Image_Total_RMSE']:.4f}; "
                f"Val_Tag_F1={val_metrics['Val_Tag_F1']:.4f}"
            )
            _log_to_swanlab(train_losses, step=epoch, prefix="train_epoch")
            _log_to_swanlab(val_metrics, step=epoch, prefix="val")

            with open(
                os.path.join(run_dir, "epoch_metrics.json"),
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(metrics_history, file, ensure_ascii=False, indent=2)
            if args.visual_warmup_checkpoint:
                pd.DataFrame([
                    {'stage': 'parent_visual_epoch4', 'cumulative_epochs': 4,
                     **model.visual_stage_transfer['parent_visual_metrics']},
                    *({'stage': f'joint_epoch{int(row["epoch"])}',
                       'cumulative_epochs': 4 + int(row['epoch']), **row} for row in metrics_history),
                ]).to_csv(os.path.join(run_dir, 'visual4_vs_joint1_metrics.csv'), index=False)
                pd.DataFrame(metrics_history).to_csv(
                    os.path.join(run_dir, f'joint_epochs1_{max(5, args.epochs)}_metrics.csv'), index=False)
            if generations:
                generation_path = os.path.join(
                    run_dir,
                    f"val_generations_epoch{epoch}.jsonl",
                )
                with open(generation_path, "w", encoding="utf-8") as file:
                    for record in generations:
                        file.write(json.dumps(record, ensure_ascii=False) + "\n")

            if not args.no_save:
                save_checkpoint(os.path.join(run_dir, "last"), model, processor,
                                optimizer, scheduler, epoch, val_metrics, args, global_step=global_step,
                                data_generator=generator, schedule_total_steps=total_steps,
                                schedule_warmup_steps=warmup_steps)
                if args.archive_each_epoch:
                    import shutil
                    shutil.copytree(os.path.join(run_dir, 'last'), os.path.join(run_dir, f'epoch{epoch}'))
            if current_score is not None and current_score > best_score:
                best_score = current_score
                best_epoch_number = epoch
                with open(os.path.join(run_dir, 'best_selection.json'), 'w', encoding='utf-8') as file:
                    json.dump({'epoch': epoch, 'rule': SELECTION_RULE, 'direction': 'maximize',
                               'score': best_score, QWK_KEY: val_metrics[QWK_KEY],
                               'Val_Image_Total_SROCC': val_metrics['Val_Image_Total_SROCC'],
                               'checkpoint_saved': not args.no_save}, file, ensure_ascii=False, indent=2)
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
                        global_step=global_step, data_generator=generator,
                        schedule_total_steps=total_steps, schedule_warmup_steps=warmup_steps,
                    )
                    print(f"[Checkpoint] 新 best 保存至 {checkpoint_dir}")
            if semantic_diagnostic_cache is not None:
                from semantic_counterfactuals import run_counterfactuals, save_counterfactuals
                summary, diagnostic_predictions = run_counterfactuals(model, semantic_diagnostic_cache, device, args.seed)
                destination = os.path.join(run_dir, f'feedback_counterfactuals_epoch{epoch}')
                os.makedirs(destination, exist_ok=True)
                save_counterfactuals(destination, summary, diagnostic_predictions, semantic_diagnostic_cache)
                for name, values in summary['conditions'].items():
                    _log_to_swanlab(values, step=epoch, prefix='counterfactual/' + name)
    finally:
        _finish_swanlab()
        best_label = f'{best_score:.6f}' if best_epoch_number is not None else 'unavailable'
        print(
            f"[Done] best {SCORE_KEY}={best_label}; epoch={best_epoch_number}; "
            f"run_dir={run_dir}"
        )


if __name__ == "__main__":
    main()
