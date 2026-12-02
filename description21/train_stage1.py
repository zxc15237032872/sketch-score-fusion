import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import sys
import json
import time
import datetime
import argparse
import random
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import swanlab
if not hasattr(swanlab, "Text"):
    swanlab.Text = lambda text, caption=None: str(text)
if not hasattr(swanlab, "Table"):
    def _fallback_table(columns, data):
        return {columns[i]: [row[i] for row in data] for i in range(len(columns))}
    swanlab.Table = _fallback_table
from functools import partial
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from transformers import (
    AutoProcessor, Qwen2_5_VLForConditionalGeneration,
    get_linear_schedule_with_warmup,
)
try:
    from transformers import get_constant_schedule_with_warmup
except ImportError:
    get_constant_schedule_with_warmup = None
from peft import LoraConfig, get_peft_model
from torch.optim import AdamW
from tqdm import tqdm

from sketch_per_defect_dataset import SketchPerDefectDataset
from sketch_model import SketchStage1Model
from sgin_teacher import load_teacher_cache, gather_teacher_batch
from sketch_metrics import (
    calculate_full_stage1_metrics_v2,
    calculate_perplexity,
    calculate_adversarial_text_diagnostics,
)


CHECKPOINT_SCORE_METRICS = {
    "image_mean": "Val_ImageMean_Total_RMSE",
    "image_median": "Val_ImageMedian_Total_RMSE",
    "row": "Val_Total_RMSE",
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def format_remaining_time(seconds):
    total_minutes = max(0, int(seconds) // 60)
    hours, minutes = divmod(total_minutes, 60)
    return f"{hours:02d}小时{minutes:02d}分"


def calculate_tag_mil_pos_weights(
    dataframe,
    train_indices,
    tag_to_index,
    smoothing=1.0,
    max_pos_weight=10.0,
    allow_missing_tags=False,
):
    """
    Compute one BCE positive-class weight per tag from only the current train fold.

    Laplace smoothing makes degenerate small folds finite. max_pos_weight bounds
    rare-tag amplification so a handful of positives cannot dominate MIL updates.

    allow_missing_tags: 零样本实验会把 held-out 标签的全部行从 train fold 剔除，
    这些标签在 train 里 support=0。此时它们不会出现在任何训练样本中，权重值本身
    无用；置为中性 1.0 并记录 held_out=True，而不是让整次训练失败。
    """
    if not np.isfinite(smoothing) or smoothing <= 0:
        raise ValueError(f"mil_pos_weight_smoothing 必须是有限正数，实际为 {smoothing}")
    if not np.isfinite(max_pos_weight) or max_pos_weight <= 0:
        raise ValueError(f"mil_pos_weight_max 必须是有限正数，实际为 {max_pos_weight}")
    if not tag_to_index:
        raise ValueError("tag_to_index 不能为空")

    expected_indices = list(range(len(tag_to_index)))
    if sorted(tag_to_index.values()) != expected_indices:
        raise ValueError(
            "tag_to_index 的索引必须是从 0 开始连续的整数，"
            f"实际为 {sorted(tag_to_index.values())}"
        )

    required_columns = {"tag", "has_defect"}
    missing_columns = required_columns - set(dataframe.columns)
    if missing_columns:
        raise ValueError(f"计算 tag MIL 权重缺少列: {sorted(missing_columns)}")

    train_indices = np.asarray(train_indices, dtype=np.int64)
    if train_indices.size == 0:
        raise ValueError("train_indices 为空，无法计算 tag MIL 权重")
    train_rows = dataframe.iloc[train_indices]
    tag_series = train_rows["tag"].astype(str)
    has_defect = pd.to_numeric(train_rows["has_defect"], errors="raise")
    invalid_labels = sorted(
        set(has_defect[~has_defect.isin([0, 1])].astype(float).tolist())
    )
    if invalid_labels:
        raise ValueError(
            f"has_defect 必须只包含 0/1，训练 fold 中发现 {invalid_labels[:5]}"
        )

    unknown_tags = sorted(set(tag_series.unique()) - set(tag_to_index))
    if unknown_tags:
        raise ValueError(
            f"训练 fold 包含未注册 tag: {unknown_tags}; "
            "请同步更新 SketchStage1Model.TAG_TO_INDEX"
        )

    weights = [None] * len(tag_to_index)
    records = []
    for tag, tag_index in sorted(tag_to_index.items(), key=lambda item: item[1]):
        mask = tag_series == tag
        support = int(mask.sum())
        if support == 0:
            if not allow_missing_tags:
                raise ValueError(f"训练 fold 中缺少 tag {tag!r}，无法配置其 MIL 权重")
            weights[tag_index] = 1.0
            records.append({
                "tag": tag,
                "tag_index": int(tag_index),
                "support": 0,
                "positive_count": 0,
                "negative_count": 0,
                "positive_rate": None,
                "raw_pos_weight": None,
                "applied_pos_weight": 1.0,
                "was_capped": False,
                "held_out": True,
            })
            continue
        positives = int((has_defect[mask] == 1).sum())
        negatives = support - positives
        raw_weight = (negatives + smoothing) / (positives + smoothing)
        applied_weight = min(raw_weight, max_pos_weight)
        weights[tag_index] = float(applied_weight)
        records.append({
            "tag": tag,
            "tag_index": int(tag_index),
            "support": support,
            "positive_count": positives,
            "negative_count": negatives,
            "positive_rate": positives / support,
            "raw_pos_weight": float(raw_weight),
            "applied_pos_weight": float(applied_weight),
            "was_capped": bool(raw_weight > max_pos_weight),
        })

    return weights, records


def _has_vision_cache(batch):
    return 'vision_embeds' in batch[0] and 'vision_grid_thw' in batch[0]


def _expand_cached_image_placeholders(inputs, precomputed_embeds, processor):
    """Match each cached image's placeholder count to its merger patch-token count."""
    image_pad_id = SketchStage1Model.IMAGE_PAD_TOKEN_ID
    pad_token_id = processor.tokenizer.pad_token_id
    padding_side = processor.tokenizer.padding_side
    expanded_sequences = []

    for input_ids, attention_mask, embeds in zip(
        inputs['input_ids'], inputs['attention_mask'], precomputed_embeds
    ):
        sequence = input_ids[attention_mask.bool()]
        placeholder_positions = (sequence == image_pad_id).nonzero(as_tuple=False).flatten()
        expected_count = embeds.size(0)

        if placeholder_positions.numel() == expected_count:
            expanded_sequences.append(sequence)
            continue
        if placeholder_positions.numel() != 1:
            raise ValueError(
                f"cache 文本中 <|image_pad|> 数量为 {placeholder_positions.numel()}，"
                f"但该图片缓存包含 {expected_count} 个 vision token；无法安全展开"
            )

        pos = placeholder_positions.item()
        expanded_sequences.append(torch.cat([
            sequence[:pos],
            torch.full(
                (expected_count,), image_pad_id,
                dtype=sequence.dtype, device=sequence.device,
            ),
            sequence[pos + 1:],
        ]))

    max_length = max(sequence.size(0) for sequence in expanded_sequences)
    input_ids_batch, attention_masks = [], []
    for sequence in expanded_sequences:
        pad_length = max_length - sequence.size(0)
        pad_tokens = torch.full(
            (pad_length,), pad_token_id,
            dtype=sequence.dtype, device=sequence.device,
        )
        valid_mask = torch.ones_like(sequence)
        pad_mask = torch.zeros_like(pad_tokens)
        if padding_side == 'left':
            input_ids_batch.append(torch.cat([pad_tokens, sequence]))
            attention_masks.append(torch.cat([pad_mask, valid_mask]))
        else:
            input_ids_batch.append(torch.cat([sequence, pad_tokens]))
            attention_masks.append(torch.cat([valid_mask, pad_mask]))

    inputs['input_ids'] = torch.stack(input_ids_batch)
    inputs['attention_mask'] = torch.stack(attention_masks)
    return inputs


def build_language_strings(tag_names, dim_names, prompts, lang_source):
    """
    构造用于 tag query 的语言串。

    tag:     标签名本身, 如 "耳朵质感塑造欠佳"
    tag_dim: 前置维度, 如 "质感：耳朵质感塑造欠佳", 显式注入维度先验
    prompt:  完整提问文本, 如 "这幅素描的耳朵质感塑造是否欠佳？"
    """
    if lang_source == "tag":
        return [str(tag) for tag in tag_names]
    if lang_source == "tag_dim":
        return [
            f"{dim}：{tag}" for dim, tag in zip(dim_names, tag_names)
        ]
    if lang_source == "prompt":
        return [str(prompt) for prompt in prompts]
    raise ValueError(
        f"lang_source 必须是 {SketchStage1Model.LANG_SOURCES} 之一, 实际为 {lang_source!r}"
    )


def tokenize_language_strings(lang_texts, processor):
    """把 (可含重复的) 语言串去重后 tokenize, 返回 lang_ids/lang_mask 与去重索引。"""
    unique_texts = list(dict.fromkeys(lang_texts))
    position = {text: index for index, text in enumerate(unique_texts)}
    tokenized = processor.tokenizer(
        unique_texts, padding=True, return_tensors="pt", add_special_tokens=False,
    )
    order = torch.tensor(
        [position[text] for text in lang_texts], dtype=torch.long
    )
    return (
        tokenized["input_ids"].index_select(0, order),
        tokenized["attention_mask"].index_select(0, order),
    )


def custom_collate_fn(batch, processor, lang_source="tag"):
    scores = torch.stack([item['scores'] for item in batch])
    has_defect = torch.stack([item['has_defect'] for item in batch])
    raw_prompts = [item['prompt'] for item in batch]
    dim_names = [item['dimension'] for item in batch]
    tag_names = [item['tag'] for item in batch]
    image_names = [item['image_name'] for item in batch]

    texts = []
    for item in batch:
        messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": item['prompt']}]},
            {"role": "assistant", "content": [{"type": "text", "text": item['target_text']}]}
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        texts.append(text)

    use_cache = _has_vision_cache(batch)

    if use_cache:
        inputs = processor(text=texts, padding=True, return_tensors="pt")
        images = None
        precomputed_embeds = [item['vision_embeds'] for item in batch]
        precomputed_grid = torch.stack([item['vision_grid_thw'] for item in batch])
        inputs = _expand_cached_image_placeholders(
            inputs, precomputed_embeds, processor
        )
    else:
        images = [item['image'] for item in batch]
        inputs = processor(text=texts, images=images, padding=True, return_tensors="pt")
        precomputed_embeds = None
        precomputed_grid = None

    labels = inputs["input_ids"].clone()
    labels[labels == processor.tokenizer.pad_token_id] = -100

    for i in range(len(batch)):
        seq = labels[i].tolist()
        start_idxs = [idx for idx, val in enumerate(seq) if val == 151644]
        if start_idxs:
            ans_start = start_idxs[-1] + 2
            labels[i, :ans_start] = -100

    lang_ids, lang_mask = tokenize_language_strings(
        build_language_strings(tag_names, dim_names, raw_prompts, lang_source),
        processor,
    )

    return (
        inputs, labels, scores, has_defect, raw_prompts, images,
        precomputed_embeds, precomputed_grid, dim_names, tag_names, image_names,
        lang_ids, lang_mask,
    )


def _move_precomputed(embeds_list, grid, device):
    if embeds_list is None:
        return None, None
    return [e.to(device) for e in embeds_list], grid.to(device)


def evaluate_epoch(model, dataloader, device, prefix="Train",
                   teacher_cache=None, kd_weight=0.0):
    model.eval()
    all_pred_scores, all_target_scores = [], []
    all_mil_maps, all_mil_logits, all_has_defect = [], [], []
    all_image_names, all_dimension_names, all_tag_names = [], [], []
    loss_gen_sum, loss_mil_sum, n_batches = 0.0, 0.0, 0

    total = len(dataloader)
    print(f"\n[{prefix}] 评估开始, 共 {total} batch")
    next_pct = 5
    eval_start_time = time.time()
    next_eval_progress_milestone = 5

    swanlab.log({
        f"{prefix}/eval_progress_pct": 0,
        f"{prefix}/eval_progress_actual_pct": 0.0,
        f"{prefix}/eval_remaining_seconds": 0.0,
        f"{prefix}/eval_remaining_minutes": 0.0,
        f"{prefix}/eval_remaining_hours": 0.0,
        f"{prefix}/eval_remaining_time_text": swanlab.Text(
            "待估算",
            caption=f"{prefix} 评估进度 0%",
        ),
    })

    with torch.no_grad():
        for batch_idx, (inputs, labels, scores, has_defect, _, _, p_embeds, p_grid,
                        dim_names, tag_names, image_names,
                        lang_ids, lang_mask) in enumerate(
                            tqdm(dataloader, desc=f"[{prefix}] eval", leave=False)
                        ):
            inputs = {k: v.to(device) for k, v in inputs.items()}
            labels = labels.to(device)
            scores = scores.to(device)
            has_defect = has_defect.to(device)
            p_embeds, p_grid = _move_precomputed(p_embeds, p_grid, device)
            dim_indices = SketchStage1Model.dims_to_channel_indices(dim_names)
            tag_indices = SketchStage1Model.tags_to_indices(tag_names)
            lang_ids = lang_ids.to(device)
            lang_mask = lang_mask.to(device)

            teacher_F4_b, teacher_attr_b, teacher_total_b = None, None, None
            if teacher_cache is not None:
                teacher_F4_b, teacher_attr_b, teacher_total_b = gather_teacher_batch(
                    teacher_cache, image_names, device=device, dtype=torch.float32,
                )

            loss, loss_dict = model(
                inputs=inputs, labels=labels, scores=scores,
                precomputed_embeds=p_embeds, precomputed_grid=p_grid,
                dim_indices=dim_indices,
                tag_indices=tag_indices,
                lang_ids=lang_ids, lang_mask=lang_mask,
                teacher_F4=teacher_F4_b,
                teacher_attr_logits=teacher_attr_b,
                teacher_total=teacher_total_b,
                kd_weight=kd_weight,
            )

            loss_gen_sum += loss_dict["loss_gen"]
            loss_mil_sum += loss_dict["loss_mil"]
            n_batches += 1
            all_pred_scores.append(loss_dict['pred_scores'].float().cpu().numpy())
            all_target_scores.append(scores.float().cpu().numpy())
            all_mil_maps.append(loss_dict['mil_heatmaps'].float().cpu())
            all_mil_logits.append(loss_dict['mil_logits'].float().cpu())
            all_has_defect.append(has_defect.cpu())
            all_image_names.extend(image_names)
            all_dimension_names.extend(dim_names)
            all_tag_names.extend(tag_names)

            cur_pct = int((batch_idx + 1) / total * 100)
            if cur_pct >= next_pct:
                print(f"[{prefix}] eval progress: {cur_pct}% ({batch_idx + 1}/{total}), loss_gen={loss_dict['loss_gen']:.4f}, loss_mil={loss_dict['loss_mil']:.4f}")
                next_pct += 5

            actual_progress_pct = (batch_idx + 1) / total * 100
            while (next_eval_progress_milestone <= 100
                   and actual_progress_pct >= next_eval_progress_milestone):
                elapsed_seconds = time.time() - eval_start_time
                remaining_seconds = (
                    elapsed_seconds / (batch_idx + 1)
                    * (total - batch_idx - 1)
                )
                remaining_time = format_remaining_time(remaining_seconds)
                print(
                    f"[{prefix}] 评估进度 {next_eval_progress_milestone}% "
                    f"(实际 {actual_progress_pct:.1f}%), 剩余约 {remaining_time}"
                )
                swanlab.log({
                    f"{prefix}/eval_progress_pct": next_eval_progress_milestone,
                    f"{prefix}/eval_progress_actual_pct": actual_progress_pct,
                    f"{prefix}/eval_remaining_seconds": remaining_seconds,
                    f"{prefix}/eval_remaining_minutes": remaining_seconds / 60.0,
                    f"{prefix}/eval_remaining_hours": remaining_seconds / 3600.0,
                    f"{prefix}/eval_remaining_time_text": swanlab.Text(
                        remaining_time,
                        caption=(
                            f"{prefix} 评估进度 {next_eval_progress_milestone}% "
                            f"(实际 {actual_progress_pct:.1f}%)"
                        ),
                    ),
                })
                next_eval_progress_milestone += 5

    metrics = calculate_full_stage1_metrics_v2(
        pred_scores=np.concatenate(all_pred_scores),
        target_scores=np.concatenate(all_target_scores),
        mil_heatmaps=torch.cat(all_mil_maps),
        mil_logits=torch.cat(all_mil_logits),
        has_defect=torch.cat(all_has_defect),
        image_names=all_image_names,
        dimension_names=all_dimension_names,
        tag_names=all_tag_names,
        loss_gen=loss_gen_sum / max(n_batches, 1),
        prefix=prefix
    )
    metrics[f"{prefix}_mil/bce_loss"] = loss_mil_sum / max(n_batches, 1)
    model.train()
    print(f"[{prefix}] eval done, {n_batches} batch, avg_loss_gen={loss_gen_sum / max(n_batches, 1):.4f}, avg_loss_mil={loss_mil_sum / max(n_batches, 1):.4f}")
    return metrics


def evaluate_with_generate(model, dataloader, device, processor,
                            prefix="Val", max_batches=30, teacher_cache=None):
    model.eval()
    all_gen_texts, all_ref_texts, all_has_defect = [], [], []

    total = min(len(dataloader), max_batches) if max_batches is not None else len(dataloader)
    print(f"\n[{prefix}] generate 评估开始, 共 {total} batch (max_batches={max_batches})")
    next_pct = 5

    has_cache = False

    with torch.no_grad():
        for batch_idx, (inputs, labels, scores, has_defect, raw_prompts, raw_images,
                        p_embeds, p_grid, dim_names, tag_names, image_names,
                        lang_ids, lang_mask) in enumerate(
                            tqdm(dataloader, desc=f"[{prefix}] gen", leave=False, total=total)
                        ):
            if max_batches is not None and batch_idx >= max_batches:
                break

            if p_embeds is not None:
                has_cache = True

            inputs = {k: v.to(device) for k, v in inputs.items()}
            p_embeds_d, p_grid_d = _move_precomputed(p_embeds, p_grid, device)
            dim_indices = SketchStage1Model.dims_to_channel_indices(dim_names)
            tag_indices = SketchStage1Model.tags_to_indices(tag_names)
            lang_ids = lang_ids.to(device)
            lang_mask = lang_mask.to(device)

            gen_messages = [
                [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]}]
                for p in raw_prompts
            ]
            gen_texts_list = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in gen_messages]

            if has_cache:
                gen_inputs = processor(text=gen_texts_list, padding=True, return_tensors="pt")
                gen_inputs = _expand_cached_image_placeholders(
                    gen_inputs, p_embeds, processor
                )
            else:
                gen_inputs = processor(text=gen_texts_list, images=raw_images, padding=True, return_tensors="pt")
            gen_inputs_gpu = {k: v.to(device) for k, v in gen_inputs.items()}

            if has_cache:
                gen_p_embeds_d, gen_p_grid_d = _move_precomputed(p_embeds, p_grid, device)
                gen_ids, _ = model.generate(
                    inputs=gen_inputs_gpu, max_new_tokens=256, skip_score=True,
                    precomputed_embeds=gen_p_embeds_d, precomputed_grid=gen_p_grid_d,
                    dim_indices=dim_indices, tag_indices=tag_indices,
                    lang_ids=lang_ids, lang_mask=lang_mask,
                )
            else:
                gen_ids, _ = model.generate(
                    inputs=gen_inputs_gpu, max_new_tokens=256, skip_score=True,
                    dim_indices=dim_indices, tag_indices=tag_indices,
                    lang_ids=lang_ids, lang_mask=lang_mask,
                )

            for i in range(scores.size(0)):
                all_gen_texts.append(processor.tokenizer.decode(gen_ids[i], skip_special_tokens=True))
                all_has_defect.append(has_defect[i].item())
                ref_ids = labels[i][labels[i] != -100]
                all_ref_texts.append(processor.tokenizer.decode(ref_ids, skip_special_tokens=True))

            cur_pct = int((batch_idx + 1) / total * 100)
            if cur_pct >= next_pct:
                print(f"[{prefix}] gen progress: {cur_pct}% ({batch_idx + 1}/{total})")
                next_pct += 5

    assert len(all_gen_texts) == len(all_has_defect) == len(all_ref_texts), (
        f"生成评估三条序列长度不一致: gen={len(all_gen_texts)}, "
        f"neg={len(all_has_defect)}, ref={len(all_ref_texts)}"
    )

    text_metrics = calculate_adversarial_text_diagnostics(
        pred_texts=all_gen_texts,
        ref_texts=all_ref_texts,
        has_defect=torch.tensor(all_has_defect)
    )
    model.train()
    print(f"[{prefix}] gen done, {len(all_gen_texts)} samples")
    return {f"{prefix}_{k}": v for k, v in text_metrics.items()}


@torch.no_grad()
def evaluate_zeroshot_tags(model, dataloader, device, processor,
                           zeroshot_tags, lang_source="tag"):
    """
    对未参与训练的 held-out 标签评 MIL 判别指标。

    对每个目标标签：用该标签的文本构造 query（不查 TAG_TO_INDEX），经
    LanguageQueryEncoder 生成热图并池化出 logit, 再与 val 行里该标签的
    has_defect 标注比对, 算 AP / AUROC / F1 / BCE。

    语言串取自 val 行自身, 因此 tag / tag_dim / prompt 三种 lang_source 都能用。
    tag_query_mode=embedding 时 model.lang_encoder 为 None, zeroshot_mil_logits
    直接报错 —— 这就是"查表 query 对未见标签不可用、文本 query 可用"的对照结论。
    """
    model.eval()
    per_tag = {tag: {"logits": [], "targets": []} for tag in zeroshot_tags}

    for (_, _, _, has_defect, batch_prompts, _, p_embeds, p_grid, batch_dims,
         batch_tags, _, _, _) in dataloader:
        if p_embeds is None:
            raise RuntimeError("零样本标签评估依赖 vision cache; 请用 --vision-cache 运行")
        targets = has_defect.cpu().numpy().astype(np.float64)
        channel_indices = SketchStage1Model.dims_to_channel_indices(batch_dims)
        p_embeds_d, p_grid_d = _move_precomputed(p_embeds, p_grid, device)

        for tag, bucket in per_tag.items():
            rows = [i for i, name in enumerate(batch_tags) if name == tag]
            if not rows:
                continue
            lang_texts = build_language_strings(
                [tag] * len(rows),
                [batch_dims[i] for i in rows],
                [batch_prompts[i] for i in rows],
                lang_source,
            )
            lang_ids, lang_mask = tokenize_language_strings(lang_texts, processor)
            logits = model.zeroshot_mil_logits(
                precomputed_embeds=[p_embeds_d[i] for i in rows],
                precomputed_grid=p_grid_d[rows],
                dim_indices=[channel_indices[i] for i in rows],
                lang_ids=lang_ids.to(device),
                lang_mask=lang_mask.to(device),
            )
            bucket["logits"].extend(logits.float().cpu().numpy().reshape(-1).tolist())
            bucket["targets"].extend(targets[rows].tolist())

    metrics = {}
    for tag, bucket in per_tag.items():
        logits = np.asarray(bucket["logits"], dtype=np.float64)
        targets = np.asarray(bucket["targets"], dtype=np.float64)
        prefix = f"Val_zeroshot/{tag}"
        if logits.size == 0:
            print(f"[zeroshot] {tag}: val 集里没有该标签的行, 跳过")
            continue
        probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -80.0, 80.0)))
        positives = int((targets == 1.0).sum())
        negatives = int((targets == 0.0).sum())
        predicted = (probabilities >= 0.5).astype(np.int64)

        metrics[f"{prefix}/support"] = float(logits.size)
        metrics[f"{prefix}/positive_count"] = float(positives)
        metrics[f"{prefix}/f1"] = float(
            f1_score(targets.astype(np.int64), predicted, zero_division=0)
        )
        metrics[f"{prefix}/bce"] = float(
            F.binary_cross_entropy_with_logits(
                torch.from_numpy(logits.astype(np.float32)),
                torch.from_numpy(targets.astype(np.float32)),
            ).item()
        )
        if positives > 0:
            metrics[f"{prefix}/ap"] = float(
                average_precision_score(targets, probabilities)
            )
        if positives > 0 and negatives > 0:
            metrics[f"{prefix}/auroc"] = float(
                roc_auc_score(targets, probabilities)
            )

        summary = f"support={logits.size} pos={positives}"
        if f"{prefix}/ap" in metrics:
            summary += f" AP={metrics[f'{prefix}/ap']:.4f}"
        if f"{prefix}/auroc" in metrics:
            summary += f" AUROC={metrics[f'{prefix}/auroc']:.4f}"
        print(f"[zeroshot] {tag}: {summary}")

    model.train()
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vision-cache", type=str,
                        default="/workspace/cache/vision_features.pt",
                        help="预提取的 vision_features.pt 路径; 传入后 Dataset 不再 Image.open, 训练大幅加速")
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--small-n", type=int, default=12)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--seed", type=int, default=42, help="随机种子, 用于可复现实验")
    parser.add_argument("--fold", type=int, default=0, help="5 折交叉验证中取第几折 (0-4)")
    parser.add_argument(
        "--mil-pos-weight-mode",
        choices=("tag", "global"),
        default="tag",
        help="MIL BCE 正样本权重：tag=按 train fold 的 tag 分别平衡；global=历史全局平衡",
    )
    parser.add_argument(
        "--mil-pos-weight-smoothing",
        type=float,
        default=1.0,
        help="按 tag 计算 neg/pos 时的 Laplace 平滑系数",
    )
    parser.add_argument(
        "--mil-pos-weight-max",
        type=float,
        default=10.0,
        help="按 tag 计算后允许使用的最大 BCE pos_weight",
    )
    parser.add_argument(
        "--skip-train-eval",
        action="store_true",
        help="跳过每 epoch 完整 Train forward-only 评估；训练与 Val 指标不受影响",
    )
    parser.add_argument(
        "--gen-eval-batches",
        type=int,
        default=30,
        help="最后一个 epoch 的 Val 文本生成评估 batch 数；0 表示跳过",
    )
    parser.add_argument(
        "--dump-gen-batches",
        type=int,
        default=20,
        help="最后一个 epoch 的预测明细生成 batch 数；0 表示跳过",
    )
    parser.add_argument(
        "--best-score-metric",
        choices=tuple(CHECKPOINT_SCORE_METRICS),
        default="image_mean",
        help="选择 best checkpoint 的总分 RMSE：image_mean、image_median 或历史 row",
    )
    parser.add_argument(
        "--tag-query-mode",
        choices=("text", "embedding"),
        default="text",
        help=(
            "tag query 来源: text=由标签文本经 LanguageQueryEncoder 编码 (可零样本泛化到未见标签); "
            "embedding=历史 nn.Embedding 查表 (消融对照臂)"
        ),
    )
    parser.add_argument(
        "--lang-source",
        choices=("tag", "tag_dim", "prompt"),
        default="tag",
        help="语言条件化使用的文本: tag=标签名; tag_dim=维度:标签名; prompt=完整提问文本",
    )
    parser.add_argument(
        "--zeroshot-tags",
        type=str,
        default=None,
        help=(
            "逗号分隔的 held-out 标签, 在 Val 图片上评 MIL AP/AUROC/F1; "
            "为空则跳过。这些标签不应出现在训练 fold 中。仅 tag_query_mode=text 可用"
        ),
    )
    parser.add_argument(
        "--teacher-cache",
        type=str,
        default="/workspace/cache/sgin_teacher_fold0.pt",
        help=(
            "SGIN 教师离线缓存 (.pt) 路径; 传入后启用 ExpertEvidenceRouter 融合模块"
        ),
    )
    parser.add_argument(
        "--kd-weight",
        type=float,
        default=0.3,
        help="蒸馏 loss (attr KL + total MSE) 的权重, 默认 0.3 (开启)",
    )
    parser.add_argument(
        "--expert-dim",
        type=int,
        default=1024,
        help="ExpertEvidenceRouter 输出维度; --teacher-cache 未传入时忽略",
    )
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=64,
        help="LoRA r 参数, README 建议从 16 升到 64",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=8e-5,
        help="AdamW 学习率, 默认 8e-5",
    )
    parser.add_argument(
        "--scheduler-type",
        choices=("constant", "linear"),
        default="constant",
        help="LR scheduler: constant=1%% warmup 后恒定; linear=现有 linear decay",
    )
    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.01,
        help="scheduler warmup 占总 optimizer steps 的比例, README 建议 1%%",
    )
    parser.add_argument(
        "--lambda-attr",
        type=float,
        default=1.5,
        help="属性分 loss 权重, README 建议从 0.3 升到 1.5",
    )
    parser.add_argument(
        "--lambda-total",
        type=float,
        default=0.5,
        help="总分 loss 权重, README 建议从 0.05 升到 0.5",
    )
    parser.add_argument(
        "--lambda-mil",
        type=float,
        default=0.3,
        help="MIL BCE loss 权重, README 建议从 1.0 降到 0.3",
    )
    args = parser.parse_args()
    for option in ("vision_cache", "teacher_cache"):
        path = getattr(args, option)
        if path is not None:
            setattr(args, option, path.strip() or None)

    if args.gen_eval_batches < 0:
        parser.error("--gen-eval-batches 必须 >= 0")
    if args.dump_gen_batches < 0:
        parser.error("--dump-gen-batches 必须 >= 0")
    if not np.isfinite(args.mil_pos_weight_smoothing) or args.mil_pos_weight_smoothing <= 0:
        parser.error("--mil-pos-weight-smoothing 必须是有限正数")
    if not np.isfinite(args.mil_pos_weight_max) or args.mil_pos_weight_max <= 0:
        parser.error("--mil-pos-weight-max 必须是有限正数")
    if not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr 必须是有限正数")
    zeroshot_tags = [
        tag.strip() for tag in (args.zeroshot_tags or "").split(",") if tag.strip()
    ]
    if zeroshot_tags and args.tag_query_mode != "text":
        parser.error("--zeroshot-tags 需要 --tag-query-mode text (embedding 无法为未注册标签构造 query)")
    known_zeroshot_tags = [
        tag for tag in zeroshot_tags if tag in SketchStage1Model.TAG_TO_INDEX
    ]
    if zeroshot_tags and not known_zeroshot_tags:
        parser.error(
            f"--zeroshot-tags 全部不在 TAG_TO_INDEX 中: {zeroshot_tags}; "
            "零样本评估需要这些标签在 CSV 里有 has_defect 标注才能算指标"
        )
    if args.vision_cache is not None and not os.path.exists(args.vision_cache):
        parser.error(f"--vision-cache 路径不存在: {args.vision_cache}")
    if args.teacher_cache is not None and not os.path.exists(args.teacher_cache):
        parser.error(f"--teacher-cache 路径不存在: {args.teacher_cache}")
    if (
        not np.isfinite(args.kd_weight)
        or args.kd_weight < 0
        or (args.kd_weight > 0 and args.teacher_cache is None)
    ):
        parser.error("--kd-weight 需要 >= 0, 且 > 0 时必须传入 --teacher-cache")
    if args.scheduler_type == "constant" and get_constant_schedule_with_warmup is None:
        parser.error(
            "--scheduler-type=constant 需要 transformers 提供 get_constant_schedule_with_warmup; "
            "请升级 transformers 或改用 linear"
        )

    TEACHER_CACHE_PATH = args.teacher_cache
    KD_WEIGHT = args.kd_weight
    EXPERT_DIM = args.expert_dim if args.teacher_cache else None
    LORA_RANK = args.lora_rank
    LEARNING_RATE = args.lr
    SCHEDULER_TYPE = args.scheduler_type
    WARMUP_RATIO = args.warmup_ratio
    LAMBDA_ATTR = args.lambda_attr
    LAMBDA_TOTAL = args.lambda_total
    LAMBDA_MIL = args.lambda_mil
    USE_TEACHER = TEACHER_CACHE_PATH is not None
    print(
        f"[Config] LoRA rank={LORA_RANK}, lr={LEARNING_RATE}, "
        f"scheduler={SCHEDULER_TYPE}, warmup={WARMUP_RATIO}, "
        f"loss_w=({LAMBDA_ATTR},{LAMBDA_TOTAL},{LAMBDA_MIL}), "
        f"teacher={'ON' if USE_TEACHER else 'OFF'} (dim={EXPERT_DIM}), kd_weight={KD_WEIGHT}"
    )
    checkpoint_metric_key = CHECKPOINT_SCORE_METRICS[args.best_score_metric]
    IS_SMALL = args.small
    SMALL_N = args.small_n
    SAVE_WEIGHTS = not args.no_save and not IS_SMALL
    set_seed(args.seed)
    print(
        f"随机种子已固定为 {args.seed}, 取第 {args.fold} 折 (5 折交叉验证), "
        f"best checkpoint 指标={checkpoint_metric_key}"
    )

    _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

    RUN_TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    RUN_NAME = f"Sketch_Stage1_{RUN_TIMESTAMP}{'_SMALL' if IS_SMALL else ''}{'_CACHE' if args.vision_cache else ''}_FOLD{args.fold}"

    if IS_SMALL:
        CHECKPOINT_DIR = "/tmp/sketch_small_ckpt"
        LOG_DIR = f"/tmp/sketch_small_log_{RUN_TIMESTAMP}"
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(LOG_DIR, exist_ok=True)
    else:
        CHECKPOINT_DIR = f"/app/trained_models/{RUN_NAME}"
        LOG_DIR = f"/app/trained_models/log/{RUN_NAME}"
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(LOG_DIR, exist_ok=True)

        mapping_path = "/app/trained_models/log/run_mapping.json"
        os.makedirs(os.path.dirname(mapping_path), exist_ok=True)
        run_record = {
            "run_name": RUN_NAME,
            "timestamp": RUN_TIMESTAMP,
            "code_file": os.path.abspath(__file__),
            "checkpoint_dir": CHECKPOINT_DIR,
            "log_dir": LOG_DIR,
            "vision_cache": args.vision_cache,
            "start_time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "end_time": None,
            "best_epoch": None,
            "best_metrics": None,
            "best_score_metric_key": checkpoint_metric_key,
        }
        with open(mapping_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(run_record, ensure_ascii=False) + "\n")
        record_line_idx = len(open(mapping_path, encoding="utf-8").readlines()) - 1

    swanlab.init(
        project="Sketch-Stage1",
        experiment_name=RUN_NAME,
        config={
            "batch_size": 4,
            "gradient_accumulation_steps": 1,
            "num_workers": 4,
            "epochs": 1,
            "lr": LEARNING_RATE,
            "weight_decay": 0.01,
            "warmup_ratio": WARMUP_RATIO,
            "seed": args.seed,
            "fold": args.fold,
            "mil_pos_weight_mode": args.mil_pos_weight_mode,
            "mil_pos_weight_smoothing": args.mil_pos_weight_smoothing,
            "mil_pos_weight_max": args.mil_pos_weight_max,
            "skip_train_eval": args.skip_train_eval,
            "gen_eval_batches": args.gen_eval_batches,
            "dump_gen_batches": args.dump_gen_batches,
            "best_score_metric": args.best_score_metric,
            "tag_query_mode": args.tag_query_mode,
            "lang_source": args.lang_source,
            "zeroshot_tags": zeroshot_tags,
            "lambda_attr": LAMBDA_ATTR,
            "lambda_total": LAMBDA_TOTAL,
            "lambda_mil": LAMBDA_MIL,
            "lora_rank": LORA_RANK,
            "scheduler_type": SCHEDULER_TYPE,
            "teacher_cache": TEACHER_CACHE_PATH,
            "expert_dim": EXPERT_DIM,
            "kd_weight": KD_WEIGHT,
            "vision_cache": args.vision_cache,
            "checkpoint_dir": CHECKPOINT_DIR,
            "log_dir": LOG_DIR
        }
    )
    config = swanlab.config

    if config.epochs <= 1 and not args.skip_train_eval:
        args.skip_train_eval = True
        print("[Auto] epochs<=1, 自动跳过 Train eval (step 级 train/loss 已是最佳训练曲线)")

    img_dir = "/workspace/data/unpack_5be0a/alter_sketch1"
    csv_file = "/workspace/data/csv_data/005sketch_stage1_per_defect_train_002.csv"
    model_id = "/app/model_cache/pretrained/Qwen2.5-VL-7B-Instruct"

    if args.vision_cache is None:
        print("[WARN] 未指定 --vision-cache, 训练时 vision encoder 会被每个样本重复跑, 速度会很慢")

    processor = AutoProcessor.from_pretrained(model_id)
    processor.tokenizer.padding_side = "left"
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16
    )

    lora_alpha = LORA_RANK * 2
    lora_config = LoraConfig(
        r=LORA_RANK,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    base_model = get_peft_model(base_model, lora_config)
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable()
    base_model.enable_input_require_grads()
    print(f"LoRA enabled: r={LORA_RANK}, alpha={lora_alpha} + gradient checkpointing")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SketchStage1Model(
        base_model,
        lambda_attr=config.lambda_attr,
        lambda_total=config.lambda_total,
        lambda_mil=config.lambda_mil,
        lang_source=args.lang_source,
        tag_query_mode=args.tag_query_mode,
        expert_dim=EXPERT_DIM,
    ).to(device)

    for param in model._vision.parameters():
        param.requires_grad = False
    print("视觉编码器已冻结 (requires_grad=False)")

    full_dataset = SketchPerDefectDataset(
        img_dir=None if args.vision_cache else img_dir,
        csv_file=csv_file,
        vision_cache_path=args.vision_cache,
    )

    all_csv_path = os.path.join(os.path.dirname(_SCRIPT_DIR), "csv_data", "all.csv")
    df_all = pd.read_csv(all_csv_path)
    all_images = df_all['image_name'].values
    stratify_labels = [int(s // 5) for s in df_all['overall_score'].values]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    all_indices = np.arange(len(all_images))
    splits = list(skf.split(all_indices, stratify_labels))
    if args.fold >= len(splits):
        print(f"[WARN] --fold={args.fold} 超出范围 (共 {len(splits)} 折), 自动取第 0 折")
        args.fold = 0
    train_img_idx, val_img_idx = splits[args.fold]

    train_imgs = set(all_images[train_img_idx])
    val_imgs = set(all_images[val_img_idx])

    unique_in_perdefect = set(full_dataset.data['图像名称'].unique())
    train_imgs = train_imgs & unique_in_perdefect
    val_imgs = val_imgs & unique_in_perdefect

    if IS_SMALL:
        rng = np.random.RandomState(42)
        train_imgs = set(rng.choice(list(train_imgs), size=min(SMALL_N * 4 // 5, len(train_imgs)), replace=False))
        val_imgs = set(rng.choice(list(val_imgs), size=min(SMALL_N // 5 + 1, len(val_imgs)), replace=False))
        print(f"[SMALL 模式] 抽取 {len(train_imgs) + len(val_imgs)} 张图 ({(len(train_imgs) + len(val_imgs)) * 25} 行) 用于快速跑通")

    is_train_row = full_dataset.data['图像名称'].isin(train_imgs).values
    train_idx = np.flatnonzero(is_train_row)
    is_val_row = full_dataset.data['图像名称'].isin(val_imgs).values
    val_idx = np.flatnonzero(is_val_row)

    train_dataset = Subset(full_dataset, train_idx)
    val_dataset = Subset(full_dataset, val_idx)

    if zeroshot_tags:
        held_out = set(zeroshot_tags)
        train_tags = full_dataset.data.iloc[train_idx]['tag'].astype(str)
        held_mask = train_tags.isin(held_out).values
        if not held_mask.any():
            parser.error(
                f"--zeroshot-tags {sorted(held_out)} 在第 {args.fold} 折 train 里本来就没有行; "
                "请换标签或换 fold, 否则零样本评估没有意义"
            )
        dropped = int(held_mask.sum())
        train_idx = train_idx[~held_mask]
        train_dataset = Subset(full_dataset, train_idx)
        held_counts = train_tags[held_mask].value_counts().to_dict()
        print(
            f"[zeroshot] 已从 train fold 剔除 {dropped} 行 held-out 标签: {held_counts}; "
            f"train 剩余 {len(train_idx)} 行"
        )
        val_tags = full_dataset.data.iloc[val_idx]['tag'].astype(str)
        missing_in_val = sorted(held_out - set(val_tags.unique()))
        if missing_in_val:
            print(
                f"[WARN] 以下 held-out 标签在本折 val 中没有行, 将无法给出指标: {missing_in_val}"
            )
        if not IS_SMALL:
            run_record["zeroshot_tags"] = zeroshot_tags
            run_record["zeroshot_dropped_train_rows"] = dropped

    train_pos_ratio = full_dataset.data.iloc[train_idx]['has_defect'].mean()
    val_pos_ratio = full_dataset.data.iloc[val_idx]['has_defect'].mean()
    train_img_count = full_dataset.data.iloc[train_idx]['图像名称'].nunique()
    print(f"数据集划分 (StratifiedKFold n_splits=5, 第 {args.fold} 折, 依据 all.csv 的 overall_score // 5 分层): "
          f"train={train_img_count} 图 / {len(train_dataset)} 条 (有缺陷 {train_pos_ratio:.1%}), "
          f"val={len(val_imgs)} 图 / {len(val_dataset)} 条 (有缺陷 {val_pos_ratio:.1%})")

    tag_pos_weights, tag_weight_records = calculate_tag_mil_pos_weights(
        full_dataset.data,
        train_idx,
        SketchStage1Model.TAG_TO_INDEX,
        smoothing=args.mil_pos_weight_smoothing,
        max_pos_weight=args.mil_pos_weight_max,
        allow_missing_tags=bool(zeroshot_tags),
    )
    tag_weight_path = os.path.join(LOG_DIR, "mil_tag_pos_weights.json")
    tag_weight_payload = {
        "mode": args.mil_pos_weight_mode,
        "smoothing": args.mil_pos_weight_smoothing,
        "max_pos_weight": args.mil_pos_weight_max,
        "records": tag_weight_records,
    }
    with open(tag_weight_path, "w", encoding="utf-8") as f:
        json.dump(tag_weight_payload, f, indent=2, ensure_ascii=False)

    if args.mil_pos_weight_mode == "tag":
        model.configure_tag_mil_pos_weights(tag_pos_weights)
        applied_weights = np.asarray(tag_pos_weights, dtype=float)
        print(
            "计算并注入按 tag 的 MIL pos_weight "
            f"(Laplace={args.mil_pos_weight_smoothing}, cap={args.mil_pos_weight_max:g}): "
            f"min={applied_weights.min():.3f}, max={applied_weights.max():.3f}; "
            f"明细已写入 {tag_weight_path}"
        )
    else:
        neg_count = int((full_dataset.data.iloc[train_idx]['has_defect'] == 0).sum())
        pos_count = int((full_dataset.data.iloc[train_idx]['has_defect'] == 1).sum())
        if pos_count <= 0 or neg_count <= 0:
            raise ValueError(
                "全局 MIL pos_weight 模式要求 train fold 同时存在正负样本，"
                f"实际 neg={neg_count}, pos={pos_count}"
            )
        pos_weight = neg_count / pos_count
        model.configure_global_mil_pos_weight(pos_weight)
        print(
            f"计算 MIL 全局 pos_weight = neg({neg_count}) / pos({pos_count}) "
            f"= {pos_weight:.3f}，已注入模型；tag 分布明细已写入 {tag_weight_path}"
        )
    if not IS_SMALL:
        run_record["mil_tag_pos_weight_path"] = tag_weight_path

    num_workers = 0 if IS_SMALL else config.num_workers
    collate = partial(custom_collate_fn, processor=processor, lang_source=args.lang_source)
    loader_generator = torch.Generator()
    loader_generator.manual_seed(args.seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else None,
        worker_init_fn=seed_worker,
        generator=loader_generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=max(num_workers, 1) if num_workers > 0 else 0,
        pin_memory=True,
        persistent_workers=False,
        prefetch_factor=None,
        worker_init_fn=seed_worker,
        generator=loader_generator,
    )

    accum_steps = config.gradient_accumulation_steps
    n_batches = len(train_loader)
    total_optimizer_steps = max((n_batches // accum_steps) * config.epochs, 1)
    warmup_steps = int(total_optimizer_steps * WARMUP_RATIO)
    total_train_batches = n_batches * config.epochs

    if USE_TEACHER:
        print(f"[Teacher] 加载缓存 {TEACHER_CACHE_PATH} ...")
        teacher_cache = load_teacher_cache(TEACHER_CACHE_PATH)
        if len(teacher_cache) == 0:
            raise RuntimeError(f"教师缓存是空的: {TEACHER_CACHE_PATH}")
        sample_key = next(iter(teacher_cache))
        sample_entry = teacher_cache[sample_key]
        print(
            f"[Teacher] 缓存加载完成: {len(teacher_cache)} 张图; "
            f"F4={tuple(sample_entry['F4'].shape)}, "
            f"attr_logits={tuple(sample_entry['attr_logits'].shape)}, "
            f"total 范围=[{min(v['total'] for v in teacher_cache.values()):.1f}, "
            f"{max(v['total'] for v in teacher_cache.values()):.1f}]"
        )
    else:
        teacher_cache = None
        print("[Teacher] 未启用")

    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LEARNING_RATE,
        weight_decay=config.weight_decay
    )
    if SCHEDULER_TYPE == "constant":
        scheduler = get_constant_schedule_with_warmup(optimizer, warmup_steps)
        schedule_desc = "constant (warmup then flat)"
    else:
        scheduler = get_linear_schedule_with_warmup(
            optimizer, warmup_steps, total_optimizer_steps
        )
        schedule_desc = "linear warmup + linear decay"
    print(
        f"[Scheduler] {schedule_desc}: total optimizer steps={total_optimizer_steps}, "
        f"warmup={warmup_steps}, lr={LEARNING_RATE}, accum={accum_steps}, batches/epoch={n_batches}"
    )

    epoch_log_path = os.path.join(LOG_DIR, "epoch_details.jsonl")
    train_csv_path = os.path.join(LOG_DIR, "train_log.csv")
    epoch_metrics_path = os.path.join(LOG_DIR, "epoch_metrics.csv")

    best_epoch_score = float("inf")
    best_epoch_idx = 0
    last_loss_dict = None
    last_train_metrics = {}

    import csv as _csv
    _train_csv_f = open(train_csv_path, "w", encoding="utf-8", newline="")
    _train_csv_w = _csv.writer(_train_csv_f)
    _train_csv_w.writerow([
        "epoch", "step", "global_step",
        "loss_total", "loss_gen", "loss_attr", "loss_total_score", "loss_mil",
        "w_attr", "w_total", "w_mil",
        "perplexity", "lr", "loss_kd"
    ])
    _train_csv_f.flush()

    _metrics_f = open(epoch_metrics_path, "w", encoding="utf-8", newline="")
    _metrics_w = _csv.writer(_metrics_f)
    _metrics_w.writerow([
        "epoch",
        "Val_Total_RMSE", "Val_Total_MAE",
        "Val_ImageMean_Total_RMSE", "Val_ImageMean_Total_MAE",
        "Val_ImageMedian_Total_RMSE", "Val_ImageMedian_Total_MAE",
        "Val_Perplexity",
        "Val_Avg_Attr_ACC", "Val_Avg_Attr_QWK",
        "Val_mil/spatial_std", "Val_mil/attr_corr",
        "Train_Total_RMSE", "Train_Total_MAE", "Train_Perplexity",
        "Train_Avg_Attr_ACC", "Train_Avg_Attr_QWK",
        "Train_mil/spatial_std", "Train_mil/attr_corr",
    ])
    _metrics_f.flush()

    model.train()
    global_step = 0
    t_epoch_start = time.time()
    train_run_start = time.time()
    next_progress_milestone = 5
    swanlab.log({
        "train/global_progress_pct": 0,
        "train/global_progress_actual_pct": 0.0,
        "train/remaining_seconds": 0.0,
        "train/remaining_minutes": 0.0,
        "train/remaining_hours": 0.0,
        "train/remaining_time_text": swanlab.Text(
            "待估算",
            caption="训练总进度 0%",
        ),
    })

    for epoch in range(config.epochs):
        optimizer.zero_grad(set_to_none=True)
        epoch_pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{config.epochs}", leave=False)
        next_pct = 5
        t_epoch_begin = time.time()

        for step, (inputs, labels, scores, has_defect, _, _, p_embeds, p_grid,
                   dim_names, tag_names, image_names,
                   lang_ids, lang_mask) in enumerate(epoch_pbar):
            inputs = {k: v.to(device) for k, v in inputs.items()}
            labels = labels.to(device)
            scores = scores.to(device)
            has_defect = has_defect.to(device)
            p_embeds, p_grid = _move_precomputed(p_embeds, p_grid, device)
            dim_indices = SketchStage1Model.dims_to_channel_indices(dim_names)
            tag_indices = SketchStage1Model.tags_to_indices(tag_names)
            lang_ids = lang_ids.to(device)
            lang_mask = lang_mask.to(device)

            teacher_F4_b, teacher_attr_b, teacher_total_b = None, None, None
            if USE_TEACHER:
                teacher_F4_b, teacher_attr_b, teacher_total_b = gather_teacher_batch(
                    teacher_cache, image_names, device=device, dtype=torch.float32,
                )

            loss, loss_dict = model(
                inputs=inputs, labels=labels, scores=scores,
                precomputed_embeds=p_embeds, precomputed_grid=p_grid,
                dim_indices=dim_indices,
                tag_indices=tag_indices,
                lang_ids=lang_ids, lang_mask=lang_mask,
                teacher_F4=teacher_F4_b,
                teacher_attr_logits=teacher_attr_b,
                teacher_total=teacher_total_b,
                kd_weight=KD_WEIGHT,
            )
            last_loss_dict = loss_dict

            (loss / accum_steps).backward()

            is_accum_step = (step + 1) % accum_steps == 0
            is_last_step = (step + 1) == n_batches
            if not (is_accum_step or is_last_step):
                continue

            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=1.0
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            cur_pct = int((step + 1) / n_batches * 100)
            if cur_pct >= next_pct:
                print(f"[Train] Epoch {epoch} progress: {cur_pct}% ({step + 1}/{n_batches}), loss_total={loss_dict['loss_total']:.4f}, loss_gen={loss_dict['loss_gen']:.4f}, loss_mil={loss_dict['loss_mil']:.4f}")
                next_pct += 5

            completed_batches = epoch * n_batches + step + 1
            actual_progress_pct = completed_batches / total_train_batches * 100
            while (next_progress_milestone <= 100
                   and actual_progress_pct >= next_progress_milestone):
                elapsed_seconds = time.time() - train_run_start
                remaining_seconds = (
                    elapsed_seconds / completed_batches
                    * (total_train_batches - completed_batches)
                )
                remaining_time = format_remaining_time(remaining_seconds)
                print(
                    f"[Train] 总进度 {next_progress_milestone}% "
                    f"(实际 {actual_progress_pct:.1f}%), 剩余约 {remaining_time}"
                )
                swanlab.log({
                    "train/global_progress_pct": next_progress_milestone,
                    "train/global_progress_actual_pct": actual_progress_pct,
                    "train/remaining_seconds": remaining_seconds,
                    "train/remaining_minutes": remaining_seconds / 60.0,
                    "train/remaining_hours": remaining_seconds / 3600.0,
                    "train/remaining_time_text": swanlab.Text(
                        remaining_time,
                        caption=(
                            f"训练总进度 {next_progress_milestone}% "
                            f"(实际 {actual_progress_pct:.1f}%)"
                        ),
                    ),
                })
                next_progress_milestone += 5

            if is_accum_step:
                _ppl = calculate_perplexity(loss_dict["loss_gen"])
                _lr = optimizer.param_groups[0]['lr']

                epoch_pbar.set_postfix(
                    loss=f"{loss_dict['loss_total']:.3f}",
                    gen=f"{loss_dict['loss_gen']:.3f}",
                    mil=f"{loss_dict['loss_mil']:.3f}",
                    kd=f"{loss_dict.get('loss_kd', 0.0):.3f}",
                )

                log_payload = {
                    "train/total_loss":       loss_dict["loss_total"],
                    "train/gen_loss":         loss_dict["loss_gen"],
                    "train/attr_loss":        loss_dict["loss_attr"],
                    "train/total_score_loss": loss_dict["loss_total_score"],
                    "train/mil_loss":         loss_dict["loss_mil"],
                    "train/w_attr":           loss_dict["w_attr"],
                    "train/w_total":          loss_dict["w_total"],
                    "train/w_mil":            loss_dict["w_mil"],
                    "train/Perplexity":       _ppl,
                    "train/lr":               _lr,
                }
                if KD_WEIGHT > 0.0 or USE_TEACHER:
                    log_payload["train/loss_kd"] = loss_dict.get("loss_kd", 0.0)
                if "expert_gate" in loss_dict:
                    _g = loss_dict["expert_gate"].float().mean().item()
                    log_payload["train/expert_gate_mean"] = _g
                swanlab.log(log_payload)

                _train_csv_w.writerow([
                    epoch, step, global_step,
                    f"{loss_dict['loss_total']:.6f}",
                    f"{loss_dict['loss_gen']:.6f}",
                    f"{loss_dict['loss_attr']:.6f}",
                    f"{loss_dict['loss_total_score']:.6f}",
                    f"{loss_dict['loss_mil']:.6f}",
                    f"{loss_dict['w_attr']:.6f}",
                    f"{loss_dict['w_total']:.6f}",
                    f"{loss_dict['w_mil']:.6f}",
                    f"{_ppl:.4f}",
                    f"{_lr:.8f}",
                    f"{loss_dict.get('loss_kd', 0.0):.6f}",
                ])
                if global_step % 100 == 0:
                    _train_csv_f.flush()

            scheduler.step()

        t_train_end = time.time()
        elapsed_train = t_train_end - t_epoch_begin
        print(f"\n[Epoch {epoch}] 训练部分耗时 {elapsed_train:.1f}s ({elapsed_train/60:.1f} min)")

        val_metrics = evaluate_epoch(
            model, val_loader, device, prefix="Val",
            teacher_cache=teacher_cache, kd_weight=KD_WEIGHT,
        )
        print(f"Epoch {epoch} Val 评估完成 (用于 best epoch 判断)")

        if args.skip_train_eval:
            train_metrics = {}
            print(f"Epoch {epoch} 已按 --skip-train-eval 跳过 Train 评估")
        else:
            train_metrics = evaluate_epoch(
                model, train_loader, device, prefix="Train",
                teacher_cache=teacher_cache, kd_weight=KD_WEIGHT,
            )
            last_train_metrics = train_metrics
            print(f"Epoch {epoch} Train 评估完成")

        is_last_epoch = (epoch == config.epochs - 1)
        if is_last_epoch and args.gen_eval_batches > 0:
            text_metrics = evaluate_with_generate(
                model, val_loader, device, processor,
                prefix="Val", max_batches=args.gen_eval_batches,
            )
            val_metrics.update(text_metrics)
            print(f"Epoch {epoch} Generate 文本评估完成, 新增 {len(text_metrics)} 个指标")
        elif is_last_epoch:
            print(f"Epoch {epoch} 已按 --gen-eval-batches=0 跳过 Generate 文本评估")

        if is_last_epoch and zeroshot_tags:
            zeroshot_metrics = evaluate_zeroshot_tags(
                model, val_loader, device, processor,
                zeroshot_tags, lang_source=args.lang_source,
            )
            val_metrics.update(zeroshot_metrics)
            print(f"Epoch {epoch} 零样本标签评估完成, 新增 {len(zeroshot_metrics)} 个指标")

        def _make_table(metrics_dict, title):
            rows = []
            for k in sorted(metrics_dict.keys()):
                v = metrics_dict[k]
                if isinstance(v, (float, np.floating)):
                    rows.append([k, f"{float(v):.6f}"])
                else:
                    rows.append([k, str(v)])
            return swanlab.Table(columns=["metric", "value"], data=rows)

        if train_metrics:
            swanlab.log({"Train_Metrics_Table": _make_table(train_metrics, "Train")})
        swanlab.log({"Val_Metrics_Table": _make_table(val_metrics, "Val")})

        def _g(d, k, default=""):
            v = d.get(k, default)
            return f"{float(v):.6f}" if isinstance(v, (float, np.floating)) else v

        _metrics_w.writerow([
            epoch,
            _g(val_metrics, "Val_Total_RMSE"), _g(val_metrics, "Val_Total_MAE"),
            _g(val_metrics, "Val_ImageMean_Total_RMSE"), _g(val_metrics, "Val_ImageMean_Total_MAE"),
            _g(val_metrics, "Val_ImageMedian_Total_RMSE"), _g(val_metrics, "Val_ImageMedian_Total_MAE"),
            _g(val_metrics, "Val_Perplexity"),
            _g(val_metrics, "Val_Avg_Attr_ACC"), _g(val_metrics, "Val_Avg_Attr_QWK"),
            _g(val_metrics, "Val_mil/spatial_std"), _g(val_metrics, "Val_mil/attr_corr"),
            _g(train_metrics, "Train_Total_RMSE"), _g(train_metrics, "Train_Total_MAE"),
            _g(train_metrics, "Train_Perplexity"),
            _g(train_metrics, "Train_Avg_Attr_ACC"), _g(train_metrics, "Train_Avg_Attr_QWK"),
            _g(train_metrics, "Train_mil/spatial_std"), _g(train_metrics, "Train_mil/attr_corr"),
        ])
        _metrics_f.flush()

        if is_last_epoch and args.dump_gen_batches > 0:
            epoch_csv_log_path = os.path.join(LOG_DIR, f"epoch_{epoch}_details.csv")
            _dump_epoch_predictions(
                model, val_loader, device, processor, full_dataset,
                val_dataset.indices,
                epoch_csv_log_path, epoch_log_path, epoch,
                max_batches=args.dump_gen_batches,
            )
        elif is_last_epoch:
            print(f"Epoch {epoch} 已按 --dump-gen-batches=0 跳过预测明细生成")

        epoch_score = val_metrics.get(checkpoint_metric_key)
        if epoch_score is None or not np.isfinite(epoch_score):
            raise RuntimeError(
                f"无法用 {checkpoint_metric_key} 选择 checkpoint，"
                f"实际指标中该项为 {epoch_score!r}"
            )
        if epoch_score < best_epoch_score:
            best_epoch_score = epoch_score
            best_epoch_idx = epoch
            if SAVE_WEIGHTS:
                best_ckpt_path = os.path.join(CHECKPOINT_DIR, "best_lora_adapter")
                base_model.save_pretrained(best_ckpt_path)
                processor.save_pretrained(best_ckpt_path)
                custom_state_dict = {
                    key: value for key, value in model.state_dict().items()
                    if not key.startswith(("qwen", "_vlm", "_vision"))
                }
                torch.save(
                    custom_state_dict,
                    os.path.join(best_ckpt_path, "custom_heads.pt"),
                )
                torch.save({
                    "epoch": epoch,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "loss": last_loss_dict["loss_total"] if last_loss_dict else None
                }, os.path.join(CHECKPOINT_DIR, "best_optimizer.pt"))
                print(
                    f"Epoch {epoch} 新 best epoch "
                    f"({checkpoint_metric_key}={epoch_score:.4f}), 权重已保存到 {best_ckpt_path}"
                )
            else:
                skip_reason = "SMALL 模式" if IS_SMALL else "--no-save"
                print(
                    f"Epoch {epoch} 新 best epoch "
                    f"({checkpoint_metric_key}={epoch_score:.4f}) [{skip_reason} 不保存权重]"
                )

        if SAVE_WEIGHTS:
            periodic_ckpt_path = os.path.join(CHECKPOINT_DIR, f"epoch_{epoch}_lora_adapter")
            base_model.save_pretrained(periodic_ckpt_path)
            processor.save_pretrained(periodic_ckpt_path)
            custom_state_dict = {
                key: value for key, value in model.state_dict().items()
                if not key.startswith(("qwen", "_vlm", "_vision"))
            }
            torch.save(
                custom_state_dict,
                os.path.join(periodic_ckpt_path, "custom_heads.pt"),
            )
            torch.save({
                "epoch": epoch,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "loss": last_loss_dict["loss_total"] if last_loss_dict else None
            }, os.path.join(CHECKPOINT_DIR, "latest_optimizer.pt"))

    if not IS_SMALL:
        run_record["end_time"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        run_record["best_epoch"] = best_epoch_idx
        run_record["best_metrics"] = {checkpoint_metric_key: best_epoch_score}
        with open(os.path.join(LOG_DIR, "run_summary.json"), "w", encoding="utf-8") as f:
            json.dump(run_record, f, indent=2, ensure_ascii=False)

        with open(mapping_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        if 0 <= record_line_idx < len(lines):
            lines[record_line_idx] = json.dumps(run_record, ensure_ascii=False) + "\n"
        else:
            lines.append(json.dumps(run_record, ensure_ascii=False) + "\n")
        with open(mapping_path, "w", encoding="utf-8") as f:
            f.writelines(lines)

    _train_csv_f.close()
    _metrics_f.close()
    swanlab.finish()

    print(f"\n训练完成! {'[SMALL 模式]' if IS_SMALL else ''}")
    print(f"  权重目录: {CHECKPOINT_DIR}")
    print(f"  日志目录: {LOG_DIR}")
    print(f"  Vision Cache: {args.vision_cache}")
    print(f"  Best Epoch: {best_epoch_idx} ({checkpoint_metric_key}={best_epoch_score:.4f})")
    if not SAVE_WEIGHTS:
        print(f"  权重保存: 已跳过")
    if not IS_SMALL:
        print(f"  映射文件: {mapping_path}")


def _dump_epoch_predictions(model, dataloader, device, processor, full_dataset, indices,
                            csv_path, jsonl_path, epoch, max_batches=None):
    import csv
    model.eval()
    torch.cuda.empty_cache()
    rows = []
    local_start = 0
    has_cache = False

    with torch.no_grad(), open(jsonl_path, "a", encoding="utf-8") as jsonl_f:
        for batch_idx, (inputs, labels, scores, has_defect, raw_prompts, raw_images,
                        p_embeds, p_grid, dim_names, tag_names, image_names,
                        lang_ids, lang_mask) in enumerate(dataloader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            if p_embeds is not None:
                has_cache = True

            batch_size = scores.size(0)
            local_indices = list(range(local_start, local_start + batch_size))
            local_start += batch_size

            inputs_gpu = {k: v.to(device) for k, v in inputs.items()}
            scores_gpu = scores.to(device)
            labels_gpu = labels.to(device)
            p_embeds_d, p_grid_d = _move_precomputed(p_embeds, p_grid, device)
            dim_indices = SketchStage1Model.dims_to_channel_indices(dim_names)
            tag_indices = SketchStage1Model.tags_to_indices(tag_names)
            lang_ids = lang_ids.to(device)
            lang_mask = lang_mask.to(device)

            _, loss_dict = model(
                inputs=inputs_gpu, labels=labels_gpu, scores=scores_gpu,
                precomputed_embeds=p_embeds_d, precomputed_grid=p_grid_d,
                dim_indices=dim_indices, tag_indices=tag_indices,
                lang_ids=lang_ids, lang_mask=lang_mask,
            )

            pred_scores = loss_dict['pred_scores'].float().cpu().numpy()
            mil_maps = loss_dict['mil_heatmaps'].float().cpu().numpy()
            target_scores = scores.float().numpy()

            ref_texts = [
                processor.tokenizer.decode(labels[j][labels[j] != -100], skip_special_tokens=True)
                for j in range(batch_size)
            ]

            del inputs_gpu, scores_gpu, labels_gpu, loss_dict
            torch.cuda.empty_cache()

            gen_messages = [
                [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]}]
                for p in raw_prompts
            ]
            gen_texts_list = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in gen_messages]

            if has_cache:
                gen_inputs = processor(text=gen_texts_list, padding=True, return_tensors="pt")
                gen_inputs = _expand_cached_image_placeholders(
                    gen_inputs, p_embeds, processor
                )
            else:
                gen_inputs = processor(text=gen_texts_list, images=raw_images, padding=True, return_tensors="pt")
            gen_inputs_gpu = {k: v.to(device) for k, v in gen_inputs.items()}

            if has_cache:
                gen_p_embeds_d, gen_p_grid_d = _move_precomputed(p_embeds, p_grid, device)
                gen_ids, _ = model.generate(
                    inputs=gen_inputs_gpu, max_new_tokens=256, skip_score=True,
                    precomputed_embeds=gen_p_embeds_d, precomputed_grid=gen_p_grid_d,
                    dim_indices=dim_indices, tag_indices=tag_indices,
                    lang_ids=lang_ids, lang_mask=lang_mask,
                )
            else:
                gen_ids, _ = model.generate(
                    inputs=gen_inputs_gpu, max_new_tokens=256, skip_score=True,
                    dim_indices=dim_indices, tag_indices=tag_indices,
                    lang_ids=lang_ids, lang_mask=lang_mask,
                )

            gen_texts_list2 = [
                processor.tokenizer.decode(gen_ids[i], skip_special_tokens=True)
                for i in range(gen_ids.size(0))
            ]

            for b in range(batch_size):
                global_idx = indices[local_indices[b]]
                row = full_dataset.data.iloc[global_idx]
                if str(row['图像名称']) != str(image_names[b]):
                    raise RuntimeError(
                        "预测导出中的 Dataset 索引与 batch 图像名不一致: "
                        f"index={global_idx}, dataset={row['图像名称']!r}, batch={image_names[b]!r}"
                    )

                entry = {
                    "epoch": int(epoch),
                    "sample_idx": int(global_idx),
                    "image_name": str(row['图像名称']),
                    "dimension": str(row['dimension']),
                    "tag": str(row['tag']),
                    "has_defect": int(has_defect[b].item()),
                    "target_total": float(target_scores[b, 0]),
                    "target_attr": float(target_scores[b, 1]),
                    "pred_total": float(pred_scores[b, 0]),
                    "pred_attr": float(pred_scores[b, 1]),
                    "mil_mean": float(mil_maps[b].mean()),
                    "ref_text": ref_texts[b],
                    "gen_text": gen_texts_list2[b]
                }
                rows.append(entry)
                jsonl_f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        header = ["epoch", "sample_idx", "image_name", "dimension", "tag", "has_defect",
                  "target_total", "pred_total", "target_attr", "pred_attr",
                  "mil_mean", "ref_text", "gen_text"]
        writer.writerow(header)

        for row in rows:
            writer.writerow([
                row["epoch"], row["sample_idx"], row["image_name"],
                row["dimension"], row["tag"], row["has_defect"],
                f"{row['target_total']:.2f}", f"{row['pred_total']:.2f}",
                f"{row['target_attr']:.2f}", f"{row['pred_attr']:.2f}",
                f"{row['mil_mean']:.4f}", row["ref_text"], row["gen_text"]
            ])

    scope = "全量" if max_batches is None else f"抽样前 {max_batches} batch"
    print(f"  → epoch_{epoch}_details.csv ({scope}) 已写入 {len(rows)} 条样本 → {csv_path}")

    N_PRINT = min(40, len(rows))
    print(f"\n  {'='*88}")
    print(f"  样本级预测对齐 (epoch={epoch}, 前 {N_PRINT}/{len(rows)} 条)")
    print(f"  {'='*88}")
    print(f"  {'idx':>4} {'图片名':<20} {'维度':<4} {'缺陷':>3} | {'T_tot':>6} {'P_tot':>6} | "
          f"{'T_attr':>6} {'P_attr':>6} | {'mil':>6}")
    print(f"  {'-'*88}")
    for i in range(N_PRINT):
        r = rows[i]
        print(f"  {i:>4} {r['image_name'][:20]:<20} {r['dimension']:<4} {r['has_defect']:>3} | "
              f"{r['target_total']:>6.2f} {r['pred_total']:>6.2f} | "
              f"{r['target_attr']:>6.2f} {r['pred_attr']:>6.2f} | {r['mil_mean']:>6.4f}")
    print(f"  {'='*88}\n")

    model.train()


if __name__ == "__main__":
    main()