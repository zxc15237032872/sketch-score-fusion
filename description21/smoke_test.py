"""
smoke_test.py — SGIN + Qwen2.5-VL 双模型融合架构冒烟测试。

与 skills/smoke-test/SKILL.md 的 13 项检查一一对应：

    1  Dataset collate 返回值（15 个字段契约 + 形状）
    2  Vision cache 完整性（图片名 / embedding 行数 / grid_thw）
    3  <|image_pad|> 展开（占位符数 == merger patch 数）
    4  MIL 单尺度兼容（text query、conv/tag_key 形状、合成 forward）
    5  Language query 梯度（3584→256 投影层被更新）
    6  Tag 条件化热图（[B,1,16,16]、非塌缩熵）
    7  MIL logits 形状（pool_logit 输出 [B]）
    8  训练反向传播（loss.backward 不报错、五通道 + LoRA + SGIN 梯度）
    9  Val 跨 batch 聚合（指标有限、行数正确）
    10 生成评分位置（label 边界 + 生成闭环）
    11 预测明细落盘（JSONL UTF-8 往返）
    12  Custom heads 可序列化（五模块 + mil_pos_weight）
    13  无泄露（打乱答案区 token 后评分/描述 embedding 不变）

用法（远程服务器）：
    python smoke_test.py --vision-cache "$CACHE_PATH" \
        --steps 3 --eval-batches 4 --gen-batches 1
    python smoke_test.py --steps 1 --eval-batches 1 --skip-gen    # 无 cache 快验

通过：打印 "SMOKE TEST PASSED"；任一 FAIL：打印 "SMOKE TEST FAILED" 并退出码 1。
不写正式 checkpoint；中间产物全部落在临时目录（--keep-temp 可保留）。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

import train_fusion as T
from fusion_framework import (
    DATASET_ATTR_ORDER,
    DEFAULT_IM_START_TOKEN_ID,
    DEFAULT_IMAGE_PAD_TOKEN_ID,
    SketchFusionFramework,
)
from sketch_fusion_dataset import SketchFusionDataset


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# CLI：字段与 SKILL.md 保持一致，内部翻译成 train_fusion.parse_args
# ---------------------------------------------------------------------------

def parse_smoke_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="融合架构冒烟测试（13 项）")
    parser.add_argument("--vision-cache", default=os.environ.get("CACHE_PATH"),
                        help="预提取 vision cache；默认读 CACHE_PATH")
    parser.add_argument("--no-cache", action="store_true",
                        help="忽略 vision cache，走在线视觉编码路径")
    parser.add_argument("--csv", default=os.environ.get(
        "CSV_PATH", "005sketch_stage1_per_defect_train_002.csv"
    ))
    parser.add_argument("--all-csv", default=None,
                        help="不传时沿用 train_fusion 的默认查找逻辑")
    parser.add_argument("--img-dir", default=os.environ.get("IMAGE_DIR"))
    parser.add_argument("--model-dir", default=os.environ.get("MODEL_DIR"))
    parser.add_argument("--sgin-root", default=T.DEFAULT_SGIN_ROOT)
    parser.add_argument("--ssl-backbone", default=T.DEFAULT_SSL_BACKBONE)
    parser.add_argument("--steps", type=int, default=3,
                        help="训练 step 数（真实 train_one_epoch 链路）")
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--gen-batches", type=int, default=1)
    parser.add_argument("--skip-gen", action="store_true",
                        help="跳过生成评估（检查 10 的生成部分记 SKIP）")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--merge-size", type=int, default=2)
    parser.add_argument("--lang-source", choices=("tag", "tag_dim", "prompt"),
                        default="tag")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--keep-temp", action="store_true",
                        help="保留临时目录（默认结束后删除）")
    args = parser.parse_args(argv)

    if not args.img_dir:
        parser.error("必须提供 --img-dir（或设置 IMAGE_DIR）")
    if not args.model_dir:
        parser.error("必须提供 --model-dir（或设置 MODEL_DIR）")
    if args.steps < 1:
        parser.error("--steps 必须 >= 1")
    if args.eval_batches < 1:
        parser.error("--eval-batches 必须 >= 1")
    if args.gen_batches < 0:
        parser.error("--gen-batches 必须 >= 0")
    if args.batch_size < 1:
        parser.error("--batch-size 必须 >= 1")
    if args.folds < 2:
        parser.error("--folds 必须 >= 2")
    if not (0 <= args.fold < args.folds):
        parser.error(f"--fold 必须在 [0, {args.folds}) 内")
    if args.vision_cache and not args.no_cache and not os.path.exists(args.vision_cache):
        parser.error(f"vision cache 不存在: {args.vision_cache}")
    if not os.path.exists(args.model_dir):
        parser.error(f"Qwen 模型目录不存在: {args.model_dir}")
    if not os.path.exists(args.ssl_backbone):
        parser.error(f"SketchSiam backbone 不存在: {args.ssl_backbone}")

    args.temp_dir = tempfile.mkdtemp(prefix="fusion_smoke_")
    return args


def to_train_argv(cli: argparse.Namespace) -> List[str]:
    argv = [
        "--csv", cli.csv,
        "--img-dir", cli.img_dir,
        "--model-dir", cli.model_dir,
        "--sgin-root", cli.sgin_root,
        "--ssl-backbone", cli.ssl_backbone,
        "--batch-size", str(cli.batch_size),
        "--fold", str(cli.fold),
        "--folds", str(cli.folds),
        "--lora-rank", str(cli.lora_rank),
        "--merge-size", str(cli.merge_size),
        "--lang-source", cli.lang_source,
        "--seed", str(cli.seed),
        "--num-workers", str(cli.num_workers),
        "--max-new-tokens", str(cli.max_new_tokens),
        "--output-dir", os.path.join(cli.temp_dir, "runs"),
        "--no-swanlab",
        "--smoke-steps", str(cli.steps),
        "--smoke-eval-batches", str(cli.eval_batches),
        "--gen-eval-batches", "0" if cli.skip_gen else str(cli.gen_batches),
        "--dump-gen-batches", "0",
    ]
    if cli.all_csv:
        argv += ["--all-csv", cli.all_csv]
    if cli.vision_cache and not cli.no_cache:
        argv += ["--vision-cache", cli.vision_cache]
    else:
        argv += ["--vision-cache", ""]
    return argv


# ---------------------------------------------------------------------------
# 检查运行器
# ---------------------------------------------------------------------------

class CheckRunner:
    def __init__(self) -> None:
        self.results: List[Dict[str, Any]] = []

    def run(self, index: int, name: str, fn: Callable[[], Optional[str]]) -> None:
        start = time.time()
        print(f"[{index:02d}] {name} ... ", end="", flush=True)
        try:
            detail = fn()
        except SkipCheck as exc:
            elapsed = time.time() - start
            print(f"SKIP | {exc}")
            self.results.append({"index": index, "name": name,
                                 "status": "SKIP", "seconds": elapsed})
            return
        except CheckFailure as exc:
            elapsed = time.time() - start
            print("FAIL")
            print(f"      {exc}")
            self.results.append({"index": index, "name": name,
                                 "status": "FAIL", "seconds": elapsed})
            return
        except Exception:
            elapsed = time.time() - start
            print("FAIL")
            print(traceback.format_exc())
            self.results.append({"index": index, "name": name,
                                 "status": "FAIL", "seconds": elapsed})
            return
        elapsed = time.time() - start
        suffix = f" | {detail}" if detail else ""
        print(f"PASS ({elapsed:.1f}s){suffix}")
        self.results.append({"index": index, "name": name,
                             "status": "PASS", "seconds": elapsed})

    def skip(self, index: int, name: str, reason: str) -> None:
        print(f"[{index:02d}] {name} ... SKIP | {reason}")
        self.results.append({"index": index, "name": name,
                             "status": "SKIP", "seconds": 0.0})

    def summary(self) -> bool:
        print("\n" + "=" * 72)
        for item in self.results:
            print(f"  [{item['index']:02d}] {item['status']:<4} "
                  f"{item['seconds']:6.1f}s  {item['name']}")
        failed = [item for item in self.results if item["status"] == "FAIL"]
        skipped = [item for item in self.results if item["status"] == "SKIP"]
        print("=" * 72)
        if failed:
            print(f"SMOKE TEST FAILED（{len(failed)} 项失败）")
            return False
        note = f"，{len(skipped)} 项跳过" if skipped else ""
        print(f"SMOKE TEST PASSED（{len(self.results) - len(skipped)} 项通过{note}）")
        return True


# ---------------------------------------------------------------------------
# 环境构建
# ---------------------------------------------------------------------------

def build_env(cli: argparse.Namespace, targs: argparse.Namespace) -> Dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("冒烟测试需要 CUDA GPU（SGIN + Qwen2.5-VL）")
    device = torch.device("cuda")
    T.set_seed(targs.seed)

    sgin_transform = T.transforms.Compose([
        T.transforms.Grayscale(num_output_channels=1),
        T.transforms.Resize((224, 224)),
        T.transforms.ToTensor(),
        T.transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    dataset = SketchFusionDataset(
        img_dir=targs.img_dir,
        csv_file=targs.csv,
        vision_cache_path=targs.vision_cache,
        transform=None,
        sgin_transform=sgin_transform,
    )
    df, train_idx, val_idx = T.build_splits(
        targs.csv, targs.all_csv, targs.fold, targs.folds, targs.seed
    )
    if len(df) != len(dataset):
        raise RuntimeError(
            f"CSV 行数 {len(df)} != dataset 长度 {len(dataset)}"
        )

    tag_vocab = T.build_tag_vocab(df)
    pos_weights = T.calculate_tag_pos_weights(
        df, train_idx, tag_vocab,
        smoothing=targs.mil_pos_weight_smoothing,
        max_pos_weight=targs.mil_pos_weight_max,
    )

    processor, vlm_model = T.build_vlm(targs, device)
    sgin_model = T.build_sgin(targs, device)

    text_config = getattr(vlm_model.config, "text_config", None)
    d_vl = int(getattr(text_config, "hidden_size", 0) or 0)
    if d_vl <= 0:
        raise AttributeError("无法从 Qwen config 读取 text hidden_size")
    d_sgin = int(getattr(sgin_model, "reasoning_dim", 512))

    loss_cfg = {
        "lambda_attr": targs.lambda_attr,
        "lambda_total": targs.lambda_total,
        "lambda_mil": targs.lambda_mil,
        "kd_weight": targs.kd_weight,
        "lambda_align": targs.lambda_align,
        "lambda_router": targs.lambda_router,
        "lambda_desc": targs.lambda_desc,
        "lambda_rreg": targs.lambda_rreg,
    }
    model = SketchFusionFramework(
        sgin_model,
        vlm_model,
        d_sgin=d_sgin,
        d_vl=d_vl,
        num_attrs=len(DATASET_ATTR_ORDER),
        num_tags=len(tag_vocab),
        merge_size=targs.merge_size,
        freeze_sgin=targs.freeze_sgin,
        freeze_vision_encoder=True,
        loss_cfg=loss_cfg,
    )
    model.set_tag_vocab(list(tag_vocab.keys()), pos_weights)
    model.to(device)

    train_collator = T.FusionCollator(
        processor, lang_source=targs.lang_source, generation=False,
        lang_max_length=targs.lang_max_length,
    )
    gen_collator = T.FusionCollator(
        processor, lang_source=targs.lang_source, generation=True,
        lang_max_length=targs.lang_max_length,
    )

    smoke_train_idx = train_idx[: max(targs.batch_size * targs.smoke_steps,
                                      targs.batch_size)]
    loader_generator = torch.Generator()
    loader_generator.manual_seed(targs.seed)
    train_loader = DataLoader(
        Subset(dataset, smoke_train_idx.tolist()),
        batch_size=targs.batch_size, shuffle=True,
        num_workers=targs.num_workers, collate_fn=train_collator,
        pin_memory=True, drop_last=False,
        worker_init_fn=T.seed_worker, generator=loader_generator,
    )
    val_loader = DataLoader(
        Subset(dataset, val_idx.tolist()),
        batch_size=targs.batch_size, shuffle=False,
        num_workers=targs.num_workers, collate_fn=train_collator,
        pin_memory=True, drop_last=False,
        worker_init_fn=T.seed_worker,
    )
    gen_loader = DataLoader(
        Subset(dataset, val_idx.tolist()),
        batch_size=targs.batch_size, shuffle=False,
        num_workers=targs.num_workers, collate_fn=gen_collator,
        pin_memory=True, drop_last=False,
        worker_init_fn=T.seed_worker,
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=targs.lr, weight_decay=targs.weight_decay,
    )
    total_steps = max(1, int(targs.smoke_steps))
    scheduler = T.build_scheduler(
        optimizer, total_steps, targs.warmup_ratio, targs.scheduler_type
    )

    return {
        "cli": cli,
        "targs": targs,
        "device": device,
        "dataset": dataset,
        "df": df,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "tag_vocab": tag_vocab,
        "pos_weights": pos_weights,
        "processor": processor,
        "tokenizer": processor.tokenizer,
        "model": model,
        "train_collator": train_collator,
        "gen_collator": gen_collator,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "gen_loader": gen_loader,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "d_vl": d_vl,
        "d_sgin": d_sgin,
        "lang_proj_before": model.mil.lang_encoder.proj_in.weight.detach().clone(),
    }

# ---------------------------------------------------------------------------
# 检查 1：Dataset collate 返回值
# ---------------------------------------------------------------------------

def check_collate(env: Dict[str, Any]) -> str:
    df = env["df"]
    batch = next(iter(env["train_loader"]))
    env["first_batch"] = batch

    required = (
        "input_ids", "attention_mask", "scores", "has_defect", "sgin_images",
        "vision_embeds", "vision_grid_thw", "pixel_values", "image_grid_thw",
        "lang_ids", "lang_mask", "tag_names", "image_names", "dim_names",
        "prompts", "target_texts", "group_ids",
    )
    missing = [key for key in required if key not in batch]
    if missing:
        raise KeyError(f"collate 缺少字段: {missing}")

    bsz = len(batch["image_names"])
    scores = batch["scores"]
    if tuple(scores.shape) != (bsz, 7):
        raise ValueError(f"scores 形状 {tuple(scores.shape)} != ({bsz}, 7)")
    sgin_images = batch["sgin_images"]
    if tuple(sgin_images.shape) != (bsz, 1, 224, 224):
        raise ValueError(
            f"sgin_images 形状 {tuple(sgin_images.shape)} != ({bsz}, 1, 224, 224)"
        )
    for key in ("input_ids", "attention_mask", "lang_ids", "lang_mask"):
        if batch[key].dim() != 2 or batch[key].size(0) != bsz:
            raise ValueError(f"{key} 形状异常: {tuple(batch[key].shape)}")
    if len(batch["tag_names"]) != bsz or len(batch["group_ids"]) != bsz:
        raise ValueError("tag_names / group_ids 长度与 batch 不一致")

    if tuple(DATASET_ATTR_ORDER) != (
        "composition", "light", "texture", "structure", "appeal"
    ):
        raise ValueError(f"DATASET_ATTR_ORDER 意外变化: {DATASET_ATTR_ORDER}")

    name0 = str(batch["image_names"][0])
    tag0 = str(batch["tag_names"][0])
    rows = df[(df["图像名称"].astype(str) == name0)
              & (df["tag"].astype(str) == tag0)]
    if len(rows) == 0:
        raise KeyError(f"CSV 中找不到 ({name0}, {tag0})")
    cols = ["total_score", "composition_score", "light_score",
            "texture_score", "structure_score", "appeal_score", "has_defect"]
    expected = rows.iloc[0][cols].astype(float).to_numpy()
    got = scores[0].float().cpu().numpy()
    if not np.allclose(got, expected, atol=1e-4):
        raise ValueError(f"score 向量与 CSV 不一致: got {got}, expected {expected}")

    cache_note = "cache" if batch["vision_embeds"] is not None else "online"
    return f"B={bsz}, vision={cache_note}, scores {tuple(scores.shape)}"


# ---------------------------------------------------------------------------
# 检查 2：Vision cache 完整性
# ---------------------------------------------------------------------------

def check_vision_cache(env: Dict[str, Any]) -> str:
    cli = env["cli"]
    dataset = env["dataset"]
    cache = getattr(dataset, "_vision_cache", None)
    if cli.no_cache:
        raise SkipCheck("--no-cache：在线视觉编码路径，无 cache 可校验")
    if cache is None:
        raise CheckFailure("未加载 vision cache（路径为空？）")

    merge = int(env["targs"].merge_size)
    d_vl = int(env["d_vl"])
    df = env["df"]
    names = [str(v) for v in df["图像名称"].unique().tolist()]
    missing = [name for name in names if name not in cache]
    if missing:
        raise CheckFailure(
            f"{len(missing)}/{len(names)} 张图不在 cache，例如 {missing[:5]}"
        )

    grids: set = set()
    for name in names:
        entry = cache[name]
        grid = entry["grid_thw"].reshape(-1)
        embeds = entry["embeds"]
        if grid.numel() != 3:
            raise CheckFailure(f"{name}: grid_thw 不是 3 个元素: {grid.tolist()}")
        _, h, w = (int(v) for v in grid.tolist())
        expected = (h // merge) * (w // merge)
        if embeds.dim() != 2 or embeds.size(0) != expected:
            raise CheckFailure(
                f"{name}: embeds {tuple(embeds.shape)} != 期望 ({expected}, D)"
            )
        if embeds.size(1) != d_vl:
            raise CheckFailure(f"{name}: embed 维度 {embeds.size(1)} != {d_vl}")
        if not torch.isfinite(embeds[:8].float()).all():
            raise CheckFailure(f"{name}: embed 前 8 行存在 NaN/Inf")
        grids.add((h // merge, w // merge))
    if grids != {(16, 16)}:
        raise CheckFailure(f"merger 网格不是统一的 16×16: {sorted(grids)}")
    return f"{len(names)} 张图, grid 16×16, D={d_vl}"


# ---------------------------------------------------------------------------
# 检查 3：<|image_pad|> 展开
# ---------------------------------------------------------------------------

def check_placeholder_expand(env: Dict[str, Any]) -> str:
    batch = env.get("first_batch") or next(iter(env["train_loader"]))
    collator = env["train_collator"]
    pad_id = int(collator.pad_token_id)
    image_pad = int(collator.image_pad_token_id)
    embeds = batch["vision_embeds"]
    ids = batch["input_ids"]
    mask = batch["attention_mask"]

    if embeds is not None:
        for i in range(ids.size(0)):
            count = int(((ids[i] == image_pad) & (mask[i] == 1)).sum())
            expected = int(embeds[i].size(0))
            if count != expected:
                raise CheckFailure(
                    f"样本 {i}: 占位符 {count} != patch 数 {expected}"
                )
        real_note = f"B={ids.size(0)}, 每样本占位符 == patch 数"
    else:
        real_note = "无 cache（在线编码路径）, 仅单元测试"

    # 单元测试：1 → N 展开
    one = torch.tensor([[DEFAULT_IM_START_TOKEN_ID, image_pad, 100]])
    one_mask = torch.ones_like(one)
    emb = [torch.zeros(7, env["d_vl"])]
    out_ids, out_mask = T.expand_image_placeholders(
        one, one_mask, emb, pad_id, "right", image_pad,
    )
    if int((out_ids[0] == image_pad).sum()) != 7:
        raise CheckFailure("1→7 展开后占位符数量不是 7")
    if out_ids.size(1) != 9 or int(out_mask.sum()) != 9:
        raise CheckFailure(
            f"展开后长度 {out_ids.size(1)} / mask {int(out_mask.sum())} != 9"
        )

    # 单元测试：占位符数与 patch 数不一致必须报错
    two = torch.tensor([[DEFAULT_IM_START_TOKEN_ID, image_pad, image_pad, 100]])
    try:
        T.expand_image_placeholders(
            two, torch.ones_like(two), emb, pad_id, "right", image_pad,
        )
    except ValueError:
        pass
    else:
        raise CheckFailure("占位符数不匹配时未抛 ValueError")

    return real_note


# ---------------------------------------------------------------------------
# 检查 4：MIL 单尺度兼容（text query）
# ---------------------------------------------------------------------------

def check_mil_module(env: Dict[str, Any]) -> str:
    model: SketchFusionFramework = env["model"]
    device = env["device"]
    mil = model.mil
    inner = mil.mil
    d_vl = int(env["d_vl"])

    if getattr(inner, "tag_query_mode", None) != "text":
        raise CheckFailure(
            f"tag_query_mode={getattr(inner, 'tag_query_mode', None)} != text"
        )
    conv_shape = tuple(inner.conv.weight.shape)
    if conv_shape != (4, d_vl, 1, 1):
        raise CheckFailure(f"conv 权重形状 {conv_shape} != (4, {d_vl}, 1, 1)")
    key_shape = tuple(inner.tag_key.weight.shape)
    if key_shape != (256, d_vl, 1, 1):
        raise CheckFailure(f"tag_key 权重形状 {key_shape} != (256, {d_vl}, 1, 1)")

    dtype = next(mil.parameters()).dtype
    patches = [torch.randn(256, d_vl, device=device, dtype=dtype)]
    grid = torch.tensor([[1, 32, 32]], device=device)
    lang_embeds = torch.randn(1, 5, d_vl, device=device, dtype=dtype)
    lang_mask = torch.ones(1, 5, device=device, dtype=torch.long)
    with torch.no_grad():
        out = mil(patches, grid, lang_embeds, lang_mask)
    logits = out["logits"]
    heatmaps = out["heatmaps"]
    if tuple(logits.shape) != (1,):
        raise CheckFailure(f"合成 forward logits 形状 {tuple(logits.shape)} != (1,)")
    if len(heatmaps) != 1 or tuple(heatmaps[0].shape) != (1, 1, 16, 16):
        raise CheckFailure(
            f"合成 forward heatmap 形状异常: "
            f"{[tuple(h.shape) for h in heatmaps]}"
        )
    if not torch.isfinite(logits).all():
        raise CheckFailure("合成 forward logits 存在 NaN/Inf")
    return f"text query, conv {conv_shape}, 合成 16×16 forward OK"


class SkipCheck(Exception):
    """当前环境不适用（例如 --no-cache / --skip-gen）。"""


class CheckFailure(AssertionError):
    """检查项失败。"""


# ---------------------------------------------------------------------------
# 共享：一次真实 forward + backward（供检查 5/6/7/8 使用）
# ---------------------------------------------------------------------------

def run_manual_step(env: Dict[str, Any]) -> None:
    model: SketchFusionFramework = env["model"]
    device = env["device"]
    targs = env["targs"]
    collator = env["train_collator"]

    batch = next(iter(env["train_loader"]))
    env["step_batch"] = batch
    batch_m = T.materialize_batch(
        batch, model, device, collator.pad_token_id,
        collator.padding_side, collator.image_pad_token_id,
    )

    model.train()
    with T.autocast_context(device, bool(targs.amp)):
        out = model(batch_m, compute_generation=True)
        loss = out["loss"]
    if not torch.isfinite(loss.detach()):
        raise CheckFailure(f"loss 非有限值: {out['loss_terms']}")
    bad_terms = {
        key: value for key, value in out["loss_terms"].items()
        if not np.isfinite(value)
    }
    if bad_terms:
        raise CheckFailure(f"loss 分项存在 NaN/Inf: {bad_terms}")

    loss.backward()

    def collect(module) -> List[float]:
        if module is None:
            return []
        return [
            float(param.grad.detach().float().norm())
            for param in module.parameters()
            if param.grad is not None
        ]

    env["grad_norms"] = {
        prefix: collect(getattr(model, prefix, None))
        for prefix in T.FUSION_STATE_PREFIXES
    }
    env["lora_grad_norms"] = [
        float(param.grad.detach().float().norm())
        for name, param in model.named_parameters()
        if "lora_" in name and param.grad is not None
    ]
    env["sgin_grad_norms"] = [
        float(param.grad.detach().float().norm())
        for param in model.sgin_branch.sgin.parameters()
        if param.grad is not None
    ]
    env["lang_grad_norms"] = (
        collect(model.mil.lang_encoder.proj_in)
        + collect(model.mil.lang_encoder.proj_out)
    )
    env["step_out"] = out
    env["step_batch_m"] = batch_m
    model.zero_grad(set_to_none=True)


# ---------------------------------------------------------------------------
# 检查 5：Language query 梯度
# ---------------------------------------------------------------------------

def check_lang_query_grads(env: Dict[str, Any]) -> str:
    if "step_out" not in env:
        run_manual_step(env)
    model: SketchFusionFramework = env["model"]
    encoder = model.mil.lang_encoder
    shapes = []
    for name in ("proj_in", "proj_out"):
        module = getattr(encoder, name, None)
        if module is None:
            raise CheckFailure(f"LanguageQueryEncoder 缺少 {name}")
        weight = next(module.parameters())
        shapes.append((name, tuple(weight.shape)))
    expected_in = (env["d_vl"], 256)
    if shapes[0][1] != expected_in:
        raise CheckFailure(f"proj_in 形状 {shapes[0][1]} != {expected_in}")

    norms = env["lang_grad_norms"]
    if not norms or max(norms) <= 0.0:
        raise CheckFailure(
            f"language query 投影层无梯度: {norms[:8]}"
        )
    return f"proj_in {shapes[0][1]}, grad norm max={max(norms):.2e}"


# ---------------------------------------------------------------------------
# 检查 6：Tag 条件化热图
# ---------------------------------------------------------------------------

def check_heatmap(env: Dict[str, Any]) -> str:
    if "step_out" not in env:
        run_manual_step(env)
    heatmaps = env["step_out"].get("mil_heatmaps") or []
    if not heatmaps:
        raise CheckFailure("mil_heatmaps 为空（vision_embeds/lang_ids 未进入 forward）")
    shapes = [tuple(h.shape) for h in heatmaps]
    if any(shape != (1, 1, 16, 16) for shape in shapes):
        raise CheckFailure(f"热图形状异常: {shapes}")

    flat = torch.stack([h[0, 0].float() for h in heatmaps], dim=0)
    flat = flat / (flat.sum(dim=(1, 2), keepdim=True) + 1e-8)
    entropy = -(
        flat.clamp_min(1e-8) * flat.clamp_min(1e-8).log()
    ).sum(dim=(1, 2))
    if float(entropy.min()) <= 0.1:
        raise CheckFailure(
            f"热图塌缩: entropy={[round(float(v), 3) for v in entropy]}"
        )
    return (f"B={len(heatmaps)}, 16×16, "
            f"entropy min={float(entropy.min()):.2f}")


# ---------------------------------------------------------------------------
# 检查 7：MIL logits 形状
# ---------------------------------------------------------------------------

def check_mil_logits(env: Dict[str, Any]) -> str:
    if "step_out" not in env:
        run_manual_step(env)
    logits = env["step_out"].get("mil_logits")
    if logits is None:
        raise CheckFailure("mil_logits 为 None（MIL 分支未执行）")
    bsz = len(env["step_batch"]["image_names"])
    if tuple(logits.shape) != (bsz,):
        raise CheckFailure(f"mil_logits 形状 {tuple(logits.shape)} != ({bsz},)")
    if not torch.isfinite(logits.float()).all():
        raise CheckFailure("mil_logits 存在 NaN/Inf")
    return f"[{bsz}] = {[round(float(v), 3) for v in logits.float().cpu()[:4]]}"


# ---------------------------------------------------------------------------
# 检查 8：训练反向传播 + 真实训练循环
# ---------------------------------------------------------------------------

def check_backward(env: Dict[str, Any]) -> str:
    if "step_out" not in env:
        run_manual_step(env)
    model: SketchFusionFramework = env["model"]

    for prefix in T.FUSION_STATE_PREFIXES:
        norms = env["grad_norms"].get(prefix) or []
        if not any(norm > 0.0 for norm in norms):
            raise CheckFailure(f"融合模块 {prefix} 没有拿到梯度")

    if not any(norm > 0.0 for norm in env["lora_grad_norms"]):
        raise CheckFailure("LoRA 参数没有拿到梯度")

    unfrozen_visual = [
        name for name, param in model.vlm_model.named_parameters()
        if "visual" in name and param.requires_grad
    ]
    if unfrozen_visual:
        raise CheckFailure(
            f"vision encoder 未冻结: {unfrozen_visual[:5]}"
        )

    if not env["targs"].freeze_sgin and not any(
        norm > 0.0 for norm in env["sgin_grad_norms"]
    ):
        raise CheckFailure("SGIN 分支没有拿到梯度")

    logger = T.SwanLogger(False, "smoke", "smoke", {})
    stats, global_step = T.train_one_epoch(
        model, env["train_loader"], env["optimizer"], env["scheduler"],
        env["device"], env["targs"],
        env["train_collator"].pad_token_id,
        env["train_collator"].padding_side,
        env["train_collator"].image_pad_token_id,
        1, logger, 0, log_every=1,
    )
    env["train_stats"] = stats
    env["global_step"] = global_step

    changed = not torch.equal(
        env["lang_proj_before"],
        model.mil.lang_encoder.proj_in.weight.detach(),
    )
    if not changed:
        raise CheckFailure("训练循环结束后 language query 投影未更新")

    loss_all = float(stats.get("loss_total_all", float("nan")))
    if not np.isfinite(loss_all):
        raise CheckFailure(f"训练统计 loss 非有限: {stats}")
    return (f"steps={global_step}, loss={loss_all:.3f}, "
            f"lr={stats.get('lr', float('nan')):.2e}")


# ---------------------------------------------------------------------------
# 检查 9：Val 跨 batch 聚合
# ---------------------------------------------------------------------------

def check_evaluate(env: Dict[str, Any]) -> str:
    model: SketchFusionFramework = env["model"]
    targs = env["targs"]
    collator = env["train_collator"]
    val_loader = env["val_loader"]

    pad_id = int(collator.pad_token_id)
    metrics = T.evaluate(
        model, val_loader, env["device"], targs,
        pad_id, collator.padding_side, collator.image_pad_token_id,
    )
    env["eval_metrics"] = metrics
    if not metrics:
        raise CheckFailure("evaluate 返回空指标")

    limit = min(len(val_loader), int(targs.smoke_eval_batches))
    expected_rows = min(len(env["val_idx"]),
                        limit * int(targs.batch_size))
    if metrics["num_rows"] != expected_rows:
        raise CheckFailure(
            f"聚合行数 {metrics['num_rows']} != 期望 {expected_rows}"
        )
    if metrics["num_images"] <= 0:
        raise CheckFailure("num_images <= 0")

    if not np.isfinite(metrics.get("loss", float("nan"))):
        raise CheckFailure(f"val loss 非有限: {metrics.get('loss')}")
    for source in ("fused", "sgin", "qwen"):
        block = metrics.get(source)
        if not block:
            raise CheckFailure(f"缺少 {source} 指标块")
        rmse = float(block["total_row"]["rmse"])
        if not np.isfinite(rmse):
            raise CheckFailure(f"{source}.total_row.rmse 非有限: {rmse}")
    return (f"rows={metrics['num_rows']}, images={metrics['num_images']}, "
            f"fused RMSE={metrics['fused']['total_row']['rmse']:.3f}")


# ---------------------------------------------------------------------------
# 检查 10：生成评分位置 + 生成闭环
# ---------------------------------------------------------------------------

def check_labels_and_generation(env: Dict[str, Any]) -> str:
    cli = env["cli"]
    targs = env["targs"]
    collator = env["train_collator"]
    tokenizer = env["tokenizer"]
    model: SketchFusionFramework = env["model"]
    device = env["device"]

    img_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
    if img_start is None or int(img_start) != DEFAULT_IM_START_TOKEN_ID:
        raise CheckFailure(
            f"<|im_start|> id={img_start} != {DEFAULT_IM_START_TOKEN_ID}"
        )

    batch = env.get("first_batch") or next(iter(env["train_loader"]))
    labels = T.build_answer_labels(
        batch["input_ids"], batch["attention_mask"],
        int(collator.pad_token_id),
    )
    bsz = labels.size(0)
    answer_tokens = 0
    for i in range(bsz):
        row = batch["input_ids"][i].tolist()
        mask = batch["attention_mask"][i].tolist()
        starts = [j for j, tok in enumerate(row) if tok == DEFAULT_IM_START_TOKEN_ID]
        if not starts:
            raise CheckFailure(f"样本 {i} 没有 <|im_start|> header")
        cut = starts[-1] + 2
        if int((labels[i, :cut] != -100).sum()) > 0:
            raise CheckFailure(f"样本 {i}: assistant header 之前出现监督标签")
        pad_positions = [j for j, m in enumerate(mask) if m == 0]
        if pad_positions and int((labels[i, pad_positions] != -100).sum()) > 0:
            raise CheckFailure(f"样本 {i}: pad 位置出现监督标签")
        answer_tokens += int((labels[i] != -100).sum())
    if answer_tokens == 0:
        raise CheckFailure("整个 batch 没有任何答案监督 token")

    if cli.skip_gen:
        raise SkipCheck(f"label 边界 OK（{answer_tokens} 个答案 token）；--skip-gen")

    gen_collator = env["gen_collator"]
    out = T.evaluate_generation(
        model, env["gen_loader"], tokenizer, device, targs,
        max_batches=int(cli.gen_batches),
    )
    records = out.get("records") or []
    if not records:
        raise CheckFailure("生成评估没有产生 records")
    for rec in records:
        if not isinstance(rec.get("generated"), str):
            raise CheckFailure(f"record 缺少 generated 文本: {rec}")
    total_rmse = float(out["metrics"]["total"]["rmse"])
    if not np.isfinite(total_rmse):
        raise CheckFailure(f"生成闭环 total RMSE 非有限: {total_rmse}")
    note = f"{records[0]['generated'][:24]!r}" if records else ""
    return (f"answer_tokens={answer_tokens}, gen={len(records)} 条, "
            f"RMSE={total_rmse:.3f}, 例: {note}")


# ---------------------------------------------------------------------------
# 检查 11：预测明细落盘（JSONL 往返）
# ---------------------------------------------------------------------------

def check_dump_jsonl(env: Dict[str, Any]) -> str:
    cli = env["cli"]
    path = os.path.join(cli.temp_dir, "gen_records.jsonl")
    records = [
        {
            "image_name": "0001.png",
            "dimension": "构图",
            "tag": "主体偏移",
            "prompt": "请描述这张素描的构图问题。",
            "generated": "画面主体明显偏向左侧，重心失衡。",
            "reference": "主体偏离画面中心，构图失衡。",
            "total_gt": 72.5,
            "total_pred": 70.125,
        },
        {
            "image_name": "0002.png",
            "dimension": "明暗",
            "tag": "灰度过平",
            "generated": "明暗对比不足，缺乏层次。",
            "total_gt": 65.0,
            "total_pred": 66.25,
        },
    ]
    T.dump_generation_records(records, path)
    if not os.path.exists(path):
        raise CheckFailure(f"JSONL 未生成: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        loaded = [json.loads(line) for line in handle if line.strip()]
    if len(loaded) != len(records):
        raise CheckFailure(f"JSONL 行数 {len(loaded)} != {len(records)}")
    if loaded[0]["tag"] != records[0]["tag"]:
        raise CheckFailure("JSONL 中文内容往返不一致")
    with open(path, "rb") as handle:
        raw = handle.read()
    if "构图".encode("utf-8") not in raw:
        raise CheckFailure("JSONL 未按 UTF-8 编码写入中文")
    return f"{len(loaded)} 条 UTF-8 JSONL OK"


# ---------------------------------------------------------------------------
# 检查 12：Custom heads 可序列化
# ---------------------------------------------------------------------------

def check_custom_heads(env: Dict[str, Any]) -> str:
    cli = env["cli"]
    model: SketchFusionFramework = env["model"]

    heads: Dict[str, torch.Tensor] = {}
    for prefix in T.FUSION_STATE_PREFIXES:
        module = getattr(model, prefix, None)
        if module is None:
            raise CheckFailure(f"model 缺少融合模块 {prefix}")
        state = module.state_dict()
        if not state:
            raise CheckFailure(f"{prefix}.state_dict() 为空")
        for key, value in state.items():
            heads[f"{prefix}.{key}"] = value.detach().cpu()
    if "mil_pos_weight" not in heads:
        heads["mil_pos_weight"] = model.mil_pos_weight.detach().cpu()

    path = os.path.join(cli.temp_dir, "custom_heads.pt")
    torch.save(heads, path)
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    if set(loaded.keys()) != set(heads.keys()):
        raise CheckFailure("custom_heads.pt 键集合不一致")
    if not torch.equal(loaded["mil_pos_weight"], heads["mil_pos_weight"]):
        raise CheckFailure("mil_pos_weight 往返不一致")
    for prefix in T.FUSION_STATE_PREFIXES:
        n = sum(1 for key in loaded if key.startswith(prefix + "."))
        if n == 0:
            raise CheckFailure(f"checkpoint 中缺少 {prefix} 权重")
    return f"{len(loaded)} 个张量, {len(T.FUSION_STATE_PREFIXES)} 个模块"


# ---------------------------------------------------------------------------
# 检查 13：无泄露（打乱答案区 token 后评分与描述 embedding 不变）
# ---------------------------------------------------------------------------

def check_no_leak(env: Dict[str, Any]) -> str:
    model: SketchFusionFramework = env["model"]
    device = env["device"]
    targs = env["targs"]
    collator = env["train_collator"]

    batch = next(iter(env["train_loader"]))
    batch_m = T.materialize_batch(
        batch, model, device, collator.pad_token_id,
        collator.padding_side, collator.image_pad_token_id,
    )

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), T.autocast_context(device, bool(targs.amp)):
            base = model(batch_m, compute_generation=False)

            tampered = dict(batch_m)
            ids = batch_m["input_ids"].clone()
            labels = batch_m["labels"]
            gen = torch.Generator(device="cpu").manual_seed(int(targs.seed))
            answer_mask = (labels != -100) & (batch_m["attention_mask"] > 0)
            rand_ids = torch.randint(1000, 5000, ids.shape, generator=gen).to(ids.device)
            ids[answer_mask] = rand_ids[answer_mask]
            tampered["input_ids"] = ids
            tampered["labels"] = labels
            swapped = model(tampered, compute_generation=False)
    finally:
        model.train(was_training)

    if torch.equal(ids, batch_m["input_ids"]):
        raise SkipCheck("batch 内没有答案 token 可篡改（生成评估专用 batch？）")
    if not torch.allclose(base["desc_embed"].float(), swapped["desc_embed"].float(),
                          atol=1e-3, rtol=1e-3):
        raise CheckFailure(
            f"篡改答案 token 后 desc_embed 变化: "
            f"max|Δ|={float((base['desc_embed'] - swapped['desc_embed']).abs().max()):.2e}"
        )
    if not torch.allclose(base["pred_total"].float(), swapped["pred_total"].float(),
                          atol=1e-3, rtol=1e-3):
        raise CheckFailure(
            f"篡改答案 token 后 pred_total 变化: "
            f"max|Δ|={float((base['pred_total'] - swapped['pred_total']).abs().max()):.2e}"
        )
    if not torch.equal(base["sgin_total"], swapped["sgin_total"]):
        raise CheckFailure("篡改答案 token 后 SGIN 总分变化（不应经过文本分支）")
    return "篡改答案区后 desc_embed / pred_total / sgin_total 均不变"


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

CHECKS: Sequence[tuple] = (
    ("Dataset collate 返回值", check_collate),
    ("Vision cache 完整性", check_vision_cache),
    ("<|image_pad|> 展开", check_placeholder_expand),
    ("MIL 单尺度兼容", check_mil_module),
    ("Language query 梯度", check_lang_query_grads),
    ("Tag 条件化热图", check_heatmap),
    ("MIL logits 形状", check_mil_logits),
    ("训练反向传播", check_backward),
    ("Val 跨 batch 聚合", check_evaluate),
    ("生成评分位置", check_labels_and_generation),
    ("预测明细落盘", check_dump_jsonl),
    ("Custom heads 可序列化", check_custom_heads),
    ("无泄露", check_no_leak),
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    cli = parse_smoke_args(argv)
    print("=" * 72)
    print("SGIN + Qwen2.5-VL 融合架构冒烟测试")
    print(f"  csv={cli.csv}  fold={cli.fold}/{cli.folds}")
    print(f"  vision={'online' if (cli.no_cache or not cli.vision_cache) else cli.vision_cache}")
    print(f"  steps={cli.steps}  eval_batches={cli.eval_batches}  "
          f"gen_batches={cli.gen_batches}")
    print(f"  temp={cli.temp_dir}")
    print("=" * 72)

    runner = CheckRunner()
    try:
        targs = T.parse_args(to_train_argv(cli))
        env = build_env(cli, targs)
    except Exception:
        print(traceback.format_exc())
        print("SMOKE TEST FAILED（环境构建失败）")
        if not cli.keep_temp:
            shutil.rmtree(cli.temp_dir, ignore_errors=True)
        return 1

    try:
        for index, (name, fn) in enumerate(CHECKS, start=1):
            runner.run(index, name, lambda fn=fn: fn(env))
        ok = runner.summary()
    finally:
        if cli.keep_temp:
            print(f"[smoke] 临时目录保留: {cli.temp_dir}")
        else:
            shutil.rmtree(cli.temp_dir, ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
