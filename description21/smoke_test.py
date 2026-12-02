"""
Stage1 冒烟测试: 5 分钟内判断"这次能不能跑通", 不用等几小时。

它按 train_stage1.py 的真实顺序走一遍小样本, 每一步都打印耗时, 任何一步抛异常
就说明正式训练会在同一个位置崩 —— 崩在这里只要几分钟, 崩在正式训练里要几小时。

覆盖的路径:
    1. import + 环境 (torch/CUDA/transformers 版本)
    2. 数据文件 + 图片可读性 + CSV 列 (三列 scores 布局)
    3. 按图片名划分 train/val (与正式训练同一套代码)
    4. 前 N 个训练 step: 语言条件化单尺度 MIL forward/backward + optimizer.step
    5. evaluate_epoch 的聚合路径: 跨 batch torch.cat(mil_heatmaps)  ← 上次崩在这
    6. generate 路径: 生成 + 评分位置定位
    7. _dump_epoch_predictions: 索引映射 + CSV/JSONL 落盘

用法 (在服务器 /root/description/ 下):
    python smoke_test.py --vision-cache /workspace/cache/vision_features.pt
    python smoke_test.py --steps 5 --gen-batches 2 --vision-cache /workspace/cache/vision_features.pt
    python smoke_test.py --skip-gen                # 只验证训练+评估, 最快

不写任何正式输出: 日志落在 /app/trained_models/smoke_test/, 不碰 checkpoint/log 正式目录。
"""

import argparse
import json
import os
import sys
import time
import traceback
from functools import partial

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from PIL import Image
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset
from sgin_teacher import load_teacher_cache, gather_teacher_batch
from sklearn.model_selection import train_test_split
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import LoraConfig, get_peft_model
import swanlab
if not hasattr(swanlab, "Text"):
    swanlab.Text = lambda text, caption=None: str(text)
if not hasattr(swanlab, "Table"):
    def _fallback_table(columns, data):
        return {columns[i]: [row[i] for row in data] for i in range(len(columns))}
    swanlab.Table = _fallback_table


# ---------- 打印辅助 ----------

_T0 = time.time()


def step(msg):
    print(f"\n{'=' * 78}")
    print(f"[{time.time() - _T0:7.1f}s] {msg}")
    print('=' * 78)


def ok(msg):
    print(f"  [OK] {msg}")


def info(msg):
    print(f"  ...  {msg}")


def fail(msg, exc=None):
    print(f"\n  [FAIL] {msg}", file=sys.stderr)
    if exc is not None:
        traceback.print_exc()
    sys.exit(1)


class Timer:
    """with Timer() as t: ...  →  t.elapsed"""

    def __enter__(self):
        self._s = time.time()
        return self

    def __exit__(self, *a):
        self.elapsed = time.time() - self._s


# ---------- 参数 ----------

def parse_args():
    p = argparse.ArgumentParser(description="Stage1 smoke test")
    p.add_argument("--img-dir", default="/workspace/data/unpack_5be0a/alter_sketch1")
    p.add_argument(
        "--csv-file",
        default="/workspace/data/csv_data/005sketch_stage1_per_defect_train_002.csv",
    )
    p.add_argument("--vision-cache",
                   default="/workspace/cache/vision_features.pt",
                   help="vision_features.pt 路径")
    p.add_argument("--teacher-cache",
                   default="/workspace/cache/sgin_teacher_fold0.pt",
                   help="SGIN 教师缓存路径; 传入后启用 ExpertEvidenceRouter + KD")
    p.add_argument("--kd-weight", type=float, default=0.3,
                   help="KD 损失权重, 默认 0.3 (开启)")
    p.add_argument("--lr", type=float, default=8e-5,
                   help="与 train_stage1.py 一致的 AdamW 学习率")
    p.add_argument(
        "--model-id",
        default="/app/model_cache/pretrained/Qwen2.5-VL-7B-Instruct",
    )
    p.add_argument("--out-dir", default="/app/trained_models/smoke_test")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--steps", type=int, default=3, help="训练 step 数 (只跑这么多就停)")
    p.add_argument("--eval-batches", type=int, default=4, help="评估聚合跑几个 batch")
    p.add_argument("--gen-batches", type=int, default=1, help="generate 跑几个 batch")
    p.add_argument("--max-new-tokens", type=int, default=64, help="正式是 256, 冒烟用短一点")
    p.add_argument("--skip-gen", action="store_true", help="跳过 generate + dump, 最快路径")
    p.add_argument("--skip-dump", action="store_true", help="跳过 _dump_epoch_predictions")
    p.add_argument("--tag-query-mode", choices=("text", "embedding"), default="text",
                   help="与 train_stage1 对齐: text=标签文本编码 query; embedding=旧查表路径")
    p.add_argument("--lang-source", choices=("tag", "tag_dim", "prompt"), default="tag",
                   help="与 train_stage1 对齐的语言源")
    p.add_argument("--zeroshot-tags", type=str, default=None,
                   help="零样本自检用的标签, 逗号分隔; 默认取 TAG_TO_INDEX 前 4 个")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    for option in ("vision_cache", "teacher_cache"):
        path = getattr(args, option)
        if path is not None:
            setattr(args, option, path.strip() or None)
    if not np.isfinite(args.kd_weight) or args.kd_weight < 0:
        p.error("--kd-weight 必须是有限的非负数")
    if not np.isfinite(args.lr) or args.lr <= 0:
        p.error("--lr 必须是有限正数")
    if args.kd_weight > 0 and args.teacher_cache is None:
        p.error("--kd-weight > 0 时必须传入 --teacher-cache")
    return args


# ---------- 1. 环境 ----------

def check_env(args):
    step("1/7 环境与依赖")
    info(f"python      {sys.version.split()[0]}")
    info(f"torch       {torch.__version__}")
    import transformers
    info(f"transformers {transformers.__version__}")
    info(f"device      {args.device}")

    if args.device == "cuda":
        info(f"gpu         {torch.cuda.get_device_name(0)}")
        free, total = torch.cuda.mem_get_info()
        info(f"vram        free {free / 2**30:.1f} GiB / total {total / 2**30:.1f} GiB")
        if free / 2**30 < 20:
            info("警告: 可用显存 < 20 GiB, 7B + LoRA 训练可能 OOM")

    required_modules = ["peft", "swanlab", "sklearn", "pandas"]
    if args.teacher_cache is not None:
        required_modules.append("torchvision")
    for mod in required_modules:
        __import__(mod)
    ok("核心依赖 import 通过")

    required_paths = [
        (args.csv_file, "CSV"),
        (args.model_id, "基座模型"),
    ]
    if args.vision_cache is None:
        required_paths.append((args.img_dir, "图片目录"))
    else:
        required_paths.append((args.vision_cache, "vision cache"))
    if args.teacher_cache is not None:
        required_paths.append((args.teacher_cache, "SGIN 教师缓存"))

    for path, what in required_paths:
        if not os.path.exists(path):
            fail(f"{what} 不存在: {path}")
        ok(f"{what} 存在: {path}")

    try:
        import sketch_model, sketch_modules, sketch_metrics, sketch_per_defect_dataset  # noqa: F401
    except Exception as e:
        fail("导入本地模块失败 —— 检查是否在 /root/description 下运行", e)
    ok("sketch_* 本地模块 import 通过")


# ---------- 2. 数据 ----------

def check_data(args, SketchPerDefectDataset):
    step("2/7 数据文件与图片")
    with Timer() as t:
        full_dataset = SketchPerDefectDataset(
            img_dir=args.img_dir,
            csv_file=args.csv_file,
            vision_cache_path=args.vision_cache,
        )
    ok(f"CSV 读取 {len(full_dataset)} 条, 耗时 {t.elapsed:.1f}s")

    row = full_dataset.data.iloc[0]
    info(f"列: {list(full_dataset.data.columns)}")

    sample = full_dataset[0]
    sc = sample['scores']
    if sc.shape != (3,):
        fail(f"scores 期望 3 维 [total, attr, has_defect], 实际 {tuple(sc.shape)}")
    if float(sc[2]) != float(sample['has_defect']):
        fail(f"scores[2]={float(sc[2])} 与 has_defect={float(sample['has_defect'])} 不一致 —— "
             f"MIL 监督 (走 scores[:,2]) 与 has_defect 参数会打架")
    ok(f"scores={sc.tolist()}  layout=[total, attr, has_defect] 一致")

    if args.vision_cache is None:
        if not isinstance(sample['image'], Image.Image):
            fail(f"image 不是 PIL Image, 实际 {type(sample['image'])}")
        info(f"image size={sample['image'].size}, prompt={sample['prompt'][:30]!r}...")
        ok("单样本 __getitem__ 通过 (图片可读)")
    else:
        if sample['vision_embeds'] is None or sample['vision_grid_thw'] is None:
            fail("指定了 --vision-cache, 但样本没有 vision_embeds/vision_grid_thw")
        info(f"cached embeds={tuple(sample['vision_embeds'].shape)}, "
             f"grid_thw={sample['vision_grid_thw'].tolist()}, prompt={sample['prompt'][:30]!r}...")
        ok("单样本 __getitem__ 通过 (vision cache)")

    return full_dataset


# ---------- 3. 划分 ----------

def split_dataset(full_dataset, test_size=0.1):
    """用独立的按图片名划分验证数据隔离；正式训练仍使用 all.csv 的 StratifiedKFold。"""
    unique_images = full_dataset.data['图像名称'].unique()
    train_imgs, val_imgs = train_test_split(unique_images, test_size=test_size, random_state=42)

    is_train_row = full_dataset.data['图像名称'].isin(train_imgs).values
    train_idx = np.flatnonzero(is_train_row)
    val_idx = np.flatnonzero(~is_train_row)

    overlap = set(full_dataset.data.iloc[train_idx]['图像名称']) & \
              set(full_dataset.data.iloc[val_idx]['图像名称'])
    if overlap:
        fail(f"train/val 有 {len(overlap)} 张图片重叠 —— 划分没按图片名做, Val 指标会虚高")

    return Subset(full_dataset, train_idx), Subset(full_dataset, val_idx), train_idx, val_idx


def check_split(full_dataset):
    step("3/7 按图片名划分 train/val")
    with Timer() as t:
        train_ds, val_ds, train_idx, val_idx = split_dataset(full_dataset)
    ok(f"train {len(train_ds)} 条 / val {len(val_ds)} 条, 耗时 {t.elapsed:.1f}s")

    n_train_img = full_dataset.data.iloc[train_idx]['图像名称'].nunique()
    n_val_img = full_dataset.data.iloc[val_idx]['图像名称'].nunique()
    info(f"train {n_train_img} 图 / val {n_val_img} 图 (没有任何一张图同时出现在两边)")
    info(f"正样本比例 train {full_dataset.data.iloc[train_idx]['has_defect'].mean():.1%} / "
         f"val {full_dataset.data.iloc[val_idx]['has_defect'].mean():.1%}")
    return train_ds, val_ds, train_idx, val_idx


# ---------- 模型 ----------

def build_model(args, train_stage1):
    step("4/7 加载基座模型 + LoRA (这步最慢, 要几分钟)")
    with Timer() as t:
        processor = AutoProcessor.from_pretrained(args.model_id)
        processor.tokenizer.padding_side = "left"
    ok(f"processor 加载完成 ({t.elapsed:.1f}s)")

    with Timer() as t:
        base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model_id, torch_dtype=torch.bfloat16
        )
    ok(f"基座模型加载完成 ({t.elapsed:.1f}s)")

    lora_config = LoraConfig(
        r=64, lora_alpha=128,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    )
    base_model = get_peft_model(base_model, lora_config)
    base_model.gradient_checkpointing_enable()
    base_model.enable_input_require_grads()
    base_model.config.use_cache = False
    ok("LoRA r=64 + gradient checkpointing 启用")

    device = torch.device(args.device)
    model = train_stage1.SketchStage1Model(
        base_model, lambda_attr=1.5, lambda_total=0.5, lambda_mil=0.3,
        lang_source=args.lang_source, tag_query_mode=args.tag_query_mode,
        expert_dim=1024 if args.teacher_cache is not None else None,
    ).to(device)
    for param in model._vision.parameters():
        param.requires_grad = False
    ok("视觉编码器已冻结")
    if args.tag_query_mode == "text" and model.lang_encoder is None:
        fail("tag_query_mode=text 但 model.lang_encoder 为 None")
    if args.tag_query_mode == "embedding" and model.lang_encoder is not None:
        fail("tag_query_mode=embedding 时不应构造 lang_encoder")

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    info(f"可训练参数 {n_trainable / 1e6:.2f} M")
    return model, base_model, processor, device


# ---------- 5. 训练 step ----------

def check_train_steps(model, train_ds, processor, device, args, train_stage1):
    step(f"5/7 训练 {args.steps} 个 step (forward + backward + step)")
    collate = partial(train_stage1.custom_collate_fn, processor=processor,
                      lang_source=args.lang_source)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                        collate_fn=collate, num_workers=0)
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )

    teacher_cache = None
    if args.teacher_cache is not None:
        info(f"加载教师缓存: {args.teacher_cache}")
        teacher_cache = load_teacher_cache(args.teacher_cache)
        info(f"教师缓存条目数: {len(teacher_cache)}")

    model.train()
    times, peak = [], 0.0
    for i, (inputs, labels, scores, has_defect, _, _, p_embeds, p_grid,
            dim_names, tag_names, image_names, lang_ids, lang_mask) in enumerate(loader):
        if i >= args.steps:
            break
        with Timer() as t:
            inputs = {k: v.to(device) for k, v in inputs.items()}
            labels = labels.to(device)
            scores = scores.to(device)
            p_embeds, p_grid = train_stage1._move_precomputed(p_embeds, p_grid, device)
            dim_indices = train_stage1.SketchStage1Model.dims_to_channel_indices(dim_names)
            tag_indices = train_stage1.SketchStage1Model.tags_to_indices(tag_names)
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
                dim_indices=dim_indices, tag_indices=tag_indices,
                lang_ids=lang_ids, lang_mask=lang_mask,
                teacher_F4=teacher_F4_b,
                teacher_attr_logits=teacher_attr_b,
                teacher_total=teacher_total_b,
                kd_weight=args.kd_weight,
            )
            loss.backward()
            if i == 0:
                if model.lang_encoder is not None:
                    lang_grad = model.lang_encoder.proj_in.weight.grad
                    if lang_grad is None or not torch.isfinite(lang_grad).all():
                        fail("LanguageQueryEncoder.proj_in 梯度缺失或包含非有限值 —— "
                             "文本 query 路径没有吃到梯度")
                    if lang_grad.norm().item() <= 0:
                        fail("LanguageQueryEncoder.proj_in 梯度为零 —— "
                             "标签文本 query 没有进入 MIL 热图")
                else:
                    tag_query_grad = model.mil.tag_query.weight.grad
                    if tag_query_grad is None or not torch.isfinite(tag_query_grad).all():
                        fail("embedding 模式下 tag_query 梯度缺失 (对照臂不可训练)")
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        times.append(t.elapsed)
        if device.type == "cuda":
            peak = max(peak, torch.cuda.max_memory_allocated() / 2**30)

        if i == 0:
            hm = loss_dict['mil_heatmaps']
            info(f"step 0 张量形状: pred_scores {tuple(loss_dict['pred_scores'].shape)}, "
                 f"mil_heatmaps {tuple(hm.shape)}, scores {tuple(scores.shape)}")
            if hm.shape[-2:] != (32, 32):
                fail(f"mil_heatmaps 空间尺寸 {tuple(hm.shape[-2:])} != (32,32) —— "
                     f"_pad_heatmaps 没固定尺寸, 跨 batch cat 会崩")
            if loss_dict['pred_scores'].shape != (len(scores), 2):
                fail(f"pred_scores 期望 [{len(scores)}, 2], 实际 {tuple(loss_dict['pred_scores'].shape)}")
            if loss_dict['mil_logits'].shape != (len(scores),):
                fail(
                    f"mil_logits 期望 [{len(scores)}]，"
                    f"实际 {tuple(loss_dict['mil_logits'].shape)}"
                )
            ok("形状自检通过 (单尺度 tag MIL 可训练、heatmap 固定 32x32、MIL logits 对齐)")

        print(f"    step {i}: loss={loss_dict['loss_total']:.4f} "
              f"gen={loss_dict['loss_gen']:.4f} attr={loss_dict['loss_attr']:.4f} "
              f"mil={loss_dict['loss_mil']:.4f}  ({t.elapsed:.2f}s)")
        swanlab.log({
            "SmokeTrain/loss_total": loss_dict['loss_total'],
            "SmokeTrain/loss_gen": loss_dict['loss_gen'],
            "SmokeTrain/loss_attr": loss_dict['loss_attr'],
            "SmokeTrain/loss_mil": loss_dict['loss_mil'],
        }, step=i)
        del loss, loss_dict, inputs, labels, scores
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if device.type == "cuda":
        info(f"峰值显存 {peak:.1f} GiB")
    avg = sum(times) / len(times)
    # micro-step 数 = 行数 / batch_size, 不能直接拿行数当 step 数估算, 否则耗时虚高 batch_size 倍
    n_micro_steps = -(-len(train_ds) // args.batch_size)
    info(f"平均 {avg:.2f} s/step  →  train_ds={len(train_ds)} 行 / batch_size={args.batch_size} "
         f"≈ {n_micro_steps} micro-step/epoch, 估算训练耗时 ≈ {avg * n_micro_steps / 3600:.1f} 小时")
    ok(f"{len(times)} 个训练 step 全部通过")
    return avg, n_micro_steps


# ---------- 6. 评估聚合 ----------

def check_evaluate(model, val_ds, processor, device, args, train_stage1):
    step(f"6/7 evaluate_epoch 聚合路径 (跨 batch cat, 跑 {args.eval_batches} 个 batch)")
    info("这一步就是上次崩的地方: torch.cat(all_mil_maps) 报 size 22 != 27")

    collate = partial(train_stage1.custom_collate_fn, processor=processor,
                      lang_source=args.lang_source)
    loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        collate_fn=collate, num_workers=0)

    model.eval()
    all_pred, all_tgt, all_mil, all_mil_logits, all_hd = [], [], [], [], []
    all_image_names, all_dimension_names, all_tag_names = [], [], []
    with torch.no_grad(), Timer() as t:
        for i, (inputs, labels, scores, has_defect, _, _, p_embeds, p_grid,
                dim_names, tag_names, image_names,
                lang_ids, lang_mask) in enumerate(loader):
            if i >= args.eval_batches:
                break
            inputs = {k: v.to(device) for k, v in inputs.items()}
            labels = labels.to(device)
            scores = scores.to(device)
            p_embeds, p_grid = train_stage1._move_precomputed(p_embeds, p_grid, device)
            dim_indices = train_stage1.SketchStage1Model.dims_to_channel_indices(dim_names)
            tag_indices = train_stage1.SketchStage1Model.tags_to_indices(tag_names)
            _, loss_dict = model(
                inputs=inputs, labels=labels, scores=scores,
                precomputed_embeds=p_embeds, precomputed_grid=p_grid,
                dim_indices=dim_indices, tag_indices=tag_indices,
                lang_ids=lang_ids.to(device), lang_mask=lang_mask.to(device),
            )
            all_pred.append(loss_dict['pred_scores'].float().cpu().numpy())
            all_tgt.append(scores.float().cpu().numpy())
            all_mil.append(loss_dict['mil_heatmaps'].float().cpu())
            all_mil_logits.append(loss_dict['mil_logits'].float().cpu())
            all_hd.append(has_defect.cpu())
            all_image_names.extend(image_names)
            all_dimension_names.extend(dim_names)
            all_tag_names.extend(tag_names)

    per_batch = [tuple(m.shape) for m in all_mil]
    info(f"每个 batch 的 heatmap 形状: {per_batch}")
    batch_sizes = [s.shape[0] for s in all_hd]
    info(f"每个 batch 的样本数: {batch_sizes}")

    try:
        mil = torch.cat(all_mil)
    except RuntimeError as e:
        fail("torch.cat(mil_heatmaps) 失败 —— 老 bug 回来了。"
             "检查 sketch_model.py 的 _pad_heatmaps 是否固定 size=(32,32)", e)

    n_expected = sum(batch_sizes)
    if mil.shape[0] != n_expected:
        fail(f"cat 后样本数 {mil.shape[0]} != 各 batch 之和 {n_expected}")
    if mil.shape[-2:] != (32, 32):
        fail(f"cat 后空间尺寸 {tuple(mil.shape[-2:])} != (32,32) —— batch 间尺寸不一致")
    ok(f"torch.cat 通过: heatmaps {tuple(mil.shape)}")

    pred_scores = np.concatenate(all_pred)
    target_scores = np.concatenate(all_tgt)
    has_defect_cat = torch.cat(all_hd)
    if pred_scores.shape[1] != 2:
        fail(f"pred_scores 第二维期望 2, 实际 {pred_scores.shape[1]}")
    info(f"聚合: pred_scores {pred_scores.shape}, target_scores {target_scores.shape}, "
         f"has_defect {tuple(has_defect_cat.shape)}")
    info(f"评估耗时 {t.elapsed:.1f}s ({len(batch_sizes)} 个 batch, "
         f"{t.elapsed / max(len(batch_sizes), 1) * 3348 / args.batch_size / 60:.0f} 分钟估算全量 val)")

    with Timer() as t:
        metrics = train_stage1.calculate_full_stage1_metrics_v2(
            pred_scores=pred_scores,
            target_scores=target_scores,
            mil_heatmaps=mil,
            mil_logits=torch.cat(all_mil_logits),
            has_defect=has_defect_cat,
            image_names=all_image_names,
            dimension_names=all_dimension_names,
            tag_names=all_tag_names,
            loss_gen=1.0,
            prefix="Smoke",
        )
    ok(f"metrics 计算通过 ({t.elapsed:.1f}s), {len(metrics)} 个指标")
    expected_metric_keys = (
        "Smoke_Total_RMSE",
        "Smoke_ImageMean_Total_RMSE",
        "Smoke_ImageMedian_Total_RMSE",
        "Smoke_mil/tag_macro_f1",
    )
    missing_metric_keys = [key for key in expected_metric_keys if key not in metrics]
    if missing_metric_keys:
        fail(f"缺少新评估指标 {missing_metric_keys}，实际 key: {sorted(metrics)[:15]}")
    for k in sorted(metrics)[:6]:
        v = metrics[k]
        print(f"    {k} = {v:.4f}" if isinstance(v, float) else f"    {k} = {v}")

    swanlab.log({k: (float(v) if isinstance(v, (float, int, np.floating, np.integer)) else str(v))
                 for k, v in metrics.items()})

    try:
        val_rows = [[k, (float(v) if isinstance(v, (float, int, np.floating, np.integer)) else str(v))]
                    for k, v in sorted(metrics.items())]
        swanlab.log({"SmokeVal_Metrics_Table": swanlab.Table(columns=["metric", "value"], data=val_rows)})
        ok("swanlab.Table 上传通过")
    except Exception as e:
        info(f"swanlab.Table 上传跳过 ({type(e).__name__}: {e}) —— 降级不影响正式训练")

    check_zeroshot(model, val_ds, processor, device, args, train_stage1)
    return t.elapsed


def check_zeroshot(model, val_ds, processor, device, args, train_stage1):
    """用 4 个 held-out 标签走一遍文本 query 路径, 确认零样本评估函数可运行。"""
    info("零样本标签路径自检 (LanguageQueryEncoder → MIL logits)")

    if model.lang_encoder is None:
        info("tag_query_mode=embedding, 零样本路径按设计不可用, 跳过")
        try:
            model.zeroshot_mil_logits(
                precomputed_embeds=None, precomputed_grid=None,
                dim_indices=None, lang_ids=None, lang_mask=None,
            )
        except RuntimeError as e:
            ok(f"embedding 模式正确拒绝零样本打分: {str(e)[:60]}")
        else:
            fail("embedding 模式竟然允许零样本打分 —— lang_encoder 门控失效")
        return

    held_out = args.zeroshot_tags or ",".join(
        list(train_stage1.SketchStage1Model.TAG_TO_INDEX)[:4]
    )
    tags = [t.strip() for t in held_out.split(",") if t.strip()]
    loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        collate_fn=partial(train_stage1.custom_collate_fn,
                                           processor=processor,
                                           lang_source=args.lang_source),
                        num_workers=0)

    def _one_batch():
        for batch in loader:
            yield batch
            return

    with Timer() as t:
        metrics = train_stage1.evaluate_zeroshot_tags(
            model, _one_batch(), device, processor, tags, lang_source=args.lang_source,
        )
    if not metrics:
        fail("零样本评估没有产出任何指标 (val batch 里找不到这些标签?)")
    bad = [k for k, v in metrics.items() if v is not None and not np.isfinite(v)]
    if bad:
        fail(f"零样本指标包含非有限值: {bad}")
    ok(f"零样本路径通过 ({t.elapsed:.1f}s, {len(metrics)} 个指标, 标签 {tags})")


# ---------- 7. generate + dump ----------

def check_generate_and_dump(model, base_model, val_ds, val_idx, processor, device, args, train_stage1, full_dataset):
    step(f"7/7 generate 路径 + 预测落盘 (跑 {args.gen_batches} 个 batch)")
    collate = partial(train_stage1.custom_collate_fn, processor=processor,
                      lang_source=args.lang_source)
    loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        collate_fn=collate, num_workers=0)

    os.makedirs(args.out_dir, exist_ok=True)
    jsonl_path = os.path.join(args.out_dir, "smoke_epoch_details.jsonl")
    csv_path = os.path.join(args.out_dir, "smoke_epoch_0_details.csv")
    if os.path.exists(jsonl_path):
        os.remove(jsonl_path)

    model.eval()
    with Timer() as t:
        for i, (inputs, labels, scores, has_defect, raw_prompts, raw_images,
                p_embeds, p_grid, dim_names, tag_names, _,
                lang_ids, lang_mask) in enumerate(loader):
            if i >= args.gen_batches:
                break
            inputs_gpu = {k: v.to(device) for k, v in inputs.items()}

            gen_messages = [
                [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]}]
                for p in raw_prompts
            ]
            gen_texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                         for m in gen_messages]
            if p_embeds is not None:
                gen_inputs = processor(text=gen_texts, padding=True, return_tensors="pt")
                gen_inputs = train_stage1._expand_cached_image_placeholders(
                    gen_inputs, p_embeds, processor
                )
            else:
                gen_inputs = processor(
                    text=gen_texts, images=raw_images, padding=True, return_tensors="pt"
                )
            gen_inputs_gpu = {k: v.to(device) for k, v in gen_inputs.items()}
            p_embeds, p_grid = train_stage1._move_precomputed(p_embeds, p_grid, device)
            dim_indices = train_stage1.SketchStage1Model.dims_to_channel_indices(dim_names)
            tag_indices = train_stage1.SketchStage1Model.tags_to_indices(tag_names)

            gen_ids, pred_scores = model.generate(
                inputs=gen_inputs_gpu, max_new_tokens=args.max_new_tokens,
                precomputed_embeds=p_embeds, precomputed_grid=p_grid,
                dim_indices=dim_indices, tag_indices=tag_indices,
                lang_ids=lang_ids.to(device), lang_mask=lang_mask.to(device),
            )

            n_expected = len(raw_prompts)
            if gen_ids.size(0) != n_expected:
                fail(f"generate 返回 {gen_ids.size(0)} 条, 输入 {n_expected} 条")
            if pred_scores.shape != (n_expected, 2):
                fail(f"generate 的 pred_scores 期望 [{n_expected}, 2], 实际 {tuple(pred_scores.shape)}")

            if i == 0:
                txt = processor.tokenizer.decode(gen_ids[0], skip_special_tokens=True)
                info(f"生成样例: {txt[:100]!r}")
                ok(f"generate 形状自检通过 (gen_ids {tuple(gen_ids.shape)}, "
                   f"pred_scores {tuple(pred_scores.shape)})")

            del gen_ids, pred_scores, gen_inputs_gpu, gen_inputs
            if device.type == "cuda":
                torch.cuda.empty_cache()
    ok(f"generate {args.gen_batches} 个 batch 通过 ({t.elapsed:.1f}s, 正式用 max_new_tokens=256 会更慢)")

    if args.skip_dump:
        info("--skip-dump, 跳过落盘")
        return

    model.train()
    with Timer() as t:
        try:
            train_stage1._dump_epoch_predictions(
                model, loader, device, processor, full_dataset,
                val_idx, csv_path, jsonl_path, epoch=0,
                max_batches=args.gen_batches,
            )
        except Exception as e:
            fail("_dump_epoch_predictions 失败 (索引映射或落盘问题)", e)
    ok(f"落盘通过 ({t.elapsed:.1f}s)")

    n_jsonl = sum(1 for _ in open(jsonl_path, encoding="utf-8"))
    info(f"JSONL {n_jsonl} 行 → {jsonl_path}")
    info(f"CSV → {csv_path}")

    import csv as _csv
    with open(csv_path, encoding="utf-8") as f:
        rows = list(_csv.DictReader(f))
    if len(rows) != n_jsonl:
        fail(f"CSV {len(rows)} 行 != JSONL {n_jsonl} 行 —— 两条落盘路径样本数不一致")
    ok(f"CSV 与 JSONL 都是 {len(rows)} 条, 对齐")

    first = rows[0]
    for col in ("image_name", "has_defect", "pred_total", "target_total", "mil_mean"):
        if col not in first:
            fail(f"CSV 缺列 {col}: {list(first.keys())}")
    info(f"样例: {first['image_name']} has_defect={first['has_defect']} "
         f"T_tot={first['target_total']} P_tot={first['pred_total']} mil={first['mil_mean']}")
    ok("CSV 列结构通过")


# ---------- main ----------

def main():
    args = parse_args()
    print("Stage1 冒烟测试 —— 只验证能否跑通, 不产出正式权重/日志")
    print(f"输出目录: {args.out_dir}")

    import train_stage1
    from sketch_per_defect_dataset import SketchPerDefectDataset

    check_env(args)
    full_dataset = check_data(args, SketchPerDefectDataset)
    train_ds, val_ds, train_idx, val_idx = check_split(full_dataset)

    swanlab.init(
        project="Sketch-Stage1",
        experiment_name=f"SmokeTest-{time.strftime('%m%d-%H%M')}",
        config={
            "mode": "smoke_test",
            "batch_size": args.batch_size,
            "steps": args.steps,
            "eval_batches": args.eval_batches,
            "gen_batches": args.gen_batches,
            "lr": args.lr,
            "kd_weight": args.kd_weight,
            "device": args.device,
            "tag_query_mode": args.tag_query_mode,
            "lang_source": args.lang_source,
            "vision_cache": args.vision_cache,
            "teacher_cache": args.teacher_cache,
        },
    )
    ok("swanlab.init 通过 —— 正式训练不会因为 Table/Text API 崩")

    model, base_model, processor, device = build_model(args, train_stage1)
    tag_pos_weights, tag_weight_records = train_stage1.calculate_tag_mil_pos_weights(
        full_dataset.data,
        train_idx,
        train_stage1.SketchStage1Model.TAG_TO_INDEX,
        smoothing=1.0,
        max_pos_weight=10.0,
    )
    model.configure_tag_mil_pos_weights(tag_pos_weights)
    info(
        "按 train split 注入 tag MIL pos_weight: "
        f"min={min(tag_pos_weights):.3f}, max={max(tag_pos_weights):.3f}, "
        f"tags={len(tag_weight_records)}"
    )

    step_s, n_micro_steps = check_train_steps(model, train_ds, processor, device, args, train_stage1)
    eval_s = check_evaluate(model, val_ds, processor, device, args, train_stage1)

    if args.skip_gen:
        step("7/7 跳过 generate (--skip-gen)")
    else:
        check_generate_and_dump(model, base_model, val_ds, val_idx, processor, device,
                                args, train_stage1, full_dataset)

    # 估算正式训练耗时, 直接抄进 readme (micro-step 数已按 batch_size 折算, 不是行数)
    est_train_h = step_s * n_micro_steps / 3600
    est_val_min = eval_s / max(args.eval_batches, 1) * (len(val_ds) / args.batch_size) / 60

    print(f"\n{'=' * 78}")
    print("冒烟测试全部通过 —— 正式训练不会在同样的地方崩")
    print('=' * 78)
    print(f"  总耗时            {time.time() - _T0:.0f}s")
    print(f"  训练 step 平均    {step_s:.2f} s/step")
    print(f"  训练段估算        ≈ {est_train_h:.1f} 小时 ({n_micro_steps} micro-step/epoch, batch_size={args.batch_size})")
    print(f"  Val 全量估算      ≈ {est_val_min:.0f} 分钟 ({len(val_ds)} 条)")
    print(f"  Train 全量估算    ≈ {est_val_min * (len(train_ds) / len(val_ds)):.0f} 分钟 ({len(train_ds)} 条, epochs=1 时会跑)")
    print(f"\n  把上面三行填进 readme 的「耗时基准」表格。")
    print(f"  现在可以开始正式训练: screen -S stage1 → python train_stage1.py\n")

    try:
        swanlab.log({
            "SmokeSummary/total_time_s": time.time() - _T0,
            "SmokeSummary/avg_step_s": step_s,
            "SmokeSummary/est_train_h": est_train_h,
            "SmokeSummary/est_val_min": est_val_min,
        })
        swanlab.finish()
        ok("swanlab.finish —— 指标全部上传完毕")
    except Exception as e:
        info(f"swanlab.finish 跳过 ({type(e).__name__}: {e})")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n中断")
        sys.exit(130)