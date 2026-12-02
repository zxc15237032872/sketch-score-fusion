"""
预提取所有图片的 Vision Encoder 特征，存成 .pt 文件。

运行方式:
    python extract_vision_features.py \
        --img-dir /workspace/data/unpack_5be0a/alter_sketch1 \
        --model-id /path/to/Qwen2.5-VL-7B-Instruct \
        --output vision_features.pt

产出的 .pt 文件是一个 dict:
    {
        "image_name_1.png": {
            "grid_thw": LongTensor [1, h, w],
            "embeds":   FloatTensor [N_patches, 3584],   # merger 后
        },
        "image_name_2.png": {...},
        ...
    }
训练时 Dataset 直接 load 这个 .pt，不再 Image.open + vision encoder forward。
"""

import os
import argparse
from pathlib import Path

import torch
import pandas as pd
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


def _find_patch_embeddings(output, expected_patches):
    """Find the merger output tensor, including nested tuple/list return formats."""
    candidates = []

    def collect(value):
        if torch.is_tensor(value):
            tensor = value
            if tensor.ndim == 3 and tensor.shape[0] == 1:
                tensor = tensor.squeeze(0)
            if tensor.ndim == 2 and tensor.shape[0] == expected_patches:
                candidates.append(tensor)
        elif isinstance(value, (list, tuple)):
            for item in value:
                collect(item)
        else:
            for attr in ("vision_embeds", "pooler_output", "last_hidden_state"):
                if hasattr(value, attr):
                    collect(getattr(value, attr))

    collect(output)
    if not candidates:
        raise ValueError(
            f"无法从 get_image_features 输出中找到 {expected_patches} 个 patch 的二维特征；"
            f"输出类型: {type(output).__name__}"
        )
    return candidates[0]


def extract_single_image(model, processor, img_path):
    image = Image.open(img_path).convert('RGB')
    inputs = processor(text="", images=image, return_tensors="pt")

    device = next(model.parameters()).device
    vision = model.model.visual
    pixel_values = inputs["pixel_values"].to(
        device=device, dtype=next(vision.parameters()).dtype
    )
    image_grid_thw = inputs["image_grid_thw"].to(device)
    merge_size = getattr(vision, "spatial_merge_size", 1)
    _, grid_h, grid_w = image_grid_thw[0].tolist()
    expected_patches = (grid_h // merge_size) * (grid_w // merge_size)

    with torch.no_grad():
        out = model.get_image_features(pixel_values, image_grid_thw)

    embeds = _find_patch_embeddings(out, expected_patches)
    grid = image_grid_thw[0].cpu()
    return grid, embeds.cpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--img-dir", default="/workspace/data/unpack_5be0a/alter_sketch1")
    parser.add_argument(
        "--model-id",
        default="/app/model_cache/pretrained/Qwen2.5-VL-7B-Instruct",
    )
    parser.add_argument("--csv",
                        default="/workspace/data/csv_data/005sketch_stage1_per_defect_train_002.csv",
                        help="CSV 路径")
    parser.add_argument("--output",
                        default="/workspace/cache/vision_features.pt")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 张图, 调试用")
    args = parser.parse_args()

    if args.csv is None:
        _here = os.path.dirname(os.path.abspath(__file__))
        args.csv = os.path.join(os.path.dirname(_here), "csv_data", "005sketch_stage1_per_defect_train_002.csv")

    print(f"[Extract] 图片目录: {args.img_dir}")
    print(f"[Extract] CSV:      {args.csv}")
    print(f"[Extract] 输出:     {args.output}")

    df = pd.read_csv(args.csv)
    unique_images = sorted(df['图像名称'].unique())
    print(f"[Extract] 共 {len(unique_images)} 张不同图片")

    if not unique_images:
        raise ValueError(f"CSV 中没有可提取的图像名称: {args.csv}")

    if args.limit is not None:
        unique_images = unique_images[:args.limit]
        print(f"[Extract] 限制前 {args.limit} 张")

    processor = AutoProcessor.from_pretrained(args.model_id)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
    ).to(device)
    model.eval()

    cache = {}
    failed = []

    for img_name in tqdm(unique_images, desc="Extracting vision feats"):
        img_path = os.path.join(args.img_dir, img_name)
        if not os.path.exists(img_path):
            failed.append((img_name, "file not found"))
            continue

        try:
            grid, embeds = extract_single_image(model, processor, img_path)
            cache[img_name] = {
                "grid_thw": grid,
                "embeds": embeds,
            }
        except Exception as e:
            failed.append((img_name, str(e)))

    print(f"[Extract] 成功: {len(cache)}/{len(unique_images)}, 失败: {len(failed)}")
    if failed:
        print("[Extract] 失败列表 (前 10 条):")
        for name, err in failed[:10]:
            print(f"  {name}: {err}")
        raise RuntimeError(
            f"Vision cache 提取不完整：{len(failed)}/{len(unique_images)} 张失败；"
            "未保存 cache，请先修复失败原因后重试。"
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    torch.save(cache, args.output)
    fsize = os.path.getsize(args.output) / (1024 * 1024)
    print(f"[Extract] 已保存到 {args.output} ({fsize:.1f} MB)")


if __name__ == "__main__":
    main()