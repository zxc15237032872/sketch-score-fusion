"""
为 Dense Patch MIL Two-Pass 离线生成 Pass 1 全图视觉摘要。

每张图片只生成一次，输出 JSON 缓存。训练阶段读取该缓存，而不是对同一图片的
25 个单缺陷 Tag 行重复调用 Qwen.generate()。

运行示例：
    python extract_pass1_grounding.py --out /workspace/cache/pass1_grounding.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from pass1_grounding import (
    GroundingRecord,
    GroundingRegion,
    load_grounding_records,
    parse_grounding_regions,
    serialize_regions,
)
from sgin_teacher import normalize_image_key


DEFAULT_MODEL_ID = "/app/model_cache/pretrained/Qwen2.5-VL-7B-Instruct"
DEFAULT_IMAGE_DIR = "/workspace/data/unpack_5be0a/alter_sketch1"

PASS1_PROMPT = """你是素描细粒度视觉分析器。请只基于图像可见内容，简洁总结构图、明暗、
质感和头部结构中可观察到、值得后续 Tag 诊断参考的视觉现象。

不要给总分、属性分、缺陷标签的最终结论，也不要编造坐标框。请优先只输出如下 JSON，
并放在 <evidence> 与 </evidence> 标签之间：
<evidence>
{"observations":[
  {"dimension":"构图","description":"可观察到的画面关系"},
  {"dimension":"明暗","description":"可观察到的明暗关系"}
]}
</evidence>

描述必须基于图像可见内容，简洁、具体，但不得把候选观察写成最终判定。"""


def _read_cache(path: str, max_regions: int) -> Dict[str, GroundingRecord]:
    """读取正式或断点缓存，并兼容旧版只有 texts 的缓存。"""
    if not os.path.exists(path):
        return {}
    return load_grounding_records(
        path=path,
        normalize_key=normalize_image_key,
        max_regions=max_regions,
    )


def _write_cache(
    path: str,
    texts: Mapping[str, str],
    regions: Mapping[str, Sequence[GroundingRegion]],
    model_id: str,
    csv_path: str,
    image_dir: str,
) -> None:
    """原子写入指定缓存路径；正式缓存与断点续跑缓存都复用该格式。"""
    payload = {
        "format": "two_pass_grounding_v2",
        "model_id": model_id,
        "source_csv": os.path.abspath(csv_path),
        "image_dir": os.path.abspath(image_dir),
        "prompt": PASS1_PROMPT,
        "num_images": len(texts),
        "texts": texts,
        "regions": {
            key: serialize_regions(regions.get(key, ()))
            for key in texts
        },
    }
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
    os.replace(temp_path, output_path)


def _find_images(image_dir: str) -> Dict[str, str]:
    """建立规范化图片键到真实文件名的映射，兼容 CSV 与磁盘扩展名不一致。"""
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"图片目录不存在: {image_dir}")

    image_map: Dict[str, str] = {}
    for filename in os.listdir(image_dir):
        if filename.startswith("."):
            continue
        path = os.path.join(image_dir, filename)
        if os.path.isfile(path):
            image_map[normalize_image_key(filename)] = path
    if not image_map:
        raise RuntimeError(f"图片目录中没有可用文件: {image_dir}")
    return image_map


def _load_image_names(csv_path: str) -> List[str]:
    """从图片级或单缺陷 CSV 中读取去重后的图片键。"""
    dataframe = pd.read_csv(csv_path)
    name_column = "image_name" if "image_name" in dataframe.columns else "图像名称"
    if name_column not in dataframe.columns:
        raise ValueError(
            f"{csv_path} 缺少 image_name 或 图像名称列，实际列为 {list(dataframe.columns)}"
        )
    return list(
        dict.fromkeys(
            normalize_image_key(name) for name in dataframe[name_column].tolist()
        )
    )


@torch.no_grad()
def generate_grounding_text(
    model: Qwen2_5_VLForConditionalGeneration,
    processor: AutoProcessor,
    image_path: str,
    max_new_tokens: int,
) -> str:
    """针对单张图片生成 Pass 1 Grounding 文本。"""
    with Image.open(image_path) as source_image:
        image = source_image.convert("RGB")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": PASS1_PROMPT},
            ],
        }
    ]
    chat_text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=[chat_text],
        images=[image],
        padding=True,
        return_tensors="pt",
    )
    device = next(model.parameters()).device
    inputs = {
        name: value.to(device) if torch.is_tensor(value) else value
        for name, value in inputs.items()
    }

    generated_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
    )
    prompt_length = inputs["input_ids"].shape[1]
    new_token_ids = generated_ids[:, prompt_length:]  # [1, L_all] -> [1, L_generated]
    generated_text = processor.batch_decode(
        new_token_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()
    if not generated_text:
        raise RuntimeError(f"Qwen 未为图片生成有效 Pass 1 文本: {image_path}")
    return generated_text


def extract(
    model_id: str,
    csv_path: str,
    image_dir: str,
    output_path: str,
    max_new_tokens: int,
    max_regions: int,
    device: torch.device,
    limit: Optional[int] = None,
    resume: bool = True,
) -> None:
    """生成完整缓存；任一图片失败时显式失败且不覆盖正式缓存。"""
    image_keys = _load_image_names(csv_path)
    if limit is not None:
        image_keys = image_keys[:limit]
    if not image_keys:
        raise ValueError(f"{csv_path} 中没有可处理的图片")

    image_map = _find_images(image_dir)
    missing_files = [key for key in image_keys if key not in image_map]
    if missing_files:
        raise FileNotFoundError(
            f"图片目录缺少 {len(missing_files)} 张 CSV 图片，前几个: {missing_files[:5]}"
        )

    partial_path = output_path + ".partial"
    if resume:
        cached_records: Dict[str, GroundingRecord] = {}
        if os.path.exists(output_path):
            cached_records.update(_read_cache(output_path, max_regions=max_regions))
        if os.path.exists(partial_path):
            cached_records.update(_read_cache(partial_path, max_regions=max_regions))
    else:
        cached_records = {}
    needed_keys = [key for key in image_keys if key not in cached_records]
    print(
        f"[Pass1] 图片数={len(image_keys)}，已有缓存={len(image_keys) - len(needed_keys)}，"
        f"待生成={len(needed_keys)}"
    )

    if needed_keys:
        processor = AutoProcessor.from_pretrained(model_id)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        ).to(device)
        model.eval()

        failures: List[Tuple[str, str]] = []
        for index, image_key in enumerate(tqdm(needed_keys, desc="Pass 1 Grounding"), start=1):
            try:
                generated_text = generate_grounding_text(
                    model=model,
                    processor=processor,
                    image_path=image_map[image_key],
                    max_new_tokens=max_new_tokens,
                )
                cached_records[image_key] = GroundingRecord(
                    text=generated_text,
                    regions=parse_grounding_regions(
                        generated_text,
                        max_regions=max_regions,
                    ),
                )
            except Exception as error:
                failures.append((image_key, str(error)))
            if index % 10 == 0 or index == len(needed_keys):
                _write_cache(
                    path=partial_path,
                    texts={
                        key: record.text for key, record in cached_records.items()
                    },
                    regions={
                        key: record.regions for key, record in cached_records.items()
                    },
                    model_id=model_id,
                    csv_path=csv_path,
                    image_dir=image_dir,
                )

        if failures:
            print("[Pass1] 失败样例：")
            for image_key, message in failures[:10]:
                print(f"  {image_key}: {message}")
            raise RuntimeError(
                f"Pass 1 Grounding 生成不完整：{len(failures)}/{len(needed_keys)} 张失败；"
                f"已保留断点续跑缓存 {partial_path}，修复后直接重新运行。"
            )

    final_records = {key: cached_records[key] for key in image_keys}
    _write_cache(
        path=output_path,
        texts={key: record.text for key, record in final_records.items()},
        regions={key: record.regions for key, record in final_records.items()},
        model_id=model_id,
        csv_path=csv_path,
        image_dir=image_dir,
    )
    if os.path.exists(partial_path):
        os.remove(partial_path)
    print(f"[Pass1] 已写入 {len(final_records)} 张图片的视觉摘要缓存: {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="离线生成 Two-Pass 方法的 Pass 1 Grounding 文本缓存"
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--csv",
        default="/workspace/data/csv_data/all.csv",
        help="图片级 all.csv 或单缺陷 CSV；只按唯一图片生成一次",
    )
    parser.add_argument("--img-dir", default=DEFAULT_IMAGE_DIR)
    parser.add_argument(
        "--out",
        default="/workspace/cache/pass1_grounding.json",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--max-regions",
        type=int,
        default=8,
        help="每张图写入缓存并供 ROI 分支使用的最多候选区域数",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="忽略同路径已有缓存并重新生成全部图片",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_new_tokens <= 0:
        raise ValueError("--max-new-tokens 必须为正整数")
    if args.max_regions <= 0:
        raise ValueError("--max-regions 必须为正整数")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit 必须为正整数")

    extract(
        model_id=args.model_id,
        csv_path=args.csv,
        image_dir=args.img_dir,
        output_path=args.out,
        max_new_tokens=args.max_new_tokens,
        max_regions=args.max_regions,
        device=torch.device(args.device),
        limit=args.limit,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
