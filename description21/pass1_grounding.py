"""Pass 1 Grounding 缓存的结构化解析与向后兼容读取。"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple


_NUMBER = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+))"
_FOUR_COORDINATE_PATTERN = re.compile(
    rf"[\[（(]\s*{_NUMBER}\s*[,，]\s*{_NUMBER}\s*[,，]\s*"
    rf"{_NUMBER}\s*[,，]\s*{_NUMBER}\s*[\]）)]"
)
_TWO_POINT_PATTERN = re.compile(
    rf"[\[（(]\s*{_NUMBER}\s*[,，]\s*{_NUMBER}\s*[\]）)]\s*"
    rf"[,，、至到\-~]*\s*[\[（(]\s*{_NUMBER}\s*[,，]\s*"
    rf"{_NUMBER}\s*[\]）)]"
)
_GROUNDING_BLOCK_PATTERN = re.compile(
    r"<grounding>\s*(.*?)\s*</grounding>", re.IGNORECASE | re.DOTALL
)
_JSON_CODE_BLOCK_PATTERN = re.compile(
    r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL
)


@dataclass(frozen=True)
class GroundingRegion:
    """一个归一化到 0-1000 的 Pass 1 候选局部区域。"""

    box: Tuple[float, float, float, float]
    description: str = ""
    confidence: float = 1.0

    def as_dict(self) -> Dict[str, object]:
        """转换为可写入 JSON 缓存的稳定结构。"""
        return {
            "box": [float(value) for value in self.box],
            "description": self.description,
            "confidence": float(self.confidence),
        }


@dataclass(frozen=True)
class GroundingRecord:
    """一张图的 Pass 1 原始文本与可用于 ROI 池化的候选区域。"""

    text: str
    regions: Tuple[GroundingRegion, ...]


def _normalize_box(values: Sequence[object]) -> Optional[Tuple[float, float, float, float]]:
    """验证并规范化一个 [x1, y1, x2, y2] 框；非法框返回 None。"""
    if len(values) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(value) for value in values)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
        return None

    # 兼容某些模型输出的 0-1 浮点坐标；规范提示仍要求 0-1000。
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.0:
        x1, y1, x2, y2 = (value * 1000.0 for value in (x1, y1, x2, y2))
    if min(x1, y1, x2, y2) < 0.0 or max(x1, y1, x2, y2) > 1000.0:
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _normalize_confidence(value: object) -> float:
    """将可选置信度限制到 [0, 1]；缺失时使用 1 表示未校准。"""
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(confidence):
        return 1.0
    return min(max(confidence, 0.0), 1.0)


def _region_from_mapping(value: Mapping[str, object]) -> Optional[GroundingRegion]:
    """读取新缓存中一个结构化 region 对象。"""
    raw_box = value.get("box", value.get("bbox", value.get("bounds")))
    if not isinstance(raw_box, Sequence) or isinstance(raw_box, (str, bytes)):
        return None
    box = _normalize_box(raw_box)
    if box is None:
        return None
    description = value.get("description", value.get("text", value.get("evidence", "")))
    return GroundingRegion(
        box=box,
        description=str(description),
        confidence=_normalize_confidence(value.get("confidence", 1.0)),
    )


def _deduplicate_regions(
    regions: Iterable[GroundingRegion],
    max_regions: int,
) -> Tuple[GroundingRegion, ...]:
    """按框坐标去重，并保留最靠前的有限数量候选区域。"""
    if max_regions <= 0:
        raise ValueError("max_regions 必须为正整数")
    deduplicated = []
    seen = set()
    for region in regions:
        key = tuple(round(value, 3) for value in region.box)
        if key in seen:
            continue
        seen.add(key)
        deduplicated.append(region)
        if len(deduplicated) >= max_regions:
            break
    return tuple(deduplicated)


def parse_structured_regions(
    payload: object,
    max_regions: int,
) -> Tuple[GroundingRegion, ...]:
    """解析缓存中可选的 ``regions`` 字段。"""
    if isinstance(payload, Mapping):
        payload = payload.get("regions", payload.get("items", []))
    if not isinstance(payload, Sequence) or isinstance(payload, (str, bytes)):
        return ()
    regions = []
    for value in payload:
        if isinstance(value, Mapping):
            region = _region_from_mapping(value)
            if region is not None:
                regions.append(region)
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            box = _normalize_box(value)
            if box is not None:
                regions.append(GroundingRegion(box=box))
    return _deduplicate_regions(regions, max_regions)


def _parse_json_candidates(text: str, max_regions: int) -> Tuple[GroundingRegion, ...]:
    """尝试读取 Grounding 标签或 Markdown JSON 块中的结构化区域。"""
    candidates = [text.strip()]
    candidates.extend(match.group(1).strip() for match in _GROUNDING_BLOCK_PATTERN.finditer(text))
    candidates.extend(match.group(1).strip() for match in _JSON_CODE_BLOCK_PATTERN.finditer(text))
    for candidate in candidates:
        if not candidate:
            continue
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        regions = parse_structured_regions(payload, max_regions)
        if regions:
            return regions
    return ()


def parse_grounding_regions(text: str, max_regions: int = 8) -> Tuple[GroundingRegion, ...]:
    """
    从旧版自由文本或新版结构化 JSON 中解析候选框。

    旧缓存通常只含 ``texts``，因此需要兼容 ``[x1, y1, x2, y2]``、
    ``(x1, y1), (x2, y2)`` 和 Qwen 常见的 ``<box>`` 风格坐标。
    """
    if not isinstance(text, str):
        raise TypeError(f"Pass 1 Grounding 文本必须是 str，实际为 {type(text).__name__}")
    structured = _parse_json_candidates(text, max_regions)
    if structured:
        return structured

    regions = []
    for match in _FOUR_COORDINATE_PATTERN.finditer(text):
        box = _normalize_box(match.groups())
        if box is not None:
            regions.append(GroundingRegion(box=box))
    for match in _TWO_POINT_PATTERN.finditer(text):
        box = _normalize_box(match.groups())
        if box is not None:
            regions.append(GroundingRegion(box=box))
    return _deduplicate_regions(regions, max_regions)


def serialize_regions(regions: Iterable[GroundingRegion]) -> list[Dict[str, object]]:
    """将 region 对象序列化为 JSON 数组。"""
    return [region.as_dict() for region in regions]


def load_grounding_records(
    path: str,
    normalize_key: Callable[[str], str],
    max_regions: int = 8,
) -> Dict[str, GroundingRecord]:
    """
    加载 Pass 1 缓存，并兼容旧版仅文本的 ``two_pass_grounding_v1`` 文件。

    对旧缓存，区域框从文本即时解析；对新缓存，优先使用显式 ``regions`` 字段。
    """
    cache_path = Path(path)
    if not cache_path.is_file():
        raise FileNotFoundError(
            f"找不到 Pass 1 缓存: {cache_path}；请先运行 extract_pass1_grounding.py"
        )
    with cache_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, Mapping) or not isinstance(payload.get("texts"), Mapping):
        raise ValueError(
            f"Pass 1 缓存格式无效: {cache_path}；期望顶层包含 texts 对象"
        )

    raw_regions = payload.get("regions", {})
    if raw_regions is None:
        raw_regions = {}
    if not isinstance(raw_regions, Mapping):
        raise ValueError(f"Pass 1 缓存的 regions 必须是对象: {cache_path}")

    normalized_regions = {
        normalize_key(str(key)): value for key, value in raw_regions.items()
    }
    records: Dict[str, GroundingRecord] = {}
    for raw_key, raw_text in payload["texts"].items():
        key = normalize_key(str(raw_key))
        text = str(raw_text)
        explicit_regions = parse_structured_regions(
            normalized_regions.get(key, ()),
            max_regions=max_regions,
        )
        regions = explicit_regions or parse_grounding_regions(
            text,
            max_regions=max_regions,
        )
        previous = records.get(key)
        record = GroundingRecord(text=text, regions=regions)
        if previous is not None and previous != record:
            raise ValueError(f"Pass 1 缓存中图片键 {key} 出现冲突记录")
        records[key] = record
    return records
