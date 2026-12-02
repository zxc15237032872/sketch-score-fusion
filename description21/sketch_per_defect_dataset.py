"""
单缺陷格式的 Dataset：一行 = 一张图 × 一个原子缺陷标签。

新增: vision_cache_path 参数, 指向预提取好的 vision_features.pt。
有 cache 时 __getitem__ 不再 Image.open + vision encoder, 直接返回预提取的 embeds。
没有 cache 时 fallback 到原来的 PIL.Image 路径 (兼容旧调用)。
"""

import os

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


class SketchPerDefectDataset(Dataset):
    DIMENSION_TO_SCORE_COLUMN = {
        '构图': 'composition_score',
        '明暗': 'light_score',
        '质感': 'texture_score',
        '结构': 'structure_score',
    }

    """
    Parameters
    ----------
    img_dir : 图片目录 (cache 存在时可不传)
    csv_file : 单缺陷格式 CSV
    vision_cache_path : 预提取的 vision_features.pt 路径; None 时走 PIL.Image 路径
    transform : 可选的图像变换 (仅无 cache 时生效)
    """

    def __init__(self, img_dir=None, csv_file="005sketch_stage1_per_defect_train.csv",
                 vision_cache_path=None, transform=None):
        self.data = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
        self._vision_cache = None

        required = ['图像名称', 'dimension', 'tag', 'has_defect',
                    'total_score', 'prompt_text', 'target_text']
        missing = [c for c in required if c not in self.data.columns]
        if missing:
            raise ValueError(f"{csv_file} 缺少列: {missing}; 实际列: {list(self.data.columns)}")

        self._uses_precomputed_attr_score = 'attr_score' in self.data.columns
        if not self._uses_precomputed_attr_score:
            missing_score_columns = [
                score_col for score_col in self.DIMENSION_TO_SCORE_COLUMN.values()
                if score_col not in self.data.columns
            ]
            if missing_score_columns:
                raise ValueError(
                    f"{csv_file} 缺少 attr_score，且无法按 dimension 映射属性分；"
                    f"缺少列: {missing_score_columns}; 实际列: {list(self.data.columns)}"
                )

            unknown_dimensions = sorted(
                set(self.data['dimension'].dropna().astype(str))
                - set(self.DIMENSION_TO_SCORE_COLUMN)
            )
            if unknown_dimensions:
                raise ValueError(
                    f"{csv_file} 包含无法映射属性分的 dimension: {unknown_dimensions}; "
                    f"支持值: {list(self.DIMENSION_TO_SCORE_COLUMN)}"
                )

        if vision_cache_path is not None:
            print(f"[Dataset] 加载 vision cache: {vision_cache_path}")
            self._vision_cache = torch.load(vision_cache_path, map_location="cpu", weights_only=False)
            print(f"[Dataset] cache 加载完成, 共 {len(self._vision_cache)} 张图")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_name = str(row['图像名称'])
        dimension = str(row['dimension'])
        attr_score_column = (
            'attr_score'
            if self._uses_precomputed_attr_score
            else self.DIMENSION_TO_SCORE_COLUMN[dimension]
        )

        has_defect = float(row['has_defect'])
        scores = torch.tensor([
            float(row['total_score']),
            float(row[attr_score_column]),
            has_defect,
        ], dtype=torch.float32)

        sample = {
            'prompt': str(row['prompt_text']),
            'target_text': str(row['target_text']),
            'scores': scores,
            'has_defect': torch.tensor(has_defect, dtype=torch.float32),
            'tag': str(row['tag']),
            'dimension': dimension,
            'image_name': img_name,
        }

        if self._vision_cache is not None:
            if img_name not in self._vision_cache:
                raise KeyError(f"vision cache 里没有图片 {img_name}, 请确认预提取脚本覆盖了所有图片")
            entry = self._vision_cache[img_name]
            sample['vision_grid_thw'] = entry['grid_thw'].clone()
            sample['vision_embeds'] = entry['embeds'].clone()
        else:
            img_path = os.path.join(self.img_dir, img_name)
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            sample['image'] = image

        return sample