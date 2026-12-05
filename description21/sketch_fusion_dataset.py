"""
融合架构专用 Dataset：一行 = 一张图 × 一个原子缺陷标签。
与旧版 SketchPerDefectDataset 的区别：
  1. 默认读 per_defect_train_002.csv（有完整 6 个属性分列 + appeal_score）
  2. 返回完整 7 值 score 向量 [total, composition, light, texture, structure, appeal, has_defect]
  3. 不再按 dimension 取单属性分
"""

import os

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


SCORE_COLUMNS = [
    'total_score',
    'composition_score',
    'light_score',
    'texture_score',
    'structure_score',
    'appeal_score',
]

REQUIRED_COLUMNS = [
    '图像名称', 'dimension', 'tag', 'has_defect',
    'prompt_text', 'target_text',
] + SCORE_COLUMNS


class SketchFusionDataset(Dataset):
    """
    Parameters
    ----------
    img_dir : 图片目录 (训练 SGIN 分支时必须提供, 即使有 vision cache)
    csv_file : 单缺陷格式 CSV (默认 per_defect_train_002.csv, 有完整属性分列)
    vision_cache_path : 预提取的 vision_features.pt 路径; None 时走 PIL.Image 路径
    transform : 可选的图像变换 (Qwen 侧; 仅无 cache 时生效)
    sgin_transform : SGIN 侧的 224×224 灰度归一化变换, 有 cache 时也会加载原图
    """

    def __init__(self, img_dir=None, csv_file="005sketch_stage1_per_defect_train_002.csv",
                 vision_cache_path=None, transform=None, sgin_transform=None):
        self.data = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
        self.sgin_transform = sgin_transform
        self._vision_cache = None

        missing = [c for c in REQUIRED_COLUMNS if c not in self.data.columns]
        if missing:
            raise ValueError(
                f"{csv_file} 缺少列: {missing}; "
                f"实际列: {list(self.data.columns)}; "
                f"需要: {REQUIRED_COLUMNS}"
            )

        if vision_cache_path is not None:
            print(f"[FusionDataset] 加载 vision cache: {vision_cache_path}")
            self._vision_cache = torch.load(vision_cache_path, map_location="cpu", weights_only=False)
            print(f"[FusionDataset] cache 加载完成, 共 {len(self._vision_cache)} 张图")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_name = str(row['图像名称'])

        scores = torch.tensor([
            float(row['total_score']),
            float(row['composition_score']),
            float(row['light_score']),
            float(row['texture_score']),
            float(row['structure_score']),
            float(row['appeal_score']),
            float(row['has_defect']),
        ], dtype=torch.float32)

        sample = {
            'prompt': str(row['prompt_text']),
            'target_text': str(row['target_text']),
            'scores': scores,
            'has_defect': torch.tensor(float(row['has_defect']), dtype=torch.float32),
            'tag': str(row['tag']),
            'dimension': str(row['dimension']),
            'image_name': img_name,
        }

        if self._vision_cache is not None:
            if img_name not in self._vision_cache:
                raise KeyError(f"vision cache 里没有图片 {img_name}, 请确认预提取脚本覆盖了所有图片")
            entry = self._vision_cache[img_name]
            sample['vision_grid_thw'] = entry['grid_thw'].clone()
            sample['vision_embeds'] = entry['embeds'].clone()
            # SGIN 分支每一步都需要原图（224×224 灰度），cache 只服务 Qwen
            if self.sgin_transform is not None:
                sample['sgin_image'] = self.sgin_transform(self._load_image(img_name))
        else:
            raw_image = self._load_image(img_name)
            if self.sgin_transform is not None:
                sample['sgin_image'] = self.sgin_transform(raw_image)
            sample['image'] = (
                self.transform(raw_image) if self.transform is not None else raw_image
            )

        return sample

    def _load_image(self, img_name):
        if self.img_dir is None:
            raise ValueError(
                f"加载 {img_name} 需要 img_dir；训练 SGIN 分支时必须传 img_dir"
            )
        img_path = os.path.join(self.img_dir, img_name)
        return Image.open(img_path).convert('RGB')