import os
import pandas as pd
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import StratifiedKFold


class SketchDataset(Dataset):
    """
    Dataset class for multi-attribute sketch evaluation.
    Features:
      1. Reads total scores and attribute scores from CSV.
      2. Auto-scans directories to resolve CSV extension mismatches (.jpg vs .png).
    """

    def __init__(self, csv_path, img_dir, transform=None):
        self.img_dir = img_dir
        self.transform = transform

        self.attr_cols = [
            'artistic_infectivity',
            'composition',
            'details_and_texture',
            'light',
            'structure'
        ]

        self.real_filename_map = {}
        if not os.path.exists(img_dir):
            raise FileNotFoundError(f"Image directory not found: {img_dir}")

        for filename in os.listdir(img_dir):
            if filename.startswith('.'): continue
            name_no_ext = os.path.splitext(filename)[0]
            self.real_filename_map[name_no_ext] = filename

        self.data = []
        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            raise RuntimeError(f"Failed to read CSV file: {csv_path}. Error: {e}")

        for idx, row in df.iterrows():
            raw_name = row['image_name']
            key_name = os.path.splitext(raw_name)[0]

            if key_name in self.real_filename_map:
                attrs = {}
                for col in self.attr_cols:
                    score = int(row[col])
                    score = max(1, min(5, score))
                    attrs[col] = score - 1

                # 不再保存 raw_name / 真实文件名到 data 中，避免潜在的个人信息泄露
                self.data.append({
                    'image_key': key_name,
                    'total_score': float(row['overall_score']),
                    'attrs': attrs
                })

        print(f"[Dataset] Loaded {len(self.data)} images from {csv_path}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        real_filename = self.real_filename_map.get(item['image_key'], None)
        img_path = os.path.join(self.img_dir, real_filename) if real_filename is not None else None

        try:
            if img_path is not None:
                image = Image.open(img_path).convert('L')
            else:
                raise FileNotFoundError("Resolved image path is None")
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            image = Image.new('L', (224, 224))

        if self.transform:
            image = self.transform(image)

        # 返回第四个值为 None（不暴露真实文件名），保留与上层接口兼容性
        return image, torch.tensor(item['total_score'], dtype=torch.float32), item['attrs'], ""


def get_dataloaders(csv_path, img_dir, batch_size=32, fold_idx=0, n_splits=5, seed=42):
    """
    Generates Train/Val DataLoaders using Stratified K-Fold.
    """
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    full_dataset_raw = SketchDataset(csv_path, img_dir, transform=None)

    if len(full_dataset_raw) == 0:
        raise RuntimeError("Dataset is empty! Check your CSV path and Image Directory.")

    indices = np.arange(len(full_dataset_raw))
    stratify_labels = [int(item['total_score'] // 5) for item in full_dataset_raw.data]

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(skf.split(indices, stratify_labels))

    if fold_idx >= n_splits:
        raise ValueError(f"fold_idx {fold_idx} out of range (n_splits={n_splits})")

    train_indices, val_indices = folds[fold_idx]

    print(f"\n[Stratified Split Info] Fold {fold_idx + 1}/{n_splits}")
    print(f"Train size: {len(train_indices)} | Val size: {len(val_indices)}")

    train_dataset = TransformedSubset(full_dataset_raw, train_indices, transform=train_transform)
    val_dataset = TransformedSubset(full_dataset_raw, val_indices, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True)

    return train_loader, val_loader


class TransformedSubset(Dataset):
    def __init__(self, dataset, indices, transform=None):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        original_idx = self.indices[idx]
        image, total, attrs, name = self.dataset[original_idx]
        if self.transform:
            image = self.transform(image)
        # name 现在为 None，仍然按原接口返回以保证兼容性
        return image, total, attrs, name