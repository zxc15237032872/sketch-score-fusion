import os
import csv
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms


class TwoCropsTransform:
    def __init__(self, base_transform):
        self.base_transform = base_transform

    def __call__(self, x):
        q = self.base_transform(x)
        k = self.base_transform(x)
        return [q, k]


class UnlabeledSketchDataset(Dataset):
    def __init__(self, image_dirs, transform=None):
        self.transform = transform
        self.image_files = []

        if isinstance(image_dirs, str):
            image_dirs = [image_dirs]

        valid_exts = {'.jpg', '.jpeg', '.png', '.bmp'}
        print(f"[SSL Data] Scanning input sources: {image_dirs}")

        def detect_id_field(fieldnames):
            for name in ['img', 'image', 'filename', 'file', 'path', 'img_name']:
                if name in fieldnames:
                    return name
            for c in fieldnames:
                lc = c.lower()
                if any(k in lc for k in ('img', 'file', 'path', 'name')):
                    return c
            # fallback to first column
            return fieldnames[0] if fieldnames else None

        for d in image_dirs:
            # support CSV file containing image paths
            if isinstance(d, str) and os.path.isfile(d) and d.lower().endswith('.csv'):
                try:
                    with open(d, 'r', newline='', encoding='utf-8') as f:
                        reader = csv.DictReader(f)
                        field = detect_id_field(reader.fieldnames or [])
                        if field is None:
                            print(f"Warning: no columns found in CSV: {d}")
                            continue
                        for row in reader:
                            val = row.get(field, '')
                            if not val:
                                continue
                            # treat value as path or basename
                            if os.path.isabs(val) or (os.path.sep in val) or ('/' in val):
                                img_path = val
                            else:
                                img_path = val
                            if os.path.splitext(img_path)[1].lower() in valid_exts:
                                self.image_files.append(img_path)
                except Exception as e:
                    print(f"Error reading CSV {d}: {e}")
                continue

            # otherwise treat as directory
            if not os.path.exists(d):
                print(f"Warning: Directory not found: {d}")
                continue

            for root, _, files in os.walk(d):
                for file in files:
                    if os.path.splitext(file)[1].lower() in valid_exts:
                        self.image_files.append(os.path.join(root, file))

        print(f"[SSL Data] Total found {len(self.image_files)} images for pre-training.")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        try:
            image = Image.open(img_path).convert('L')
            if self.transform:
                return self.transform(image)
            return image
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            return self.__getitem__((idx + 1) % len(self.image_files))


def get_ssl_loader(image_dirs, batch_size=64):
    """
    Optimized SimSiam DataLoader for Sketch IQA.
    Preserves geometric invariance and global composition.
    """
    augmentation = [
        transforms.RandomResizedCrop(224, scale=(0.92, 1.0), ratio=(0.95, 1.05)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=3, fill=255),
        transforms.RandomApply([
            transforms.ColorJitter(brightness=0.1, contrast=0.2),
        ], p=0.4),
        transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.3),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ]

    ssl_transform = TwoCropsTransform(transforms.Compose(augmentation))
    dataset = UnlabeledSketchDataset(image_dirs, transform=ssl_transform)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        drop_last=True
    )

    return loader