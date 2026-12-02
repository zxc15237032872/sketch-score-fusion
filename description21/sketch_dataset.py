import os
import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class SketchStage1Dataset(Dataset):
    def __init__(self, img_dir, csv_file="005sketch_stage1_fixed_train.csv", transform=None):
        self.data = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        img_path = os.path.join(self.img_dir, str(row['图像名称']))
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)

        scores = torch.tensor([
            row['total_score'],
            row['composition_score'],
            row['structure_score'],
            row['light_score'],
            row['texture_score'],
            row['appeal_score']
        ], dtype=torch.float32)

        is_negative = torch.tensor(row['is_negative'], dtype=torch.float32)
        prompt = str(row['prompt_text'])
        target_text = str(row['target_text'])

        return {
            'image': image,
            'prompt': prompt,
            'target_text': target_text,
            'scores': scores,
            'is_negative': is_negative
        }