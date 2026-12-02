import os
import random
import numpy as np
import torch
import torch.optim as optim
import logging
from datetime import datetime
import torch.nn.functional as F
import swanlab

from models.model_resnet50_ssl import get_resnet50_ssl_backbone
from models.resnet_ssl_model import SimSiam, negative_cosine_similarity
from dataloaders.data_processor_ssl3 import get_ssl_loader
# 全数据
# IMAGE_DIRS = ['./dataset_100/unlabeled_sketches_part1/', './dataset_100/unlabeled_sketches_part2/']
# 样例数据: 支持目录或 CSV 路径
# 优先使用环境变量 `SSL_IMAGE_SOURCE`（可为 CSV 全路径），例如:
# export SSL_IMAGE_SOURCE=/root/autodl-tmp/TAVAR1/sketch/all_with_300.csv
src = os.environ.get('SSL_IMAGE_SOURCE', None)
if src and src.lower().endswith('.csv'):
    IMAGE_DIRS = [src]
else:
    IMAGE_DIRS = ['./dataset_100/unlabeled_sketches/']

BATCH_SIZE = 64
# 将预训练轮次设为 80（按你的要求）
EPOCHS = 80
BASE_LR = 0.05
LEARNING_RATE = BASE_LR * (BATCH_SIZE / 256)

CHECKPOINT_DIR = './checkpoints/ssl_pretrain'
LOG_DIR = './logs/ssl_pretrain'
RESUME_PATH = os.path.join(CHECKPOINT_DIR, 'latest_checkpoint.pth')

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

logging.basicConfig(
    filename=os.path.join(LOG_DIR, f'ssl_train_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'),
    level=logging.INFO,
    format='%(asctime)s - %(message)s'
)


def setup_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Random Seed fixed to: {seed}")


def save_clean_checkpoint(model, epoch, filename):
    state_dict = model.state_dict()
    clean_dict = {}
    for k, v in state_dict.items():
        if k.startswith('encoder.'):
            name = k[8:]
            if 'fc' not in name:
                clean_dict[name] = v
    save_path = os.path.join(CHECKPOINT_DIR, filename)
    torch.save(clean_dict, save_path)
    print(f"[Downstream] Clean backbone saved: {filename}")


def save_resume_checkpoint(model, optimizer, scheduler, epoch, filename):
    checkpoint = {
        'epoch': epoch,
        'state_dict': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
    }
    torch.save(checkpoint, filename)
    print(f"[Resume] Full checkpoint saved: {filename}")


def main():
    setup_seed(42)

    swanlab.init(
        project="Sketch-SimSiam-Pretrain",
        experiment_name=f"SimSiam-ResNet50-BS{BATCH_SIZE}-{datetime.now().strftime('%m%d_%H%M')}",

        config={
            "model": "ResNet50",
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "augmentation": "SSL (Composition Safe)",
            "resume": True
        }
    )


    print("=" * 60)
    print(f"Start SimSiam Pre-training")

    train_loader = get_ssl_loader(IMAGE_DIRS, batch_size=BATCH_SIZE)
    steps_per_epoch = len(train_loader)

    backbone = get_resnet50_ssl_backbone(pretrained=True)
    model = SimSiam(backbone).to(device)

    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad: continue
        if 'bias' in name or 'bn' in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer = optim.SGD([
        {'params': decay_params, 'weight_decay': 1e-4},
        {'params': no_decay_params, 'weight_decay': 0.0}
    ], lr=LEARNING_RATE, momentum=0.9)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.cuda.amp.GradScaler()

    start_epoch = 0
    if os.path.exists(RESUME_PATH):
        print(f"Found checkpoint at {RESUME_PATH}, resuming...")
        checkpoint = torch.load(RESUME_PATH, map_location=device)
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        start_epoch = checkpoint['epoch']
        print(f"Resumed from Epoch {start_epoch}")
    else:
        print("No checkpoint found, starting from scratch.")

    model.train()

    for epoch in range(start_epoch, EPOCHS):
        total_loss = 0

        for i, images in enumerate(train_loader):
            if epoch < 5:
                warmup_lr = LEARNING_RATE * ((epoch * steps_per_epoch + i) / (5 * steps_per_epoch))
                for param_group in optimizer.param_groups:
                    param_group['lr'] = warmup_lr

            x1, x2 = images[0].to(device), images[1].to(device)

            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                p1, p2, z1, z2 = model(x1, x2)
                loss = negative_cosine_similarity(p1, z2) / 2 + negative_cosine_similarity(p2, z1) / 2

            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

            if i % 20 == 0:
                with torch.no_grad():
                    z_std = F.normalize(z1, dim=1).std(dim=0).mean().item()
                curr_lr = optimizer.param_groups[0]['lr']

                swanlab.log({
                    "train/loss": loss.item(),
                    "train/std": z_std,
                    "train/lr": curr_lr,
                    "epoch": epoch + 1
                })
                print(
                    f"Ep [{epoch + 1}/{EPOCHS}] Step [{i}/{steps_per_epoch}] Loss: {loss.item():.4f} | Std: {z_std:.4f}")

        avg_loss = total_loss / steps_per_epoch
        if epoch >= 5:
            scheduler.step()

        save_resume_checkpoint(model, optimizer, scheduler, epoch + 1, RESUME_PATH)

        if (epoch + 1) % 10 == 0 or (epoch + 1) == EPOCHS:
            save_filename = f"resnet50_sketch_epoch{epoch + 1}.pth"
            save_clean_checkpoint(model, epoch + 1, save_filename)

    swanlab.finish()


if __name__ == "__main__":
    main()