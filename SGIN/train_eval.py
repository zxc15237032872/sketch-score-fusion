import os
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import swanlab
import random
import pandas as pd
from datetime import datetime
import time
import matplotlib.pyplot as plt
from tqdm import tqdm

from models.sgin_network import SGINet
from dataloaders.data_processor import get_dataloaders
from tools import metrics_tool
from tools import visualization_tool

plt.rcParams['figure.max_open_warning'] = 0


# ================= Ordinal Regression Utils =================

def cumulative_link_loss(logits, targets, reduction='mean', smoothing=0.05):
    batch_size, num_thresholds = logits.size()
    indices = torch.arange(num_thresholds, device=logits.device).expand(batch_size, -1)
    cum_targets = (indices < targets.unsqueeze(1)).float()
    cum_targets = cum_targets * (1.0 - smoothing) + (1.0 - cum_targets) * smoothing
    loss = F.binary_cross_entropy_with_logits(logits, cum_targets, reduction='none')
    loss_per_sample = loss.sum(dim=1)

    if reduction == 'mean':
        return loss_per_sample.mean()
    elif reduction == 'sum':
        return loss_per_sample.sum()
    else:
        return loss_per_sample


def ordinal_predict(logits):
    logits = torch.clamp(logits, min=-12.0, max=12.0)
    cum_probs = torch.sigmoid(logits)
    predictions = torch.sum(cum_probs > 0.5, dim=1) + 1
    predictions = predictions.to(torch.int64).clamp(1, 5)
    return predictions


# ================= Configuration =================
CSV_PATH = './dataset_100/all.csv'
IMAGE_DIR = './dataset_100/alter_sketch/'


BATCH_SIZE = 16
EPOCHS = 100
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 2e-5
SEED = 42

LAMBDA_TOTAL = 0.02
LAMBDA_ATTR = 1.0

ATTRIBUTES = ['artistic_infectivity', 'composition', 'details_and_texture', 'light', 'structure']

LOG_DIR = "./logs/model_evaluation"
CHECKPOINT_DIR = "./checkpoints/model_evaluation"


def format_duration(seconds):
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}h {m}m {s}s"


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def calculate_full_metrics(preds_total, targs_total, preds_attrs, targs_attrs, prefix, gen_visuals=False):
    metrics = {}
    visuals = {}

    m_total = metrics_tool.calculate_metrics_total_score(preds_total, targs_total)
    for k, v in m_total.items():
        metrics[f"{prefix}_{k}"] = v

    if gen_visuals:
        try:
            fig_scatter = visualization_tool.plot_scatter(targs_total, preds_total,
                                                          title=f"{prefix} Total Score Scatter")
            visuals[f"Visual/{prefix}_Scatter_Plot_Total"] = swanlab.Image(fig_scatter)
        except Exception as e:
            print(f"Warning: Failed to plot scatter: {e}")

    avg_containers = {'SROCC': [], 'QWK': [], 'ACC': [], 'Kendall': [], 'MSE': []}

    for key in ATTRIBUTES:
        m_attr = metrics_tool.calculate_metrics_attribute(preds_attrs[key], targs_attrs[key])

        if gen_visuals:
            try:
                cm = m_attr['Confusion_Matrix']
                fig_cm = visualization_tool.plot_confusion_matrix(cm, classes=[1, 2, 3, 4, 5])
                visuals[f"Visual/{prefix}_Confusion_Matrix_{key}"] = swanlab.Image(fig_cm)
            except Exception as e:
                print(f"Warning: Failed to plot CM for {key}: {e}")

        for sub_key, val in m_attr.items():
            if isinstance(val, dict) or sub_key == 'Confusion_Matrix':
                continue
            metrics[f"{prefix}_{key}_{sub_key}"] = val

            if sub_key in avg_containers:
                avg_containers[sub_key].append(val)

    metrics[f'{prefix}_Avg_Attr_SROCC'] = np.mean(avg_containers['SROCC'])
    metrics[f'{prefix}_Avg_Attr_QWK'] = np.mean(avg_containers['QWK'])
    metrics[f'{prefix}_Avg_Attr_ACC'] = np.mean(avg_containers['ACC'])
    metrics[f'{prefix}_Avg_Attr_Kendall'] = np.mean(avg_containers['Kendall'])
    metrics[f'{prefix}_Avg_Attr_MSE'] = np.mean(avg_containers['MSE'])

    return metrics, visuals


def train_one_epoch(model, loader, optimizer, criterion_total, device, epoch):
    model.train()
    running_loss = 0.0

    preds_total, targs_total = [], []
    preds_attrs = {k: [] for k in ATTRIBUTES}
    targs_attrs = {k: [] for k in ATTRIBUTES}

    pbar = tqdm(loader, desc=f"Train Epoch {epoch}", leave=False)

    for batch_data in pbar:
        images, total_targets, attr_targets_dict, _ = batch_data

        images = images.to(device)
        total_targets = total_targets.to(device).float().view(-1, 1)

        pred_total, pred_attrs_dict = model(images)

        loss_total = criterion_total(pred_total, total_targets)

        loss_attrs = 0.0
        target_attrs_long = {}
        for key in ATTRIBUTES:
            target_attrs_long[key] = attr_targets_dict[key].to(device).long()
            loss_attrs += cumulative_link_loss(pred_attrs_dict[key], target_attrs_long[key])

        loss = (LAMBDA_TOTAL * loss_total) + (LAMBDA_ATTR * loss_attrs)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        preds_total.extend(pred_total.detach().cpu().numpy().flatten())
        targs_total.extend(total_targets.detach().cpu().numpy().flatten())

        for key in ATTRIBUTES:
            preds_int = ordinal_predict(pred_attrs_dict[key].detach())
            preds_attrs[key].extend(preds_int.cpu().numpy())
            targs_attrs[key].extend(target_attrs_long[key].cpu().numpy() + 1)

    avg_loss = running_loss / len(loader)

    metrics, _ = calculate_full_metrics(preds_total, targs_total, preds_attrs, targs_attrs, prefix="Train",
                                        gen_visuals=False)
    metrics['Train_Loss'] = avg_loss

    return metrics


def validate(model, loader, device, epoch):
    model.eval()

    preds_total, targs_total = [], []
    preds_attrs = {k: [] for k in ATTRIBUTES}
    targs_attrs = {k: [] for k in ATTRIBUTES}

    with torch.no_grad():
        for batch_data in loader:
            images, total_targets, attr_targets_dict, _ = batch_data
            images = images.to(device)

            p_total, p_attrs_dict = model(images)

            preds_total.extend(p_total.cpu().numpy().flatten())
            targs_total.extend(total_targets.numpy().flatten())

            for key in ATTRIBUTES:
                preds_int = ordinal_predict(p_attrs_dict[key])
                preds_attrs[key].extend(preds_int.cpu().numpy())
                targs_attrs[key].extend(attr_targets_dict[key].numpy() + 1)

    gen_visuals = (epoch == 0) or ((epoch + 1) % 5 == 0)

    metrics, visuals = calculate_full_metrics(preds_total, targs_total, preds_attrs, targs_attrs, prefix="Val",
                                              gen_visuals=gen_visuals)

    return metrics, visuals


def save_vertical_csv(metrics_dict, filepath):
    data = [[k, v] for k, v in metrics_dict.items()]
    df = pd.DataFrame(data, columns=['Metric', 'Value'])
    df.to_csv(filepath, index=False)


def run_experiment(fold_idx=0):
    setup_seed(SEED)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"SGINet_Fold{fold_idx}_{timestamp}"

    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    swanlab.init(
        project="Sketch_Assessment_SGINet",
        experiment_name=run_name,

        config={
            "model": "SGINet",
            "fold": fold_idx,
            "batch_size": BATCH_SIZE,
            "lr": LEARNING_RATE,
            "seed": SEED,
            "loss_weights": f"Total:{LAMBDA_TOTAL}, Attr:{LAMBDA_ATTR}",
            "ssl_pretrained": True
        }
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = get_dataloaders(CSV_PATH, IMAGE_DIR, BATCH_SIZE, fold_idx, seed=SEED)

    # =========================================================================
    # 1. 模型初始化
    # =========================================================================
    model = SGINet(pretrained=False).to(device)

    # =========================================================================
    # 2. 加载 SSL 预训练权重 (保留原版强大的映射与通道匹配逻辑)
    # =========================================================================
    ssl_checkpoint_path = './checkpoints/ssl_pretrain/resnet50_sketch_epoch100.pth'


    if os.path.exists(ssl_checkpoint_path):
        print(f"Loading SSL Pretrained weights from: {ssl_checkpoint_path}")
        checkpoint = torch.load(ssl_checkpoint_path, map_location=device)

        new_state_dict = {}
        for k, v in checkpoint.items():
            if k.startswith('backbone.'):
                new_key = k.replace('backbone.', '')
                new_state_dict[new_key] = v
            elif 'fc' in k:
                continue
            else:
                new_state_dict[k] = v

        target_model = model.backbone if hasattr(model, 'backbone') else model

        if 'conv1.weight' in new_state_dict:
            ssl_conv1_shape = new_state_dict['conv1.weight'].shape
            if ssl_conv1_shape[1] == 1 and target_model.conv1.in_channels == 3:
                print(">> [Auto-Fix] Converting model first layer to 1-channel to match SSL weights.")
                target_model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False).to(device)

        msg = target_model.load_state_dict(new_state_dict, strict=False)
        print(f">> Weights Loaded! Missing keys: {len(msg.missing_keys)}")

    else:
        print(f"Warning: SSL Checkpoint not found at {ssl_checkpoint_path}")
    # =========================================================================

    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=2, eta_min=1e-6)

    criterion_total = nn.MSELoss()

    best_total_srocc = -1.0
    best_avg_attr_srocc = -1.0

    csv_log_path = os.path.join(LOG_DIR, f"{run_name}_training_log.csv")
    final_expert_csv, final_student_csv = None, None

    print(f">>> Start Training Fold {fold_idx} (SSL Initialized)...")

    for epoch in range(EPOCHS):
        start_time = time.time()
        current_lr = optimizer.param_groups[0]['lr']

        train_metrics = train_one_epoch(model, train_loader, optimizer, criterion_total, device, epoch)
        val_metrics, val_visuals = validate(model, val_loader, device, epoch)

        scheduler.step()

        log_entry = {'Epoch': epoch + 1, 'LR': current_lr}
        log_entry.update(train_metrics)
        log_entry.update(val_metrics)

        swan_log = log_entry.copy()
        swan_log.update(val_visuals)
        swanlab.log(swan_log)

        print(f"Epoch {epoch + 1} | Loss: {train_metrics['Train_Loss']:.4f} | "
              f"ACC: {val_metrics['Val_Avg_Attr_ACC']:.4f} | "
              f"Kendall: {val_metrics['Val_Avg_Attr_Kendall']:.4f} | "
              f"MSE: {val_metrics['Val_Avg_Attr_MSE']:.4f} | "
              f"QWK: {val_metrics['Val_Avg_Attr_QWK']:.4f} | "
              f"Attr_SROCC: {val_metrics['Val_Avg_Attr_SROCC']:.4f} | "
              f"T_SROCC: {val_metrics['Val_Total_SROCC']:.4f} | "
              f"T_PLCC: {val_metrics['Val_Total_PLCC']:.4f} | "
              f"T_RMSE: {val_metrics['Val_Total_RMSE']:.4f} | "
              f"T_MAE: {val_metrics['Val_Total_MAE']:.4f}")

        df_log = pd.DataFrame([log_entry])
        if epoch == 0:
            df_log.to_csv(csv_log_path, index=False)
        else:
            df_log.to_csv(csv_log_path, mode='a', header=False, index=False)

        if val_metrics['Val_Total_SROCC'] > best_total_srocc:
            best_total_srocc = val_metrics['Val_Total_SROCC']
            ckpt_path = os.path.join(CHECKPOINT_DIR, f"{run_name}_best_expert.pth")
            torch.save(model.state_dict(), ckpt_path)
            report_path = os.path.join(LOG_DIR, f"{run_name}_best_expert_report.csv")
            save_vertical_csv(log_entry, report_path)
            final_expert_csv = report_path

        if val_metrics['Val_Avg_Attr_SROCC'] > best_avg_attr_srocc:
            best_avg_attr_srocc = val_metrics['Val_Avg_Attr_SROCC']
            ckpt_path = os.path.join(CHECKPOINT_DIR, f"{run_name}_best_student.pth")
            torch.save(model.state_dict(), ckpt_path)
            report_path = os.path.join(LOG_DIR, f"{run_name}_best_student_report.csv")
            save_vertical_csv(log_entry, report_path)
            final_student_csv = report_path

        epoch_duration = time.time() - start_time
        print(f"Epoch [{epoch + 1}/{EPOCHS}] Completed, Time: {epoch_duration:.2f}s")

    swanlab.finish()
    return final_expert_csv, final_student_csv


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--fold', type=int, default=0, help='Fold index (0-4)')
    parser.add_argument('--run_all', action='store_true', help='Run all 5 folds')
    args = parser.parse_args()

    if args.run_all:
        print(">>> Running ALL 5 Folds...")
        e_files, s_files = [], []
        for f in range(5):
            e, s = run_experiment(f)
            e_files.append(e)
            s_files.append(s)
    else:
        run_experiment(args.fold)