import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    mean_squared_error,
    roc_auc_score,
)


# 单缺陷格式: 每行只属于一个维度, 所以每次前向只预测 1 个属性分。
#   pred_scores   [N, 2] = [total_score, attr_score]
#   target_scores [N, 3] = [total_score, attr_score, has_defect]
# attr_score 的具体维度由数据行的 dimension 列决定 (构图/明暗/质感/结构),
# 因此不再有 5 个固定的属性输出头, 也就没有逐维度的指标拆分。
ATTR_NAME_CN = '属性分'


def cumulative_link_loss(logits, targets, num_classes=5, smoothing=0.05, reduction='mean'):
    num_thresholds = num_classes - 1
    indices = torch.arange(num_thresholds, device=logits.device, dtype=logits.dtype).expand(logits.size(0), -1)
    cum_targets = (indices < (targets.unsqueeze(1) - 1).to(logits.dtype)).to(logits.dtype)
    cum_targets = cum_targets * (1.0 - smoothing) + (1.0 - cum_targets) * smoothing
    loss = F.binary_cross_entropy_with_logits(logits, cum_targets, reduction='none')
    loss_per_sample = loss.mean(dim=1)

    if reduction == 'mean':
        return loss_per_sample.mean()
    elif reduction == 'sum':
        return loss_per_sample.sum()
    return loss_per_sample


def ordinal_attr_loss(attr_logits, target_attr_scores, num_classes=5, smoothing=0.05):
    """
    attr_logits: [B, num_attrs, num_thresholds] 累计阈值 logits
    target_attr_scores: [B, num_attrs] 取值 1..5 的分数

    单缺陷格式下 num_attrs == 1, 循环退化成一次 cumulative_link_loss;
    保留循环是为了兼容旧 checkpoint 的多头布局。
    """
    target_long = target_attr_scores.round().long()
    num_attrs = attr_logits.size(1)
    loss = 0.0
    for i in range(num_attrs):
        loss = loss + cumulative_link_loss(attr_logits[:, i, :], target_long[:, i],
                                           num_classes=num_classes, smoothing=smoothing)
    return loss / num_attrs


def ordinal_predict(logits, num_classes=5):
    num_thresholds = num_classes - 1
    logits = torch.clamp(logits, min=-12.0, max=12.0)
    cum_probs = torch.sigmoid(logits)
    predictions = torch.sum(cum_probs > 0.5, dim=1) + 1
    return predictions.to(torch.int64).clamp(1, num_classes)


def calculate_metrics_attribute(y_pred, y_true):
    y_pred = np.array(y_pred).reshape(-1)
    y_true = np.array(y_true).reshape(-1)

    y_pred = np.round(y_pred).astype(int)
    y_true = np.round(y_true).astype(int)
    y_pred = np.clip(y_pred, 1, 5)
    y_true = np.clip(y_true, 1, 5)

    if len(np.unique(y_pred)) < 2 or len(np.unique(y_true)) < 2:
        srocc = 0.0
    else:
        srocc, _ = stats.spearmanr(y_true, y_pred)
        if np.isnan(srocc):
            srocc = 0.0

    kendall, _ = stats.kendalltau(y_true, y_pred, variant='b')
    if np.isnan(kendall):
        kendall = 0.0

    qwk = cohen_kappa_score(y_true, y_pred, labels=[1, 2, 3, 4, 5], weights='quadratic')
    if np.isnan(qwk):
        qwk = 0.0

    if len(np.unique(y_pred)) < 2:
        plcc = 0.0
    else:
        plcc, _ = stats.pearsonr(y_true, y_pred)
        if np.isnan(plcc):
            plcc = 0.0

    acc = np.mean(y_pred == y_true)
    acc_tol1 = np.mean(np.abs(y_pred - y_true) <= 1)

    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))

    labels = [1, 2, 3, 4, 5]
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    row_sums = cm.sum(axis=1)
    class_acc = np.divide(
        cm.diagonal(), row_sums,
        out=np.zeros_like(cm.diagonal(), dtype=float),
        where=row_sums != 0
    )
    class_acc_dict = {f'Acc_Score_{i+1}': a for i, a in enumerate(class_acc)}

    return {
        "SROCC": srocc,
        "Kendall": kendall,
        "QWK": qwk,
        "PLCC": plcc,
        "ACC": acc,
        "ACC_Tol1": acc_tol1,
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "Class_Acc": class_acc_dict,
        "Confusion_Matrix": cm
    }


def calculate_metrics_total(y_pred, y_true):
    y_pred = np.array(y_pred, dtype=float).reshape(-1)
    y_true = np.array(y_true, dtype=float).reshape(-1)

    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))

    if len(y_pred) < 2 or np.std(y_pred) < 1e-6:
        srocc, plcc = 0.0, 0.0
    else:
        srocc, _ = stats.spearmanr(y_true, y_pred)
        plcc, _ = stats.pearsonr(y_true, y_pred)
        if np.isnan(srocc):
            srocc = 0.0
        if np.isnan(plcc):
            plcc = 0.0

    return {
        "SROCC": srocc,
        "PLCC": plcc,
        "RMSE": rmse,
        "MAE": mae,
        "MSE": mse
    }


def _to_numpy_1d(values, name, expected_length=None, dtype=None):
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    array = np.asarray(values, dtype=dtype).reshape(-1)
    if expected_length is not None and array.size != expected_length:
        raise ValueError(
            f"{name} 长度应为 {expected_length}，实际为 {array.size}"
        )
    return array


def _validate_group_names(values, name, expected_length):
    names = _to_numpy_1d(values, name, expected_length=expected_length, dtype=object)
    normalized = []
    for value in names:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            raise ValueError(f"{name} 包含空值")
        text = str(value).strip()
        if not text:
            raise ValueError(f"{name} 包含空字符串")
        normalized.append(text)
    return np.asarray(normalized, dtype=object)


def _scalar_metric_items(metric_dict):
    for key, value in metric_dict.items():
        if isinstance(value, dict) or key == "Confusion_Matrix":
            continue
        yield key, float(value)


def calculate_image_level_total_metrics(pred_scores, target_scores, image_names):
    """
    将同一图片在多个 tag prompt 下的 total 预测聚合为每图一个预测。

    每张图的 target total 必须一致；若数据源中同图 total 标签冲突，直接报错，
    避免静默地用错误标签计算论文对比指标。
    """
    pred_scores = np.asarray(pred_scores, dtype=float)
    target_scores = np.asarray(target_scores, dtype=float)
    if pred_scores.ndim != 2 or pred_scores.shape[1] < 1:
        raise ValueError(f"pred_scores 应为 [N, >=1]，实际为 {pred_scores.shape}")
    if target_scores.ndim != 2 or target_scores.shape[1] < 1:
        raise ValueError(f"target_scores 应为 [N, >=1]，实际为 {target_scores.shape}")
    if pred_scores.shape[0] != target_scores.shape[0]:
        raise ValueError(
            f"pred_scores 行数 {pred_scores.shape[0]} 与 target_scores 行数 "
            f"{target_scores.shape[0]} 不一致"
        )

    image_names = _validate_group_names(
        image_names, "image_names", expected_length=pred_scores.shape[0]
    )
    if image_names.size == 0:
        raise ValueError("无法对空预测集合计算图片级总分指标")
    grouped = {}
    for image_name, pred_total, target_total in zip(
        image_names, pred_scores[:, 0], target_scores[:, 0]
    ):
        if image_name not in grouped:
            grouped[image_name] = {
                "predictions": [float(pred_total)],
                "target_total": float(target_total),
            }
            continue
        group = grouped[image_name]
        if not np.isclose(group["target_total"], target_total, rtol=0.0, atol=1e-6):
            raise ValueError(
                f"图片 {image_name!r} 的 total_score 标签不一致: "
                f"{group['target_total']} vs {float(target_total)}"
            )
        group["predictions"].append(float(pred_total))

    image_targets = np.asarray(
        [group["target_total"] for group in grouped.values()], dtype=float
    )
    image_means = np.asarray(
        [np.mean(group["predictions"]) for group in grouped.values()], dtype=float
    )
    image_medians = np.asarray(
        [np.median(group["predictions"]) for group in grouped.values()], dtype=float
    )
    rows_per_image = np.asarray(
        [len(group["predictions"]) for group in grouped.values()], dtype=float
    )

    results = {
        "Image_Total_NumImages": float(len(grouped)),
        "Image_Total_RowsPerImage_Mean": float(rows_per_image.mean()),
        "Image_Total_RowsPerImage_Min": float(rows_per_image.min()),
        "Image_Total_RowsPerImage_Max": float(rows_per_image.max()),
    }
    for aggregation_name, image_predictions in (
        ("ImageMean", image_means),
        ("ImageMedian", image_medians),
    ):
        for metric_name, metric_value in calculate_metrics_total(
            image_predictions, image_targets
        ).items():
            results[f"{aggregation_name}_Total_{metric_name}"] = float(metric_value)
    return results


def calculate_dimension_attribute_metrics(pred_scores, target_scores, dimension_names):
    """Report the existing ordinal attribute metrics separately for each dimension."""
    pred_scores = np.asarray(pred_scores, dtype=float)
    target_scores = np.asarray(target_scores, dtype=float)
    if pred_scores.ndim != 2 or pred_scores.shape[1] < 2:
        raise ValueError(f"pred_scores 应为 [N, >=2]，实际为 {pred_scores.shape}")
    if target_scores.ndim != 2 or target_scores.shape[1] < 2:
        raise ValueError(f"target_scores 应为 [N, >=2]，实际为 {target_scores.shape}")
    if pred_scores.shape[0] != target_scores.shape[0]:
        raise ValueError(
            f"pred_scores 行数 {pred_scores.shape[0]} 与 target_scores 行数 "
            f"{target_scores.shape[0]} 不一致"
        )

    dimension_names = _validate_group_names(
        dimension_names, "dimension_names", expected_length=pred_scores.shape[0]
    )
    results = {}
    for dimension in sorted(set(dimension_names.tolist())):
        mask = dimension_names == dimension
        dimension_metrics = calculate_metrics_attribute(
            pred_scores[mask, 1], target_scores[mask, 1]
        )
        metric_prefix = f"Attr_{dimension}"
        results[f"{metric_prefix}_NumRows"] = float(mask.sum())
        for metric_name, metric_value in _scalar_metric_items(dimension_metrics):
            results[f"{metric_prefix}_{metric_name}"] = metric_value
    return results


def calculate_tag_mil_metrics(mil_logits, has_defect, tag_names):
    """Calculate unweighted evaluation metrics for each atomic-defect tag."""
    logits = _to_numpy_1d(mil_logits, "mil_logits", dtype=np.float64)
    if logits.size == 0:
        raise ValueError("无法对空预测集合计算 tag MIL 指标")
    if has_defect is None:
        raise ValueError("计算 tag MIL 指标时必须提供 has_defect")
    targets = _to_numpy_1d(
        has_defect, "has_defect", expected_length=logits.size, dtype=np.float64
    )
    tags = _validate_group_names(tag_names, "tag_names", expected_length=logits.size)

    if not np.isin(targets, (0.0, 1.0)).all():
        invalid = sorted(set(targets[~np.isin(targets, (0.0, 1.0))].tolist()))
        raise ValueError(f"has_defect 必须只包含 0/1，发现 {invalid[:5]}")

    probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -80.0, 80.0)))
    results = {}
    macro_f1, macro_auc, macro_ap = [], [], []
    for tag in sorted(set(tags.tolist())):
        mask = tags == tag
        tag_targets = targets[mask]
        tag_logits = logits[mask]
        tag_probabilities = probabilities[mask]
        positives = int((tag_targets == 1.0).sum())
        negatives = int((tag_targets == 0.0).sum())
        predicted_labels = (tag_probabilities >= 0.5).astype(np.int64)
        metric_prefix = f"mil/tag/{tag}"

        results[f"{metric_prefix}/support"] = float(tag_targets.size)
        results[f"{metric_prefix}/positive_count"] = float(positives)
        results[f"{metric_prefix}/negative_count"] = float(negatives)
        results[f"{metric_prefix}/positive_rate"] = float(positives / tag_targets.size)
        results[f"{metric_prefix}/bce"] = float(
            F.binary_cross_entropy_with_logits(
                torch.from_numpy(tag_logits.astype(np.float32)),
                torch.from_numpy(tag_targets.astype(np.float32)),
            ).item()
        )

        tag_f1 = float(
            f1_score(
                tag_targets.astype(np.int64),
                predicted_labels,
                zero_division=0,
            )
        )
        results[f"{metric_prefix}/f1"] = tag_f1
        macro_f1.append(tag_f1)

        if positives > 0:
            tag_ap = float(average_precision_score(tag_targets, tag_probabilities))
            results[f"{metric_prefix}/ap"] = tag_ap
            macro_ap.append(tag_ap)
        if positives > 0 and negatives > 0:
            tag_auc = float(roc_auc_score(tag_targets, tag_probabilities))
            results[f"{metric_prefix}/auroc"] = tag_auc
            macro_auc.append(tag_auc)

    results["mil/tag_macro_f1"] = float(np.mean(macro_f1)) if macro_f1 else 0.0
    results["mil/tag_macro_ap"] = float(np.mean(macro_ap)) if macro_ap else 0.0
    results["mil/tag_macro_auroc"] = float(np.mean(macro_auc)) if macro_auc else 0.0
    results["mil/tag_valid_ap_count"] = float(len(macro_ap))
    results["mil/tag_valid_auroc_count"] = float(len(macro_auc))
    return results


def calculate_mil_diagnostics(mil_heatmaps, has_defect=None, score_attr=None):
    """
    MIL 热力图诊断。

    注意: 旧的 `mil/mean_pos` / `mil/mean_neg` (正样本应接近 1、负样本应接近 0) 已经
    不再适用 —— 那是因为当时热力图的目标就是"正样本全 1 / 负样本全 0", 数值分离是
    训练目标的产物, 不是路由真的生效。现在热力图由 has_defect 的 BCE 监督, 所以改为
    衡量"热力图是否有空间选择性" 与 "是否与属性评分相关"。

    mil_heatmaps: [B, C, H, W]；tag 条件化路径中 C=1
    has_defect:   [B] 该原子标签是否存在缺陷 (0/1)
    score_attr:   [B, 1] 该行所属维度的属性分 (用于算热力图均值与分数的相关性)
    """
    mil_heatmaps = mil_heatmaps.detach().cpu().numpy().astype(np.float64)
    B, C, H, W = mil_heatmaps.shape

    results = {
        'mil/channel_count': float(C),
        'mil/entropy': 0.0,
        'mil/spatial_std': 0.0,
        'mil/attr_corr': 0.0,
    }

    per_channel_mean = mil_heatmaps.mean(axis=(0, 2, 3))
    if C > 1:
        results['mil/channel_std'] = float(per_channel_mean.std())
    results['mil/spatial_std'] = float(mil_heatmaps.std(axis=(2, 3)).mean())

    flat = mil_heatmaps.reshape(B, -1)
    flat_norm = (flat / (flat.sum(axis=1, keepdims=True) + 1e-10)).clip(1e-10, 1.0)
    results['mil/entropy'] = float(-(flat_norm * np.log(flat_norm)).sum(axis=1).mean())

    if score_attr is not None and B >= 4:
        score_attr = np.asarray(score_attr, dtype=np.float64).reshape(B, -1)
        per_sample_mean = mil_heatmaps.mean(axis=(1, 2, 3))
        corrs = []
        for a in range(score_attr.shape[1]):
            if np.std(score_attr[:, a]) < 1e-6 or np.std(per_sample_mean) < 1e-6:
                continue
            c, _ = stats.pearsonr(score_attr[:, a], per_sample_mean)
            if not np.isnan(c):
                corrs.append(c)
        if corrs:
            results['mil/attr_corr'] = float(np.mean(corrs))

    if has_defect is not None:
        has_defect = np.asarray(has_defect).reshape(-1)
        if (has_defect == 1).sum() > 0:
            results['mil/mean_pos'] = float(flat[has_defect == 1].mean())
        if (has_defect == 0).sum() > 0:
            results['mil/mean_neg'] = float(flat[has_defect == 0].mean())

    return results


def calculate_full_stage1_metrics(
    pred_scores,
    target_scores,
    mil_heatmaps=None,
    has_defect=None,
    prefix="Val",
    image_names=None,
    dimension_names=None,
    mil_logits=None,
    tag_names=None,
):
    """
    pred_scores:   [N, 2] = [total_score, attr_score]
    target_scores: [N, 3] = [total_score, attr_score, has_defect]
    """
    pred_scores = np.array(pred_scores, dtype=float)
    target_scores = np.array(target_scores, dtype=float)

    metrics = {}

    pred_total = pred_scores[:, 0]
    true_total = target_scores[:, 0]
    m_total = calculate_metrics_total(pred_total, true_total)
    for k, v in m_total.items():
        metrics[f"{prefix}_Total_{k}"] = v

    # 属性分: 每行只预测一个 (该行所属维度), 所以只有一组指标, 没有 Avg_Attr 聚合
    m_attr = calculate_metrics_attribute(pred_scores[:, 1], target_scores[:, 1])

    for sub_key, val in m_attr.items():
        if isinstance(val, dict) or sub_key == 'Confusion_Matrix':
            continue
        metrics[f"{prefix}_{ATTR_NAME_CN}_{sub_key}"] = val
        # 历史别名: 旧日志/CSV 读的是 Avg_Attr_*, 单属性下它就是这一组指标本身
        metrics[f"{prefix}_Avg_Attr_{sub_key}"] = val

    if image_names is not None:
        for metric_name, metric_value in calculate_image_level_total_metrics(
            pred_scores, target_scores, image_names
        ).items():
            metrics[f"{prefix}_{metric_name}"] = metric_value

    if dimension_names is not None:
        for metric_name, metric_value in calculate_dimension_attribute_metrics(
            pred_scores, target_scores, dimension_names
        ).items():
            metrics[f"{prefix}_{metric_name}"] = metric_value

    if mil_heatmaps is not None:
        mil_diag = calculate_mil_diagnostics(
            mil_heatmaps,
            has_defect=has_defect,
            score_attr=target_scores[:, 1:2] if target_scores.shape[1] > 1 else None
        )
        for k, v in mil_diag.items():
            metrics[f"{prefix}_{k}"] = v

    if (mil_logits is None) != (tag_names is None):
        raise ValueError("mil_logits 与 tag_names 必须同时提供或同时省略")
    if mil_logits is not None:
        for metric_name, metric_value in calculate_tag_mil_metrics(
            mil_logits, has_defect, tag_names
        ).items():
            metrics[f"{prefix}_{metric_name}"] = metric_value

    return metrics


class OrdinalScoreHead(nn.Module):
    """
    有序回归评分头
    属性分 (1-5 有序分类) 用累积阈值输出, 总分 (60-100) 用连续回归头

    单缺陷格式下一行只有一个属性分, 所以默认 num_attrs=1。
    decode_scores_from_outputs 相应返回 [B, 2] = [total, attr]。
    """

    def __init__(self, hidden_size=3584, num_attrs=1, num_classes_per_attr=5, total_range=(60, 100),
                 expert_dim=None, gate_hidden=64, gate_bias_init=-6.0):
        super().__init__()
        self.num_attrs = num_attrs
        self.num_thresholds = num_classes_per_attr - 1
        self.num_classes_per_attr = num_classes_per_attr
        self.total_min, self.total_max = total_range

        self.attr_shared = nn.Sequential(
            nn.Linear(hidden_size, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(0.1)
        )

        self.attr_threshold_heads = nn.ModuleList([
            nn.Linear(1024, self.num_thresholds) for _ in range(num_attrs)
        ])

        self.total_head = nn.Sequential(
            nn.Linear(hidden_size, 512),
            nn.GELU(),
            nn.Linear(512, 1)
        )

        # ---- 专家证据注入 (expert_dim=None 时完全禁用, 状态字典与旧 checkpoint 兼容) ----
        self.expert_dim = expert_dim
        if expert_dim is not None:
            # 门控只看学生自己的判断, 不看教师证据的内容: 它回答"我该信专家多少",
            # 而不是"专家说了什么"。输入里带教师总分是为了让门控能感知样本难度,
            # 但那个量是标量, 且只有 100 分制下的十几位有效差异。
            self.expert_gate = nn.Sequential(
                nn.Linear(hidden_size + 1, gate_hidden),
                nn.GELU(),
                nn.Linear(gate_hidden, 1),
            )
            # bias 初始化到 -6 → sigmoid(-6)≈0.0025, 第一步注入量约等于零。
            # 这不是调参技巧, 是让"加了融合模块"与"没加"在 step 0 数值等价,
            # 否则 1 epoch 的实验里无法区分涨点来自融合还是来自随机初始化的扰动。
            nn.init.zeros_(self.expert_gate[-1].weight)
            nn.init.constant_(self.expert_gate[-1].bias, gate_bias_init)

            self.expert_to_shared = nn.Linear(expert_dim, 1024)
            # 总分修正用残差形式: 只学"专家相对学生差多少", 不重学绝对刻度。
            self.expert_total_residual = nn.Linear(expert_dim, 1)
            nn.init.zeros_(self.expert_total_residual.weight)
            nn.init.zeros_(self.expert_total_residual.bias)

        self._last_gate = None

    def get_last_gate(self):
        return self._last_gate

    def forward(self, hidden_state, expert_evidence=None, expert_total=None):
        """
        expert_evidence:   [B, expert_dim] ExpertEvidenceRouter 的输出
        expert_total:      [B] 教师总分 (60-100)
        """
        _d = self.attr_shared[0].weight.dtype
        if hidden_state.dtype != _d:
            hidden_state = hidden_state.to(_d)
        shared = self.attr_shared(hidden_state)

        attr_logits_list = [head(shared) for head in self.attr_threshold_heads]
        attr_logits = torch.stack(attr_logits_list, dim=1)

        total_raw = self.total_head(hidden_state).squeeze(-1)
        total_pred = torch.sigmoid(total_raw) * (self.total_max - self.total_min) + self.total_min

        gate = None
        if self.expert_dim is not None and expert_evidence is not None:
            evidence = expert_evidence.to(shared.dtype)
            if expert_total is None:
                teacher_total_norm = torch.zeros(
                    evidence.size(0), device=evidence.device, dtype=evidence.dtype
                )
            else:
                teacher_total_norm = (
                    (expert_total.to(evidence.dtype) - 80.0) / 20.0
                ).unsqueeze(-1)

            gate_input = torch.cat([hidden_state.to(evidence.dtype), teacher_total_norm], dim=-1)
            gate = torch.sigmoid(self.expert_gate(gate_input))   # [B, 1]

            shared = shared + gate * self.expert_to_shared(evidence)
            attr_logits = torch.stack(
                [head(shared) for head in self.attr_threshold_heads], dim=1
            )

            total_delta = self.expert_total_residual(evidence).squeeze(-1)
            total_pred = total_pred + gate.squeeze(-1) * total_delta

        self._last_gate = gate
        return attr_logits, total_pred, gate

    def decode_scores_from_outputs(self, attr_logits, total_pred):
        """返回 [B, 2] = [total_pred, attr_score], 与 target_scores[:, :2] 对齐"""
        B = attr_logits.size(0)

        attr_scores = torch.zeros(B, self.num_attrs, dtype=torch.float32, device=attr_logits.device)
        for i in range(self.num_attrs):
            attr_scores[:, i] = ordinal_predict(attr_logits[:, i, :], self.num_classes_per_attr).float()

        return torch.cat([total_pred.unsqueeze(-1), attr_scores], dim=1)


class Stage1FullLoss(nn.Module):
    """
    Stage1 完整损失: 生成 + 有序属性分 + 总分回归 + MIL 证据选择

    权重已从 lambda_score 解耦为三个独立系数。解耦理由:
    旧实现把 attr 与 total 捆在同一个 lambda_score=0.02 下, 但两者数值与梯度性质
    完全不同 —— loss_total 是 smooth_l1 (beta=1, 误差>1 后梯度被夹死在 ±1),
    loss_attr 是 4 个阈值 BCE 求和 (梯度是 sigmoid 差)。捆在一起就只能按其中
    一个的尺度调, 另一个必然被带偏。

    关于"数值大就要压权重"的常见误判: 0.02 是乘在 loss 值上的, 不是乘在梯度上。
    两个分支对 score_head 的单参数梯度幅度都是 O(1/B), 本来就在同一量级,
    loss_total 显示成 10 而 loss_attr 显示成 3.6 只是 smooth_l1 在大误差区"长得慢"
    造成的显示差。所以 lambda_total 不该因此被额外砍小。
    """

    def __init__(self, lambda_attr=0.3, lambda_total=0.05, lambda_mil=1.0,
                 num_classes_per_attr=5):
        super().__init__()
        self.lambda_attr = lambda_attr
        self.lambda_total = lambda_total
        self.lambda_mil = lambda_mil
        self.num_classes_per_attr = num_classes_per_attr

    def forward(self,
                pred_logits, target_ids,
                attr_logits, target_attr_scores,
                pred_total, target_total,
                precalculated_mil_loss,
                precalculated_kd_loss=None,
                kd_weight=0.0,
                gate=None):
        _d = pred_logits.dtype
        target_attr_scores = target_attr_scores.to(attr_logits.dtype)
        target_total = target_total.to(pred_total.dtype)
        if isinstance(precalculated_mil_loss, torch.Tensor):
            precalculated_mil_loss = precalculated_mil_loss.to(_d)
        else:
            precalculated_mil_loss = torch.tensor(precalculated_mil_loss, device=pred_logits.device, dtype=_d)

        loss_gen = F.cross_entropy(
            pred_logits.transpose(1, 2), target_ids, ignore_index=-100
        )

        loss_attr = ordinal_attr_loss(attr_logits, target_attr_scores,
                                      num_classes=self.num_classes_per_attr)

        loss_total = F.smooth_l1_loss(pred_total, target_total, reduction='mean')

        loss_mil = precalculated_mil_loss

        total_loss = (
            loss_gen
            + self.lambda_attr * loss_attr
            + self.lambda_total * loss_total
            + self.lambda_mil * loss_mil
        )

        loss_dict = {
            "loss_total":  total_loss.item(),
            "loss_gen":    loss_gen.item(),
            "loss_attr":   loss_attr.item(),
            "loss_total_score": loss_total.item(),
            "loss_mil":    loss_mil.item(),
            # 加权后的实际贡献, 用来判断某一项是否已经主导整个 loss。
            # 注意四项 reduction 口径不同: loss_gen 是 per-token, 其余是 per-sample,
            # 数值不能直接横向比大小, 只有在同一 B 下比较"趋势"才有意义。
            "w_attr":  (self.lambda_attr * loss_attr.item()),
            "w_total": (self.lambda_total * loss_total.item()),
            "w_mil":   (self.lambda_mil * loss_mil.item()),
        }

        # 蒸馏项在 backward 之后才进 total_loss, 但 loss_dict 里要能直接看到它的
        # 原始值与加权值 —— 否则无法判断是"蒸馏没生效"还是"蒸馏把生成带崩了"。
        if precalculated_kd_loss is not None:
            kd = precalculated_kd_loss if isinstance(precalculated_kd_loss, torch.Tensor) \
                else torch.tensor(precalculated_kd_loss, device=pred_logits.device, dtype=_d)
            kd = kd.to(_d)
            total_loss = total_loss + kd_weight * kd
            loss_dict["loss_kd"] = kd.item()
            loss_dict["w_kd"] = (kd_weight * kd.item())
            loss_dict["kd_weight"] = float(kd_weight)
            loss_dict["loss_total"] = total_loss.item()

        if gate is not None:
            with torch.no_grad():
                g = gate.detach().float().reshape(-1)
                loss_dict["gate_mean"] = g.mean().item()
                loss_dict["gate_max"] = g.max().item()
                p = g.clamp(1e-6, 1 - 1e-6)
                loss_dict["gate_entropy"] = float(
                    (-(p * p.log() + (1 - p) * (1 - p).log())).mean().item()
                )

        return total_loss, loss_dict


def _lazy_import_bert_score():
    try:
        from bert_score import score as _bs_score
        return _bs_score, None
    except ImportError as e:
        return None, str(e)


def _lazy_import_jieba():
    try:
        import jieba
        return jieba, None
    except ImportError as e:
        return None, str(e)


def _chinese_rouge_l(pred_texts, ref_texts):
    jieba_mod, err = _lazy_import_jieba()
    if jieba_mod is None:
        return {"ROUGE_L_F1": 0.0, "ROUGE_L_Precision": 0.0, "ROUGE_L_Recall": 0.0}

    def lcs_len(a, b):
        m, n = len(a), len(b)
        prev = [0] * (n + 1)
        for i in range(1, m + 1):
            curr = [0] * (n + 1)
            for j in range(1, n + 1):
                if a[i - 1] == b[j - 1]:
                    curr[j] = prev[j - 1] + 1
                else:
                    curr[j] = max(prev[j], curr[j - 1])
            prev = curr
        return prev[n]

    f1s, precs, recs = [], [], []
    for pred, ref in zip(pred_texts, ref_texts):
        pred_tokens = list(jieba_mod.cut(pred))
        ref_tokens = list(jieba_mod.cut(ref))
        l = lcs_len(pred_tokens, ref_tokens)
        p = l / max(len(pred_tokens), 1)
        r = l / max(len(ref_tokens), 1)
        f = 2 * p * r / (p + r + 1e-10)
        precs.append(p)
        recs.append(r)
        f1s.append(f)

    return {
        "ROUGE_L_Precision": float(np.mean(precs)),
        "ROUGE_L_Recall":    float(np.mean(recs)),
        "ROUGE_L_F1":        float(np.mean(f1s))
    }


def calculate_text_metrics(pred_texts, ref_texts):
    pred_texts = [str(t).strip() for t in pred_texts]
    ref_texts  = [str(t).strip() for t in ref_texts]

    results = {}
    results.update(_chinese_rouge_l(pred_texts, ref_texts))

    bs_score, err = _lazy_import_bert_score()
    if bs_score is not None:
        try:
            P, R, F1 = bs_score(
                pred_texts, ref_texts,
                lang='zh',
                model_type='bert-base-chinese',
                verbose=False,
                device='cuda' if torch.cuda.is_available() else 'cpu'
            )
            results["BERTScore_P"] = float(P.mean())
            results["BERTScore_R"] = float(R.mean())
            results["BERTScore_F1"] = float(F1.mean())
        except Exception as e:
            results["BERTScore_error"] = str(e)
    else:
        results["BERTScore_skipped"] = f"bert-score not installed: {err}"

    return results


def calculate_adversarial_text_diagnostics(pred_texts, ref_texts, has_defect):
    """
    按 has_defect 分组的文本诊断。
    指标前缀沿用 `adv/`（历史命名），但分组语义已是:
        _pos = has_defect == 1 (该标签确有缺陷)
        _neg = has_defect == 0 (该标签无缺陷)
    """
    has_defect = np.array(has_defect).reshape(-1)
    pred_texts = [str(t).strip() for t in pred_texts]
    ref_texts  = [str(t).strip() for t in ref_texts]

    pos_mask = has_defect == 1
    neg_mask = has_defect == 0
    n_pos = pos_mask.sum()
    n_neg = neg_mask.sum()

    results = {
        'adv/len_pos':  0.0,
        'adv/len_neg':  0.0,
        'adv/len_gap':  0.0,
        'adv/unique_ratio_all': 0.0,
        'adv/unique_ratio_pos': 0.0,
        'adv/unique_ratio_neg': 0.0,
    }

    if n_pos > 0:
        pos_preds = [pred_texts[i] for i in range(len(pred_texts)) if pos_mask[i]]
        results['adv/len_pos'] = float(np.mean([len(t) for t in pos_preds]))
        results['adv/unique_ratio_pos'] = _unique_token_ratio(pos_preds)
    if n_neg > 0:
        neg_preds = [pred_texts[i] for i in range(len(pred_texts)) if neg_mask[i]]
        results['adv/len_neg'] = float(np.mean([len(t) for t in neg_preds]))
        results['adv/unique_ratio_neg'] = _unique_token_ratio(neg_preds)

    results['adv/len_gap'] = abs(results['adv/len_pos'] - results['adv/len_neg'])
    results['adv/unique_ratio_all'] = _unique_token_ratio(pred_texts)

    bs_score, _ = _lazy_import_bert_score()
    if bs_score is not None:
        try:
            if n_pos > 0:
                pos_preds = [pred_texts[i] for i in range(len(pred_texts)) if pos_mask[i]]
                pos_refs  = [ref_texts[i]  for i in range(len(ref_texts))  if pos_mask[i]]
                _, _, F1_pos = bs_score(pos_preds, pos_refs, lang='zh', model_type='bert-base-chinese', verbose=False)
                results['adv/BERTScore_pos'] = float(F1_pos.mean())
            if n_neg > 0:
                neg_preds = [pred_texts[i] for i in range(len(pred_texts)) if neg_mask[i]]
                neg_refs  = [ref_texts[i]  for i in range(len(ref_texts))  if neg_mask[i]]
                _, _, F1_neg = bs_score(neg_preds, neg_refs, lang='zh', model_type='bert-base-chinese', verbose=False)
                results['adv/BERTScore_neg'] = float(F1_neg.mean())
        except Exception:
            pass

    return results


def _unique_token_ratio(texts):
    jieba_mod, _ = _lazy_import_jieba()
    all_tokens = []
    for t in texts:
        if jieba_mod is not None:
            all_tokens.extend(list(jieba_mod.cut(t)))
        else:
            all_tokens.extend(list(t))
    if len(all_tokens) == 0:
        return 0.0
    return len(set(all_tokens)) / len(all_tokens)


def calculate_perplexity(loss_gen):
    if isinstance(loss_gen, torch.Tensor):
        loss_gen = loss_gen.item()
    return float(np.exp(loss_gen))


def calculate_full_stage1_metrics_v2(
    pred_scores, target_scores,
    mil_heatmaps=None, has_defect=None,
    pred_texts=None, ref_texts=None,
    loss_gen=None,
    prefix="Val",
    image_names=None,
    dimension_names=None,
    mil_logits=None,
    tag_names=None,
):
    metrics = calculate_full_stage1_metrics(
        pred_scores=pred_scores,
        target_scores=target_scores,
        mil_heatmaps=mil_heatmaps,
        has_defect=has_defect,
        prefix=prefix,
        image_names=image_names,
        dimension_names=dimension_names,
        mil_logits=mil_logits,
        tag_names=tag_names,
    )

    if loss_gen is not None:
        metrics[f"{prefix}_Perplexity"] = calculate_perplexity(loss_gen)

    if pred_texts is not None and ref_texts is not None:
        m_text = calculate_text_metrics(pred_texts, ref_texts)
        for k, v in m_text.items():
            if isinstance(v, (int, float, np.floating)):
                metrics[f"{prefix}_Text_{k}"] = float(v)

        if has_defect is not None:
            m_adv = calculate_adversarial_text_diagnostics(pred_texts, ref_texts, has_defect)
            for k, v in m_adv.items():
                metrics[f"{prefix}_{k}"] = float(v)

    return metrics