"""
fusion_framework.py — SGIN(评分) ↔ Qwen2.5-VL(描述) 双模型融合框架

架构（对应 skills/train-helper/SKILL.md §1.1 的双模型分工）:

    ┌───────────────┐   图像    ┌────────────────────┐
    │  SGIN (~25M)  │ ────────▶ │ 属性分/总分 + 图节点 │
    └───────────────┘           └─────────┬──────────┘
                                          │ ① 软提示注入
                                          ▼
                              ┌──────────────────────┐
                              │ Qwen2.5-VL-7B (LoRA) │ ──▶ 缺陷描述文本
                              └──────────┬───────────┘
                                         │ ② Router 校准 / ③ 对比对齐
                                         │ ④ 可靠性门控蒸馏 / ⑤ 语言条件 MIL
                                         ▼
                              融合后的属性分 / 总分 / 缺陷判别

五条交互通道:
  1. SGIN → Qwen : 图节点 [B,6,512] + 软属性分/总分 → 软提示 token 拼在文本前。
  2. Qwen → SGIN : 无答案的上下文表征 → Router 权重 + 有界残差校准。
  3. 对比对齐    : SGIN 全局节点 ↔ Qwen 上下文表征，同图多 Tag 为多正例。
  4. 在线蒸馏    : Qwen 侧评分头仅在误差小于 SGIN 时提供软目标。
  5. MIL         : 以 tag 文本为 query，在 Qwen vision patch 网格上监督缺陷存在性。

维度约定 (SKILL.md §1.2):
  - 评分 5 属性: composition, light, texture, structure, appeal
  - 描述 4 维度: 构图/明暗/质感/结构；appeal 只参与评分，不参与 MIL / 生成 loss
  - SGIN 内部属性顺序: artistic_infectivity, composition, details_and_texture,
    light, structure → 数据集顺序的索引映射 DATASET_TO_SGIN_INDEX = [1, 3, 2, 4, 0]

有序回归约定与 sketch_metrics.py 保持一致 (SKILL.md 指定的权威实现):
  cum_targets = (arange(4) < targets - 1), smoothing=0.05,
  predict = 1 + sum(sigmoid(clamp(logits, -12, 12)) > 0.5)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # sketch_modules 只依赖 torch，正常路径直接复用
    from .sketch_modules import LanguageQueryEncoder, MILModule, MILPoolingHead
except ImportError:  # 远程脚本以 description21/ 为工作目录直接 import
    from sketch_modules import LanguageQueryEncoder, MILModule, MILPoolingHead


# ---------------------------------------------------------------------------
# 常量与维度映射
# ---------------------------------------------------------------------------

# SGIN 内部属性顺序（sgin_network.py: attr_names）
SGIN_ATTR_ORDER: Tuple[str, ...] = (
    "artistic_infectivity",
    "composition",
    "details_and_texture",
    "light",
    "structure",
)

# 数据集/评分端属性顺序（sketch_fusion_dataset.py 的 scores[1:6]）
DATASET_ATTR_ORDER: Tuple[str, ...] = (
    "composition",
    "light",
    "texture",
    "structure",
    "appeal",
)

# dataset index -> SGIN index
DATASET_TO_SGIN_INDEX: Tuple[int, ...] = (1, 3, 2, 4, 0)

# 描述端只有 4 个维度（不含 appeal），用于 MIL 的维度先验
DESCRIPTION_DIMENSIONS: Tuple[str, ...] = ("构图", "明暗", "质感", "结构")

DEFAULT_IMAGE_PAD_TOKEN_ID = 151655
DEFAULT_PREFIX_TOKEN_ID = 151643  # Qwen2.5 <|endoftext|>，仅作软提示的占位 RoPE id
DEFAULT_IM_START_TOKEN_ID = 151644


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------

def _validate_rank(tensor: torch.Tensor, name: str, rank: int,
                   batch: Optional[int] = None) -> torch.Tensor:
    if tensor.dim() != rank:
        raise ValueError(f"{name} 期望 {rank} 维, 实际 {tuple(tensor.shape)}")
    if batch is not None and tensor.size(0) != batch:
        raise ValueError(
            f"{name} batch={tensor.size(0)} 与期望 batch={batch} 不一致"
        )
    return tensor


def _masked_mean(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """hidden [B,L,D], mask [B,L] → [B,D]，空 mask 时回退为全序列均值。"""
    if mask is None:
        return hidden.mean(dim=1)
    mask_f = mask.to(hidden.dtype)
    denom = mask_f.sum(dim=1, keepdim=True)
    pooled = (hidden * mask_f.unsqueeze(-1)).sum(dim=1) / denom.clamp_min(1.0)
    # 空 mask 的样本用全序列均值兜底，避免 0 向量进入对比学习
    empty = (denom.squeeze(1) == 0)
    if bool(empty.any()):
        full_mean = hidden.mean(dim=1)
        pooled = torch.where(empty.unsqueeze(-1), full_mean, pooled)
    return pooled


def _last_hidden_state(outputs) -> torch.Tensor:
    """兼容 transformers 的 ModelOutput / 元组 / Dummy 输出。"""
    hidden = getattr(outputs, "hidden_states", None)
    if hidden is not None:
        return hidden[-1]
    last = getattr(outputs, "last_hidden_state", None)
    if last is not None:
        return last
    if isinstance(outputs, (tuple, list)) and len(outputs) >= 2:
        candidate = outputs[-1]
        if isinstance(candidate, (tuple, list)):
            return candidate[-1]
        if torch.is_tensor(candidate):
            return candidate
    raise RuntimeError(
        "无法从模型输出中取 last hidden state，请确认 output_hidden_states=True"
    )


def _model_logits(outputs) -> torch.Tensor:
    logits = getattr(outputs, "logits", None)
    if logits is not None:
        return logits
    if isinstance(outputs, (tuple, list)) and len(outputs) >= 1:
        if torch.is_tensor(outputs[0]):
            return outputs[0]
    raise RuntimeError("无法从模型输出中取 logits")


def _module_dtype(module: nn.Module) -> torch.dtype:
    for p in module.parameters():
        return p.dtype
    return torch.float32


# ---------------------------------------------------------------------------
# 有序回归（与 sketch_metrics.py 完全一致的约定）
# ---------------------------------------------------------------------------

def ordinal_cum_targets(targets: torch.Tensor,
                        num_thresholds: int = 4) -> torch.Tensor:
    """targets [B,K]∈{1..5} → 累计阈值目标 [B,K,T]（target=t 时前 t-1 个为 True）。"""
    targets = targets.to(dtype=torch.float32)
    thresholds = torch.arange(
        num_thresholds, device=targets.device, dtype=torch.float32
    ).view(1, 1, -1)
    return (thresholds < (targets.unsqueeze(-1) - 1.0)).to(targets.dtype)


def ordinal_attr_loss(logits: torch.Tensor, targets: torch.Tensor,
                      smoothing: float = 0.05) -> torch.Tensor:
    """logits [B,K,4], targets [B,K] → 标量 BCE（累计阈值 + 标签平滑）。"""
    # AMP autocast 下 Qwen 侧 logits 可能是 bf16，BCE 统一用 fp32 保证数值稳定
    logits = logits.float()
    cum = ordinal_cum_targets(targets, logits.size(-1))
    if smoothing > 0:
        cum = cum * (1.0 - smoothing) + 0.5 * smoothing
    loss = F.binary_cross_entropy_with_logits(logits, cum, reduction="none")
    return loss.mean(dim=-1).mean()


def ordinal_attr_bce_soft(logits: torch.Tensor,
                          soft_targets: torch.Tensor) -> torch.Tensor:
    """KD 用：logits [B,K,4] 对齐软累计目标 [B,K,4]（软目标∈[0,1]）。"""
    logits = logits.float()
    soft_targets = soft_targets.to(device=logits.device, dtype=logits.dtype)
    loss = F.binary_cross_entropy_with_logits(logits, soft_targets, reduction="none")
    return loss.mean(dim=-1).mean()


def ordinal_predict(logits: torch.Tensor) -> torch.Tensor:
    """[B,K,4] → [B,K] 的 1..5 硬预测。"""
    probs = torch.sigmoid(logits.clamp(-12.0, 12.0))
    return (probs > 0.5).to(logits.dtype).sum(dim=-1) + 1.0


def ordinal_soft_probs(logits: torch.Tensor) -> torch.Tensor:
    """[B,K,4] → 平滑后的累计概率（教师蒸馏源，保留梯度）。"""
    return torch.sigmoid(logits.clamp(-12.0, 12.0))


# ---------------------------------------------------------------------------
# SGIN 分支：hook 抓取 layer4 / aag 节点，统一输出契约
# ---------------------------------------------------------------------------

class SGINBranch(nn.Module):
    """
    包装原始 SGINet，暴露融合所需的中间特征:

        graph_nodes  [B,6,d_sgin]  aag 输出（node0=global, node1..5=SGIN 属性序）
        f4           [B,2048,7,7]  backbone.layer4 特征图
        attr_logits  [B,5,4]       已重排为数据集属性序 (composition..appeal)
        attr_soft    [B,5]         1 + Σ sigmoid(·)，可微
        attr_hard    [B,5]         1 + Σ [sigmoid(·)>0.5]
        total        [B]           SGIN 原始 60-100 输出
    """

    def __init__(self, sgin_model: nn.Module, freeze: bool = False):
        super().__init__()
        if not hasattr(sgin_model, "backbone"):
            raise AttributeError("sgin_model 缺少 .backbone，无法注册 layer4 hook")
        if not hasattr(sgin_model, "aag"):
            raise AttributeError("sgin_model 缺少 .aag，无法注册图节点 hook")

        self.sgin = sgin_model
        self.frozen = bool(freeze)
        self._captured: Dict[str, torch.Tensor] = {}

        self.sgin.backbone.layer4.register_forward_hook(self._hook_f4)
        self.sgin.aag.register_forward_hook(self._hook_nodes)

        if self.frozen:
            for p in self.sgin.parameters():
                p.requires_grad_(False)

    # hooks ---------------------------------------------------------------
    def _hook_f4(self, module, inputs, output):
        self._captured["f4"] = output

    def _hook_nodes(self, module, inputs, output):
        nodes = output[0] if isinstance(output, (tuple, list)) else output
        self._captured["nodes"] = nodes

    # forward -------------------------------------------------------------
    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        _validate_rank(images, "sgin_images", 4)
        if images.size(1) != 1:
            raise ValueError(
                f"SGIN 输入必须是单通道灰度图 [B,1,H,W], 实际 {tuple(images.shape)}"
            )
        if self.frozen:
            self.sgin.eval()
        self._captured.clear()
        total_raw, attrs_dict = self.sgin(images)

        nodes = self._captured.get("nodes")
        f4 = self._captured.get("f4")
        if nodes is None or f4 is None:
            raise RuntimeError(
                "SGIN hook 未捕获到中间特征；请确认模型 forward 经过 backbone.layer4 与 aag"
            )
        if nodes.dim() == 2:
            nodes = nodes.unsqueeze(0)
        _validate_rank(nodes, "graph_nodes", 3, batch=images.size(0))

        try:
            stacked = torch.stack([attrs_dict[name] for name in SGIN_ATTR_ORDER], dim=1)
        except KeyError as exc:
            raise KeyError(
                f"SGIN 属性输出缺少 {exc}; 实际 keys={list(attrs_dict.keys())}"
            ) from exc

        attr_logits = stacked[:, list(DATASET_TO_SGIN_INDEX), :].contiguous()
        probs = torch.sigmoid(attr_logits.clamp(-12.0, 12.0))
        attr_soft = 1.0 + probs.sum(dim=-1)
        attr_hard = (probs > 0.5).to(probs.dtype).sum(dim=-1) + 1.0
        total = total_raw.reshape(total_raw.size(0))

        return {
            "graph_nodes": nodes,
            "f4": f4,
            "attr_logits": attr_logits,
            "attr_soft": attr_soft,
            "attr_hard": attr_hard,
            "total": total,
        }


# ---------------------------------------------------------------------------
# 融合模块 ①：SGIN → Qwen 软提示
# ---------------------------------------------------------------------------

class ScoreConditionedSoftPrompt(nn.Module):
    """
    把 SGIN 的图节点与分数编码成 Qwen 可消费的软提示 token:

        graph_nodes [B,6,d_sgin] ─ proj ─┐
                                         ├─ cat ─ LayerNorm ─▶ [B,6+K,d_vl]
        [attr_soft(5), total/100] ─ MLP ─┘

    token 顺序: node0(global), node1..5(属性), K 个分数 token。
    软提示只由 SGIN 前向结果决定，不读取任何目标文本 (SKILL.md 检查项 13)。
    """

    def __init__(self, d_sgin: int = 512, d_vl: int = 3584, num_nodes: int = 6,
                 num_attrs: int = 5, num_score_tokens: int = 4,
                 hidden_dim: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.num_nodes = num_nodes
        self.num_score_tokens = num_score_tokens
        self.d_vl = d_vl

        self.node_norm = nn.LayerNorm(d_sgin)
        self.node_proj = nn.Linear(d_sgin, d_vl)
        self.node_type = nn.Parameter(torch.zeros(1, num_nodes, d_vl))

        self.score_mlp = nn.Sequential(
            nn.Linear(num_attrs + 1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_score_tokens * d_vl),
        )
        self.score_norm = nn.LayerNorm(d_vl)
        self.out_norm = nn.LayerNorm(d_vl)
        self.dropout = nn.Dropout(dropout)
        self._reset_parameters()

    def _reset_parameters(self):
        for module in (self.node_proj, self.score_mlp):
            for layer in module.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.normal_(layer.weight, std=0.02)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.node_type)

    def forward(self, graph_nodes: torch.Tensor, attr_scores: torch.Tensor,
                total_score: torch.Tensor) -> torch.Tensor:
        """
        graph_nodes [B,6,d_sgin]
        attr_scores [B,5] ∈[1,5] (可微软分数)
        total_score [B] ∈[60,100]
        → soft_tokens [B, 6+K, d_vl]
        """
        batch = graph_nodes.size(0)
        _validate_rank(graph_nodes, "graph_nodes", 3, batch=batch)
        _validate_rank(attr_scores, "attr_scores", 2, batch=batch)
        _validate_rank(total_score, "total_score", 1, batch=batch)

        nodes = self.node_proj(self.node_norm(graph_nodes)) + self.node_type
        score_in = torch.cat(
            [attr_scores, (total_score / 100.0).unsqueeze(-1)], dim=-1
        )
        score_tokens = self.score_mlp(score_in).view(
            batch, self.num_score_tokens, self.d_vl
        )
        score_tokens = self.score_norm(score_tokens)
        tokens = torch.cat([nodes, score_tokens], dim=1)
        return self.out_norm(self.dropout(tokens))


# ---------------------------------------------------------------------------
# 融合模块 ②：Qwen → SGIN 上下文引导评分路由（项目自定义）
# ---------------------------------------------------------------------------

class DescriptionGuidedScoreRouter(nn.Module):
    """
    用不含答案的 Qwen 上下文表征校准 SGIN 的 5 个属性分:

        desc ─▶ router 权重 w∈Δ^5   （每个属性被"关注"的程度）
             ─▶ 有界残差 tanh(·)*r_max
             ─▶ gate σ(·) 控制残差幅度

        calibrated_attr = clamp(base_attr + gate * residual, 1, 5)
        residual        = w * tanh(residual_head(desc)) * r_max
        fused_total     = base_total + gate * 10*tanh(total_residual_head(desc))

    残差层零初始化、gate 偏置 -2，使训练起点严格等于 SGIN 自身的输出，
    避免融合模块早期破坏已收敛的评分头。
    """

    def __init__(self, d_vl: int = 3584, num_attrs: int = 5,
                 hidden_dim: int = 1024, max_residual: float = 1.0,
                 dropout: float = 0.1):
        super().__init__()
        self.num_attrs = num_attrs
        self.max_residual = float(max_residual)

        self.router = nn.Sequential(
            nn.Linear(d_vl, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_attrs),
        )
        self.residual = nn.Sequential(
            nn.Linear(d_vl, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_attrs),
        )
        self.gate = nn.Sequential(
            nn.Linear(d_vl, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.total_fuse = nn.Sequential(
            nn.Linear(d_vl, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        nn.init.constant_(self.gate[-1].bias, -2.0)
        nn.init.zeros_(self.total_fuse[-1].weight)
        nn.init.zeros_(self.total_fuse[-1].bias)

    def forward(self, desc_embed: torch.Tensor, base_attr: torch.Tensor,
                base_total: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        desc_embed [B,d_vl]; base_attr [B,5]; base_total [B]
        """
        batch = desc_embed.size(0)
        _validate_rank(desc_embed, "desc_embed", 2, batch=batch)
        _validate_rank(base_attr, "base_attr", 2, batch=batch)
        _validate_rank(base_total, "base_total", 1, batch=batch)

        router_weights = torch.softmax(self.router(desc_embed), dim=-1)
        residual = (torch.tanh(self.residual(desc_embed))
                    * self.max_residual * router_weights)
        gate = torch.sigmoid(self.gate(desc_embed))
        calibrated_attr = torch.clamp(
            base_attr + gate * residual, min=1.0, max=5.0
        )

        # Aesthetics MOS is not an assumed affine sum of ordinal attributes.
        # Learn a bounded correction; zero initialization preserves SGIN exactly.
        fuse_weight = gate.squeeze(-1)
        total_residual = 10.0 * torch.tanh(self.total_fuse(desc_embed)).squeeze(-1)
        fused_total = base_total + fuse_weight * total_residual

        return {
            "router_weights": router_weights,
            "residual": residual,
            "gate": gate.squeeze(-1),
            "calibrated_attr": calibrated_attr,
            "total_residual": total_residual,
            "fused_total": fused_total,
            "fuse_weight": fuse_weight,
        }


# ---------------------------------------------------------------------------
# 融合模块 ③：多正例跨模态对比对齐
# ---------------------------------------------------------------------------

class CrossModalContrastiveAligner(nn.Module):
    """
    SGIN 全局图节点 ↔ Qwen 上下文表征的多正例对比损失。

    - 两模态各自投影到 proj_dim 后 L2 归一化；
    - 可学习温度（clamp 上限 100，防止早期塌缩）；
    - group_ids 可选：同一张图的不同 tag 行均为正例。
    仅参考语义对齐思路；不包含 RALI 的 CLIP/PCA/分桶聚类评分流程。
    """

    def __init__(self, d_sgin: int = 512, d_vl: int = 3584,
                 proj_dim: int = 256, temperature: float = 0.07,
                 learnable_temperature: bool = True):
        super().__init__()
        self.sgin_proj = nn.Sequential(
            nn.Linear(d_sgin, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
        )
        self.vl_proj = nn.Sequential(
            nn.Linear(d_vl, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
        )
        init_scale = torch.tensor(1.0 / max(float(temperature), 1e-4)).log()
        if learnable_temperature:
            self.logit_scale = nn.Parameter(init_scale)
        else:
            self.register_buffer("logit_scale", init_scale)

    def forward(self, sgin_embed: torch.Tensor, vl_embed: torch.Tensor,
                group_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch = sgin_embed.size(0)
        if batch < 2:
            return sgin_embed.sum() * 0.0

        z_sgin = F.normalize(self.sgin_proj(sgin_embed), dim=-1)
        z_vl = F.normalize(self.vl_proj(vl_embed), dim=-1)
        scale = self.logit_scale.exp().clamp(max=100.0)

        logits = scale * (z_sgin @ z_vl.t())  # [B,B]
        if group_ids is not None:
            group_ids = group_ids.reshape(-1).to(logits.device)
            if group_ids.numel() != batch:
                raise ValueError("group_ids must contain one image id per row")
            positives = group_ids.unsqueeze(0) == group_ids.unsqueeze(1)
        else:
            positives = torch.eye(batch, device=logits.device, dtype=torch.bool)
        targets = positives.float() / positives.sum(dim=-1, keepdim=True)
        # Multiple tag descriptions of one image are positives, not mutually
        # exclusive pairs. This is a project adaptation, not full RALI.
        loss_s2v = -(targets * F.log_softmax(logits.float(), dim=1)).sum(1).mean()
        loss_v2s = -(targets.t() * F.log_softmax(logits.t().float(), dim=1)).sum(1).mean()
        return 0.5 * (loss_s2v + loss_v2s)


# ---------------------------------------------------------------------------
# 融合模块 ④：Qwen 侧有序评分辅助头（在线训练）
# ---------------------------------------------------------------------------

class QwenOrdinalHeads(nn.Module):
    """
    以无答案 Qwen 上下文表征为输入，输出 5×4 累计阈值 logits 与总分。

    - attr_head / total_head 零初始化：初始 logits=0 → 属性预测恒为 3、
      总分恒为 80，不干扰训练早期的生成 loss；
    - 该头由 GT 监督（loss_desc），再作为软教师蒸馏进 SGIN（loss_kd）。
    """

    def __init__(self, d_vl: int = 3584, num_attrs: int = 5,
                 num_thresholds: int = 4, hidden_dim: int = 1024,
                 dropout: float = 0.1, total_min: float = 60.0,
                 total_range: float = 40.0):
        super().__init__()
        self.num_attrs = num_attrs
        self.num_thresholds = num_thresholds
        self.total_min = float(total_min)
        self.total_range = float(total_range)

        self.trunk = nn.Sequential(
            nn.Linear(d_vl, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.attr_head = nn.Linear(hidden_dim, num_attrs * num_thresholds)
        self.total_head = nn.Linear(hidden_dim, 1)

        nn.init.normal_(self.trunk[0].weight, std=0.02)
        nn.init.zeros_(self.trunk[0].bias)
        nn.init.zeros_(self.attr_head.weight)
        nn.init.zeros_(self.attr_head.bias)
        nn.init.zeros_(self.total_head.weight)
        nn.init.zeros_(self.total_head.bias)

    def forward(self, desc_embed: torch.Tensor) -> Dict[str, torch.Tensor]:
        batch = desc_embed.size(0)
        hidden = self.trunk(desc_embed)
        attr_logits = self.attr_head(hidden).view(
            batch, self.num_attrs, self.num_thresholds
        )
        total = self.total_min + self.total_range * torch.sigmoid(
            self.total_head(hidden)
        ).squeeze(-1)
        return {"attr_logits": attr_logits, "total": total}


# ---------------------------------------------------------------------------
# 融合模块 ⑤：语言条件化 MIL（Qwen vision patch 网格）
# ---------------------------------------------------------------------------

def _split_vision_embeds(
    vision_embeds,
    vision_grid_thw: Optional[torch.Tensor],
    merge_size: int = 2,
) -> List[torch.Tensor]:
    """把 collate 的 cache 结果统一成逐样本 [N_i, D] 列表。"""
    if isinstance(vision_embeds, (list, tuple)):
        return [e for e in vision_embeds]
    if not torch.is_tensor(vision_embeds):
        raise TypeError(
            f"vision_embeds 期望 list[Tensor] 或 Tensor, 实际 {type(vision_embeds)}"
        )
    if vision_embeds.dim() == 2:
        return [vision_embeds]
    if vision_embeds.dim() != 3:
        raise ValueError(
            f"vision_embeds 期望 [B,N,D] / [N,D] / list, 实际 {tuple(vision_embeds.shape)}"
        )
    if vision_grid_thw is None:
        raise ValueError("padded vision_embeds 需要 vision_grid_thw 才能拆分")

    split: List[torch.Tensor] = []
    for i in range(vision_embeds.size(0)):
        grid = vision_grid_thw[i].tolist()
        if len(grid) != 3:
            raise ValueError(f"vision_grid_thw[{i}] 期望 3 个值, 实际 {grid}")
        _, h, w = (int(v) for v in grid)
        count = (h // merge_size) * (w // merge_size)
        split.append(vision_embeds[i, :count, :])
    return split


class LanguageConditionedMIL(nn.Module):
    """
    在 Qwen 原生 merger 网格 (16×16) 上做 tag 条件化的缺陷存在性监督:

        vision patches [1,D,H_m,W_m] + tag 文本 query [1,256]
          → MILModule.single_scale_heatmap → [1,1,H_m,W_m]
          → MILPoolingHead (hm/(sum+1.0)) → logit

    与 SKILL.md §5 一致：text query、单尺度、原生网格、+1.0 平滑。
    """

    def __init__(self, vision_dim: int = 3584, num_tags: int = 25,
                 tag_hidden_dim: int = 256, merge_size: int = 2):
        super().__init__()
        self.merge_size = int(merge_size)
        self.lang_encoder = LanguageQueryEncoder(
            text_dim=vision_dim, tag_hidden_dim=tag_hidden_dim, num_dimensions=0
        )
        self.mil = MILModule(
            in_channels=vision_dim,
            num_tags=num_tags,
            tag_hidden_dim=tag_hidden_dim,
            tag_query_mode="text",
        )
        self.pool_head = MILPoolingHead(in_channels=vision_dim)

    def forward(self, vision_embeds, vision_grid_thw: Optional[torch.Tensor],
                lang_embeds: torch.Tensor,
                lang_mask: Optional[torch.Tensor] = None,
                dim_indices: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        vision_embeds: list[[N_i,D]] 或 [B,N,D]；vision_grid_thw [B,3] (pre-merge)
        lang_embeds [B,Lq,D], lang_mask [B,Lq]
        → logits [B], heatmaps list[[1,1,H_m,W_m]]
        """
        embeds_list = _split_vision_embeds(
            vision_embeds, vision_grid_thw, merge_size=self.merge_size
        )
        batch = len(embeds_list)
        queries = self.lang_encoder(lang_embeds, lang_mask)
        _validate_rank(queries, "lang_query", 2, batch=batch)

        dtype = _module_dtype(self.mil)
        logits: List[torch.Tensor] = []
        heatmaps: List[torch.Tensor] = []

        for i in range(batch):
            patches = embeds_list[i]
            if patches.dim() != 2:
                raise ValueError(
                    f"vision_embeds[{i}] 期望 [N,D], 实际 {tuple(patches.shape)}"
                )
            patches = patches.to(dtype)
            count, channels = patches.shape

            if vision_grid_thw is not None:
                grid = vision_grid_thw[i].tolist()
                _, h, w = (int(v) for v in grid)
            else:
                side = int(round(count ** 0.5))
                if side * side != count:
                    raise ValueError(
                        f"vision_embeds[{i}] N={count} 非完全平方，且缺少 grid_thw"
                    )
                h = w = side * self.merge_size

            h_m = h // self.merge_size
            w_m = w // self.merge_size
            if h_m * w_m != count:
                raise ValueError(
                    f"vision_embeds[{i}] N={count} 与 merger 网格 {h_m}×{w_m} 不一致"
                )

            patch_2d = patches.transpose(0, 1).view(1, channels, h_m, w_m)
            heatmap, _ = self.mil.single_scale_heatmap(
                patch_2d, lang_query=queries[i:i + 1],
                dimension_channel=None if dim_indices is None else int(dim_indices[i].item()),
            )
            logit = self.pool_head(patch_2d, heatmap)
            logits.append(logit)
            heatmaps.append(heatmap)

        return {"logits": torch.cat(logits, dim=0), "heatmaps": heatmaps}


# ---------------------------------------------------------------------------
# 损失配置：skill 公式 + 融合项
# ---------------------------------------------------------------------------

class FusionLoss:
    """
    total_loss =
        loss_gen
      + lambda_attr   * loss_attr      # SGIN 5 属性有序 BCE
      + lambda_total  * loss_total     # SGIN 总分 smooth_l1
      + lambda_mil    * loss_mil       # MIL BCE (tag pos_weight)
      + kd_weight     * loss_kd        # Qwen 软教师 → SGIN
      + lambda_align  * loss_align     # 多正例对比损失
      + lambda_router * loss_router    # 融合分监督
      + lambda_desc   * loss_desc      # Qwen 评分头 GT 监督
      + lambda_rreg   * loss_rreg      # 路由残差正则

    skill 默认的四个系数保持不变；融合专属项默认取较小值。
    """

    def __init__(self, lambda_attr: float = 1.5, lambda_total: float = 0.5,
                 lambda_mil: float = 0.3, kd_weight: float = 0.3,
                 lambda_align: float = 0.1, lambda_router: float = 0.2,
                 lambda_desc: float = 0.5, lambda_rreg: float = 0.01):
        self.lambda_attr = float(lambda_attr)
        self.lambda_total = float(lambda_total)
        self.lambda_mil = float(lambda_mil)
        self.kd_weight = float(kd_weight)
        self.lambda_align = float(lambda_align)
        self.lambda_router = float(lambda_router)
        self.lambda_desc = float(lambda_desc)
        self.lambda_rreg = float(lambda_rreg)

    def __call__(self, parts: Dict[str, torch.Tensor]
                 ) -> Tuple[torch.Tensor, Dict[str, float]]:
        required = (
            "loss_gen", "loss_attr", "loss_total", "loss_mil",
            "loss_kd", "loss_align", "loss_router", "loss_desc",
            "loss_rreg",
        )
        missing = [k for k in required if k not in parts]
        if missing:
            raise KeyError(f"FusionLoss 缺少损失项: {missing}")

        weighted = {
            "loss_gen": parts["loss_gen"],
            "loss_attr": self.lambda_attr * parts["loss_attr"],
            "loss_total": self.lambda_total * parts["loss_total"],
            "loss_mil": self.lambda_mil * parts["loss_mil"],
            "loss_kd": self.kd_weight * parts["loss_kd"],
            "loss_align": self.lambda_align * parts["loss_align"],
            "loss_router": self.lambda_router * parts["loss_router"],
            "loss_desc": self.lambda_desc * parts["loss_desc"],
            "loss_rreg": self.lambda_rreg * parts["loss_rreg"],
        }
        total = weighted["loss_gen"]
        for key in required[1:]:
            total = total + weighted[key]

        detached = {k: float(v.detach().item()) for k, v in weighted.items()}
        detached["loss_total_all"] = float(total.detach().item())
        return total, detached


# ---------------------------------------------------------------------------
# 主框架
# ---------------------------------------------------------------------------

def _resolve_attr(module: nn.Module, path: str):
    current = module
    for part in path.split("."):
        if not hasattr(current, part):
            return None
        current = getattr(current, part)
    return current


class SketchFusionFramework(nn.Module):
    """
    SGIN(评分) + Qwen2.5-VL(描述) 双模型融合框架。

    依赖注入：
      - sgin_model: 已用 SketchSiam 100ep backbone 初始化的 SGINet
      - vlm_model : Qwen2.5-VL-7B（LoRA 由训练脚本注入，本类只管前向）
    图像输入：
      - sgin_images: [B,1,224,224] 灰度归一化图（SGIN 分支每步必用）
      - vision_embeds / vision_grid_thw: Qwen vision cache（可缺省，缺省时
        从 input_ids 的 image_pad 位置保留原始 embedding）

    batch 契约（dict，键均为 tensor 或 list）:
        input_ids        [B,L]     chat template + 展开后的 image_pad
        attention_mask   [B,L]
        labels           [B,L]     answer 前全 -100
        sgin_images      [B,1,224,224]
        scores           [B,7]     [total, comp, light, tex, stru, appeal, has_defect]
        vision_embeds    list[[N_i,D]] 或 [B,N,D]
        vision_grid_thw  [B,3]     pre-merge (1,h,w)
        lang_ids         [B,Lq]    tag 文本 token
        lang_mask        [B,Lq]
        tag_names        list[str] 可选，用于 MIL pos_weight
        group_ids        [B]       可选，同图行号，用于对比学习屏蔽
        prompt_mask      [B,L]     可选，必须排除所有答案位置
    """

    def __init__(
        self,
        sgin_model: nn.Module,
        vlm_model: nn.Module,
        *,
        d_sgin: int = 512,
        d_vl: int = 3584,
        num_attrs: int = 5,
        num_thresholds: int = 4,
        num_score_tokens: int = 4,
        num_tags: int = 25,
        tag_hidden_dim: int = 256,
        merge_size: int = 2,
        freeze_sgin: bool = False,
        freeze_vision_encoder: bool = True,
        image_pad_token_id: int = DEFAULT_IMAGE_PAD_TOKEN_ID,
        prefix_token_id: int = DEFAULT_PREFIX_TOKEN_ID,
        router_hidden: int = 1024,
        desc_hidden: int = 1024,
        dropout: float = 0.1,
        contrastive_dim: int = 256,
        contrastive_temperature: float = 0.07,
        max_router_residual: float = 1.0,
        detach_sgin_in_prompt: bool = True,
        total_min: float = 60.0,
        total_range: float = 40.0,
        loss_cfg: Optional[Any] = None,
    ):
        super().__init__()

        if not hasattr(vlm_model, "get_input_embeddings"):
            raise AttributeError("vlm_model 缺少 get_input_embeddings")
        if num_attrs != len(DATASET_ATTR_ORDER):
            raise ValueError(
                f"num_attrs={num_attrs} 与数据集属性数 {len(DATASET_ATTR_ORDER)} 不一致"
            )

        self.d_sgin = int(d_sgin)
        self.d_vl = int(d_vl)
        self.num_attrs = int(num_attrs)
        self.num_thresholds = int(num_thresholds)
        self.merge_size = int(merge_size)
        self.image_pad_token_id = int(image_pad_token_id)
        self.prefix_token_id = int(prefix_token_id)
        self.detach_sgin_in_prompt = bool(detach_sgin_in_prompt)
        self.total_min = float(total_min)
        self.total_range = float(total_range)

        # ---- 双模型 ------------------------------------------------
        self.sgin_branch = SGINBranch(sgin_model, freeze=freeze_sgin)
        self.vlm_model = vlm_model
        if freeze_vision_encoder:
            self._freeze_vision_encoder()

        # ---- 融合模块 ----------------------------------------------
        self.soft_prompt = ScoreConditionedSoftPrompt(
            d_sgin=self.d_sgin, d_vl=self.d_vl,
            num_nodes=6, num_attrs=self.num_attrs,
            num_score_tokens=num_score_tokens,
            hidden_dim=router_hidden, dropout=dropout,
        )
        self.score_router = DescriptionGuidedScoreRouter(
            d_vl=self.d_vl, num_attrs=self.num_attrs,
            hidden_dim=router_hidden, max_residual=max_router_residual,
            dropout=dropout,
        )
        self.aligner = CrossModalContrastiveAligner(
            d_sgin=self.d_sgin, d_vl=self.d_vl,
            proj_dim=contrastive_dim,
            temperature=contrastive_temperature,
        )
        self.qwen_heads = QwenOrdinalHeads(
            d_vl=self.d_vl, num_attrs=self.num_attrs,
            num_thresholds=self.num_thresholds,
            hidden_dim=desc_hidden, dropout=dropout,
            total_min=self.total_min, total_range=self.total_range,
        )
        self.mil = LanguageConditionedMIL(
            vision_dim=self.d_vl, num_tags=num_tags,
            tag_hidden_dim=tag_hidden_dim, merge_size=self.merge_size,
        )

        # ---- 损失配置 ----------------------------------------------
        if loss_cfg is None:
            self.fusion_loss = FusionLoss()
        elif isinstance(loss_cfg, FusionLoss):
            self.fusion_loss = loss_cfg
        elif isinstance(loss_cfg, dict):
            self.fusion_loss = FusionLoss(**loss_cfg)
        else:
            raise TypeError(f"loss_cfg 期望 None/FusionLoss/dict, 实际 {type(loss_cfg)}")

        # ---- tag 词表与 MIL pos_weight -----------------------------
        self.register_buffer("mil_pos_weight", torch.ones(num_tags))
        self._registered_tags: List[str] = []
        self._tag_to_index: Dict[str, int] = {}

    # ------------------------------------------------------------------
    # 配置接口
    # ------------------------------------------------------------------
    def _freeze_vision_encoder(self) -> bool:
        visual = _resolve_attr(self.vlm_model, "visual")
        if visual is None:
            visual = _resolve_attr(self.vlm_model, "model.visual")
        if visual is None:
            return False
        for param in visual.parameters():
            param.requires_grad_(False)
        return True

    def set_tag_vocab(self, tags: Sequence[str],
                      pos_weights: Optional[Sequence[float]] = None) -> None:
        """注册训练 fold 的 tag 词表与逐 tag pos_weight（Laplace+1, cap 10）。"""
        unique = list(dict.fromkeys(str(t) for t in tags))
        if not unique:
            raise ValueError("tags 不能为空")
        self._registered_tags = unique
        self._tag_to_index = {t: i for i, t in enumerate(unique)}
        if pos_weights is None:
            weights = torch.ones(len(unique))
        else:
            weights = torch.as_tensor(list(pos_weights), dtype=torch.float32)
            if weights.numel() != len(unique):
                raise ValueError(
                    f"pos_weights 长度 {weights.numel()} 与 tag 数 {len(unique)} 不一致"
                )
        self.mil_pos_weight = weights

    def _tag_pos_weight(self, tag_names: Optional[Sequence[str]],
                        batch_size: int, device: torch.device) -> torch.Tensor:
        if tag_names is None:
            return torch.ones(batch_size, device=device)
        weights = self.mil_pos_weight.to(device)
        indices: List[int] = []
        for name in tag_names:
            idx = self._tag_to_index.get(str(name))
            if idx is None or idx >= weights.numel():
                return torch.ones(batch_size, device=device)
            indices.append(idx)
        index_tensor = torch.as_tensor(indices, dtype=torch.long, device=device)
        return weights[index_tensor]

    # ------------------------------------------------------------------
    # 输入构造
    # ------------------------------------------------------------------
    def _embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        embed_layer = self.vlm_model.get_input_embeddings()
        return embed_layer(input_ids).clone()

    def _splice_vision_embeds(self, inputs_embeds: torch.Tensor,
                              input_ids: torch.Tensor, vision_embeds,
                              vision_grid_thw: Optional[torch.Tensor]
                              ) -> torch.Tensor:
        if vision_embeds is None:
            return inputs_embeds
        embeds_list = _split_vision_embeds(
            vision_embeds, vision_grid_thw, merge_size=self.merge_size
        )
        if len(embeds_list) != inputs_embeds.size(0):
            raise ValueError(
                f"vision_embeds 样本数 {len(embeds_list)} 与 batch "
                f"{inputs_embeds.size(0)} 不一致"
            )
        image_mask = input_ids == self.image_pad_token_id
        counts = image_mask.sum(dim=1)
        for i, sample_embed in enumerate(embeds_list):
            count = int(counts[i].item())
            if count == 0:
                raise ValueError(f"样本 {i} 的 input_ids 中没有 image_pad token")
            if count != sample_embed.size(0):
                raise ValueError(
                    f"样本 {i} image_pad 数 {count} != vision embeds "
                    f"{sample_embed.size(0)}; 请检查 collate 的占位符展开"
                )
            inputs_embeds[i][image_mask[i]] = sample_embed.to(
                inputs_embeds.dtype
            )
        return inputs_embeds

    def _prepend_soft_prompt(self, text_embeds: torch.Tensor,
                             input_ids: torch.Tensor,
                             attention_mask: torch.Tensor,
                             labels: Optional[torch.Tensor],
                             soft_tokens: torch.Tensor
                             ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                        Optional[torch.Tensor], int]:
        batch, prefix_len = soft_tokens.shape[0], soft_tokens.shape[1]
        soft_tokens = soft_tokens.to(text_embeds.dtype)

        prefix_ids = torch.full(
            (batch, prefix_len), self.prefix_token_id,
            dtype=input_ids.dtype, device=input_ids.device,
        )
        prefix_mask = torch.ones(
            (batch, prefix_len), dtype=attention_mask.dtype,
            device=attention_mask.device,
        )
        full_embeds = torch.cat([soft_tokens, text_embeds], dim=1)
        full_ids = torch.cat([prefix_ids, input_ids], dim=1)
        full_mask = torch.cat([prefix_mask, attention_mask], dim=1)

        full_labels = None
        if labels is not None:
            prefix_labels = torch.full(
                (batch, prefix_len), -100,
                dtype=labels.dtype, device=labels.device,
            )
            full_labels = torch.cat([prefix_labels, labels], dim=1)
        return full_embeds, full_ids, full_mask, full_labels, prefix_len

    def _run_vlm(self, input_ids: torch.Tensor, inputs_embeds: torch.Tensor,
                 attention_mask: torch.Tensor,
                 labels: Optional[torch.Tensor],
                 vision_grid_thw: Optional[torch.Tensor] = None):
        kwargs: Dict[str, Any] = {}
        if labels is not None:
            kwargs["labels"] = labels
        if vision_grid_thw is not None:
            kwargs["image_grid_thw"] = vision_grid_thw
        return self.vlm_model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
            **kwargs,
        )

    @staticmethod
    def _generation_loss(outputs, full_labels: Optional[torch.Tensor],
                         logits: Optional[torch.Tensor]) -> torch.Tensor:
        if full_labels is None:
            device = logits.device if logits is not None else torch.device("cpu")
            return torch.zeros((), device=device)
        loss = getattr(outputs, "loss", None)
        if loss is not None:
            return loss
        if logits is None:
            logits = _model_logits(outputs)
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = full_labels[..., 1:].contiguous()
        return F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )

    # ------------------------------------------------------------------
    # 前向
    # ------------------------------------------------------------------
    def build_multimodal_inputs(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """构建 Qwen 输入：软提示 + 文本 embedding + vision cache 拼接。"""
        for key in ("input_ids", "attention_mask", "sgin_images"):
            if key not in batch:
                raise KeyError(f"batch 缺少字段: {key}")

        input_ids = batch["input_ids"].long()
        attention_mask = batch["attention_mask"].long()
        labels = batch.get("labels")
        if labels is not None:
            labels = labels.long()
        device = input_ids.device

        sgin_out = self.sgin_branch(batch["sgin_images"].to(device))

        nodes_for_prompt = sgin_out["graph_nodes"]
        if self.detach_sgin_in_prompt:
            nodes_for_prompt = nodes_for_prompt.detach()
        soft_tokens = self.soft_prompt(
            nodes_for_prompt,
            sgin_out["attr_soft"].detach(),
            sgin_out["total"].detach(),
        )

        text_embeds = self._embed_input_ids(input_ids)
        text_embeds = self._splice_vision_embeds(
            text_embeds, input_ids,
            batch.get("vision_embeds"), batch.get("vision_grid_thw"),
        )
        (full_embeds, full_ids, full_mask,
         full_labels, prefix_len) = self._prepend_soft_prompt(
            text_embeds, input_ids, attention_mask, labels, soft_tokens
        )

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "sgin_out": sgin_out,
            "soft_tokens": soft_tokens,
            "full_embeds": full_embeds,
            "full_ids": full_ids,
            "full_mask": full_mask,
            "full_labels": full_labels,
            "prefix_len": prefix_len,
        }

    def forward(self, batch: Dict[str, Any],
                compute_generation: bool = True) -> Dict[str, Any]:
        """
        compute_generation=True passes labels to the language loss.
        Both modes pool only contextual prompt positions for scoring.
        Reference answers never enter the router or auxiliary score head.
        """
        built = self.build_multimodal_inputs(batch)
        input_ids = built["input_ids"]
        attention_mask = built["attention_mask"]
        labels = built["labels"]
        sgin_out = built["sgin_out"]
        prefix_len = built["prefix_len"]
        batch_size, device = input_ids.size(0), input_ids.device

        if "scores" not in batch:
            raise KeyError("batch 缺少字段: scores [B,7]")
        scores = batch["scores"].to(device=device, dtype=torch.float32)
        _validate_rank(scores, "scores", 2, batch=batch_size)
        if scores.size(1) < 7:
            raise ValueError(
                f"scores 期望 [B,7]=[total,5attr,has_defect], 实际 {tuple(scores.shape)}"
            )
        total_gt = scores[:, 0]
        attr_gt = scores[:, 1:6]
        has_defect = batch.get("has_defect")
        if has_defect is None:
            has_defect = scores[:, 6]
        has_defect = has_defect.to(device=device, dtype=torch.float32).reshape(-1)

        vlm_labels = built["full_labels"] if compute_generation else None
        outputs = self._run_vlm(
            built["full_ids"], built["full_embeds"], built["full_mask"], vlm_labels,
            batch.get("vision_grid_thw"),
        )
        last_hidden = _last_hidden_state(outputs)
        text_hidden = last_hidden[:, prefix_len:, :]

        # All score consumers use the same contextual prompt representation in
        # training, validation and generation evaluation. Answer states are only
        # used by the causal language loss, never by score heads or the router.
        if batch.get("desc_text_ids") is not None:
            raise ValueError("desc_text_ids is incompatible with prompt-only score calibration")
        prompt_mask = batch.get("prompt_mask")
        if prompt_mask is None:
            prompt_mask = attention_mask.bool()
            if labels is not None:
                prompt_mask = prompt_mask & (labels == -100)
        if not prompt_mask.bool().any(dim=1).all():
            raise ValueError("Every sample requires a nonempty answer-free prompt mask")
        if labels is not None and (prompt_mask.bool() & (labels != -100)).any():
            raise ValueError("prompt_mask includes reference answer tokens")
        desc_embed = _masked_mean(text_hidden, prompt_mask.to(device).long())

        # ④ 在线评分辅助头
        qwen_out = self.qwen_heads(
            desc_embed.to(_module_dtype(self.qwen_heads))
        )

        # ② 描述引导评分路由（同时训练 SGIN 属性头）
        router_out = self.score_router(
            desc_embed.to(_module_dtype(self.score_router)),
            sgin_out["attr_soft"], sgin_out["total"],
        )

        # ③ 多正例对比对齐
        loss_align = self.aligner(
            sgin_out["graph_nodes"][:, 0, :],
            desc_embed.to(_module_dtype(self.aligner)),
            batch.get("group_ids"),
        )

        # ⑤ 语言条件化 MIL（依赖 vision cache）
        mil_logits: Optional[torch.Tensor] = None
        mil_heatmaps: List[torch.Tensor] = []
        if batch.get("vision_embeds") is not None and "lang_ids" in batch:
            lang_ids = batch["lang_ids"].to(device).long()
            lang_embeds = self._embed_input_ids(lang_ids)
            dim_names = batch.get("dim_names")
            dim_indices = None if dim_names is None else torch.tensor(
                [DESCRIPTION_DIMENSIONS.index(name) for name in dim_names], device=device,
            )
            mil_out = self.mil(
                batch.get("vision_embeds"), batch.get("vision_grid_thw"),
                lang_embeds.to(_module_dtype(self.mil.lang_encoder)),
                batch.get("lang_mask"),
                dim_indices=dim_indices,
            )
            mil_logits = mil_out["logits"]
            mil_heatmaps = mil_out["heatmaps"]

        # ---- 损失 ----------------------------------------------------
        if vlm_labels is None:
            loss_gen = text_hidden.sum() * 0.0
        else:
            loss_gen = self._generation_loss(
                outputs, vlm_labels, getattr(outputs, "logits", None)
            )

        loss_attr = ordinal_attr_loss(
            sgin_out["attr_logits"], attr_gt, smoothing=0.05
        )
        loss_total = F.smooth_l1_loss(
            sgin_out["total"].float(), total_gt, beta=1.0
        )

        loss_desc = (
            ordinal_attr_loss(qwen_out["attr_logits"], attr_gt, smoothing=0.05)
            + F.smooth_l1_loss(qwen_out["total"].float(), total_gt, beta=1.0)
        )

        teacher_attr = ordinal_soft_probs(qwen_out["attr_logits"].detach())
        # A jointly trained head is not a pretrained LEAF teacher. Transfer
        # only where its detached prediction is closer to GT than SGIN's.
        with torch.no_grad():
            qwen_soft = 1.0 + teacher_attr.sum(-1)
            attr_reliable = ((qwen_soft - attr_gt).abs()
                             < (sgin_out["attr_soft"] - attr_gt).abs()).float()
            total_reliable = ((qwen_out["total"] - total_gt).abs()
                              < (sgin_out["total"] - total_gt).abs()).float()
        kd_attr = F.binary_cross_entropy_with_logits(
            sgin_out["attr_logits"].float(), teacher_attr.float(), reduction="none",
        ).mean(-1)
        kd_total = ((sgin_out["total"].float()
                     - qwen_out["total"].detach().float()) / self.total_range).square()
        loss_kd = ((kd_attr * attr_reliable).sum() / attr_reliable.sum().clamp_min(1)
                   + (kd_total * total_reliable).sum() / total_reliable.sum().clamp_min(1))

        loss_router = (
            F.smooth_l1_loss(router_out["calibrated_attr"].float(), attr_gt, beta=1.0)
            + F.smooth_l1_loss(router_out["fused_total"].float(), total_gt, beta=1.0)
        )
        loss_rreg = router_out["residual"].float().pow(2).mean()

        if mil_logits is not None:
            pos_weight = self._tag_pos_weight(
                batch.get("tag_names"), batch_size, device
            )
            loss_mil = F.binary_cross_entropy_with_logits(
                mil_logits.float(), has_defect.float(), pos_weight=pos_weight
            )
        else:
            loss_mil = sgin_out["total"].sum() * 0.0

        total_loss, loss_terms = self.fusion_loss({
            "loss_gen": loss_gen,
            "loss_attr": loss_attr,
            "loss_total": loss_total,
            "loss_mil": loss_mil,
            "loss_kd": loss_kd,
            "loss_align": loss_align,
            "loss_router": loss_router,
            "loss_desc": loss_desc,
            "loss_rreg": loss_rreg,
        })

        with torch.no_grad():
            fused_attr_hard = torch.round(
                router_out["calibrated_attr"]
            ).clamp(1.0, 5.0)

        return {
            "loss": total_loss,
            "loss_terms": loss_terms,
            "pred_attr": router_out["calibrated_attr"].detach(),
            "pred_attr_hard": fused_attr_hard,
            "pred_total": router_out["fused_total"].detach(),
            "sgin_attr": sgin_out["attr_soft"].detach(),
            "sgin_attr_hard": sgin_out["attr_hard"].detach(),
            "sgin_total": sgin_out["total"].detach(),
            "qwen_attr": ordinal_predict(qwen_out["attr_logits"]).detach(),
            "qwen_total": qwen_out["total"].detach(),
            "router_weights": router_out["router_weights"].detach(),
            "fuse_weight": router_out["fuse_weight"].detach(),
            "mil_logits": None if mil_logits is None else mil_logits.detach(),
            "mil_heatmaps": [h.detach() for h in mil_heatmaps],
            "desc_embed": desc_embed.detach(),
            "targets": {
                "total": total_gt.detach(),
                "attr": attr_gt.detach(),
                "has_defect": has_defect.detach(),
            },
        }

    # ------------------------------------------------------------------
    # 生成（描述与评分共享无答案的上下文条件）
    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate(self, batch: Dict[str, Any], max_new_tokens: int = 128,
                 **gen_kwargs) -> torch.Tensor:
        was_training = self.training
        self.eval()
        try:
            labels = batch.get("labels")
            if labels is not None and (labels != -100).any():
                raise ValueError("generate requires a prompt-only batch, without reference labels")
            built = self.build_multimodal_inputs(batch)
            return self.vlm_model.generate(
                input_ids=built["full_ids"],
                inputs_embeds=built["full_embeds"],
                attention_mask=built["full_mask"],
                image_grid_thw=batch.get("vision_grid_thw"),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                **gen_kwargs,
            )
        finally:
            self.train(was_training)


# ---------------------------------------------------------------------------
# 内置 CPU 冒烟测试（python fusion_framework.py）
# 远程服务器上无权重也能验证：前向形状、五通道梯度、MIL 热图、评估路径。
# ---------------------------------------------------------------------------

def _build_dummy_smoke_test():
    from types import SimpleNamespace

    class _DummyBackbone(nn.Module):
        def __init__(self, width=32):
            super().__init__()
            self.stem = nn.Conv2d(1, width, 3, stride=2, padding=1)
            self.layer4 = nn.Conv2d(width, 2048, 3, padding=1)

    class _DummyAAG(nn.Module):
        def __init__(self, d_sgin):
            super().__init__()
            self.proj = nn.Linear(d_sgin, d_sgin)

        def forward(self, feat_global, feat_attrs_list):
            stacked = torch.stack([feat_global] + list(feat_attrs_list), dim=1)
            return self.proj(stacked)

    class _DummySGIN(nn.Module):
        def __init__(self, d_sgin=64):
            super().__init__()
            self.backbone = _DummyBackbone()
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fusion_fc = nn.Linear(2048, d_sgin)
            self.global_proj = nn.Linear(d_sgin, d_sgin)
            self.attr_proj = nn.Linear(d_sgin, d_sgin)
            self.aag = _DummyAAG(d_sgin)
            self.attr_heads = nn.ModuleDict({
                name: nn.Linear(d_sgin, 4) for name in SGIN_ATTR_ORDER
            })
            self.total_head = nn.Linear(d_sgin, 1)

        def forward(self, images):
            f4 = self.backbone.layer4(self.backbone.stem(images))
            fused = self.fusion_fc(self.pool(f4).flatten(1))
            feat_global = self.global_proj(fused)
            feat_attrs = [self.attr_proj(fused) for _ in SGIN_ATTR_ORDER]
            nodes = self.aag(feat_global, feat_attrs)
            refined_global, refined_attrs = nodes[:, 0], nodes[:, 1:]
            attrs = {
                name: self.attr_heads[name](refined_attrs[:, i])
                for i, name in enumerate(SGIN_ATTR_ORDER)
            }
            return self.total_head(refined_global), attrs

    class _DummyVLM(nn.Module):
        def __init__(self, vocab=128, d_vl=32):
            super().__init__()
            self.embed = nn.Embedding(vocab, d_vl)
            self.proj = nn.Linear(d_vl, d_vl)

        def get_input_embeddings(self):
            return self.embed

        def forward(self, input_ids=None, inputs_embeds=None,
                    attention_mask=None, labels=None,
                    output_hidden_states=True, use_cache=False, **kwargs):
            hidden = self.proj(inputs_embeds)
            logits = hidden @ self.embed.weight.t()
            loss = None
            if labels is not None:
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )
            return SimpleNamespace(
                logits=logits, hidden_states=(hidden,), loss=loss
            )

        def generate(self, input_ids=None, inputs_embeds=None,
                     attention_mask=None, max_new_tokens=8, **kwargs):
            batch = inputs_embeds.size(0)
            return torch.randint(
                0, self.embed.num_embeddings, (batch, max_new_tokens),
                device=inputs_embeds.device,
            )

    torch.manual_seed(42)
    batch_size, text_len, d_vl = 4, 12, 32
    image_pad_id, prefix_id, vocab = 5, 1, 128

    sgin = _DummySGIN()
    vlm = _DummyVLM(d_vl=d_vl)
    framework = SketchFusionFramework(
        sgin, vlm,
        d_sgin=64, d_vl=d_vl,
        num_attrs=5, num_thresholds=4,
        num_score_tokens=3,
        num_tags=4,
        tag_hidden_dim=8,
        merge_size=2,
        router_hidden=16,
        desc_hidden=16,
        contrastive_dim=8,
        total_min=60.0,
        total_range=40.0,
        image_pad_token_id=image_pad_id,
        prefix_token_id=prefix_id,
    )
    framework.set_tag_vocab(
        ["tag_a", "tag_b", "tag_c", "tag_d"],
        pos_weights=[1.0, 2.0, 3.0, 4.0],
    )

    input_ids = torch.randint(10, vocab, (batch_size, text_len))
    input_ids[:, 3:5] = image_pad_id          # 每样本 2 个 image_pad
    attention_mask = torch.ones(batch_size, text_len, dtype=torch.long)
    labels = torch.full((batch_size, text_len), -100, dtype=torch.long)
    labels[:, -3:] = torch.randint(10, vocab, (batch_size, 3))

    scores = torch.zeros(batch_size, 7)
    scores[:, 0] = torch.rand(batch_size) * 40.0 + 60.0
    scores[:, 1:6] = torch.randint(1, 6, (batch_size, 5)).float()
    scores[:, 6] = torch.randint(0, 2, (batch_size,)).float()

    vision_embeds = [torch.randn(2, d_vl) for _ in range(batch_size)]
    vision_grid = torch.tensor([[1, 2, 4]] * batch_size)

    lang_ids = torch.randint(10, vocab, (batch_size, 6))
    lang_mask = torch.ones(batch_size, 6, dtype=torch.long)

    batch = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "sgin_images": torch.randn(batch_size, 1, 32, 32),
        "scores": scores,
        "vision_embeds": vision_embeds,
        "vision_grid_thw": vision_grid,
        "lang_ids": lang_ids,
        "lang_mask": lang_mask,
        "tag_names": ["tag_a", "tag_b", "tag_c", "tag_d"],
        "group_ids": torch.tensor([0, 0, 1, 1]),
    }

    outputs = framework(batch, compute_generation=True)
    outputs["loss"].backward()

    checks = []
    checks.append(("loss finite", torch.isfinite(outputs["loss"]).item()))
    checks.append(("pred_attr [B,5]",
                   tuple(outputs["pred_attr"].shape) == (batch_size, 5)))
    checks.append(("pred_total [B]",
                   tuple(outputs["pred_total"].shape) == (batch_size,)))
    checks.append(("soft prompt grad",
                   framework.soft_prompt.score_mlp[0].weight.grad is not None))
    checks.append(("router residual grad",
                   framework.score_router.residual[-1].weight.grad is not None))
    checks.append(("qwen heads grad",
                   framework.qwen_heads.trunk[0].weight.grad is not None))
    checks.append(("aligner grad",
                   framework.aligner.vl_proj[0].weight.grad is not None))
    checks.append(("mil lang query grad",
                   framework.mil.lang_encoder.proj_in.weight.grad is not None))
    checks.append(("sgin backbone grad",
                   sgin.fusion_fc.weight.grad is not None))
    checks.append(("mil heatmap [1,1,1,2]",
                   bool(outputs["mil_heatmaps"])
                   and tuple(outputs["mil_heatmaps"][0].shape) == (1, 1, 1, 2)))

    framework.eval()
    with torch.no_grad():
        eval_out = framework(batch, compute_generation=False)
    checks.append(("eval path finite",
                   torch.isfinite(eval_out["loss"]).item()))
    checks.append(("mlp no param name reused",
                   "loss_mlp" not in batch))

    print("\n=== fusion_framework CPU smoke test ===")
    failed = 0
    for name, passed in checks:
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}")
        failed += 0 if passed else 1
    if failed:
        print(f"SMOKE TEST FAILED ({failed} 项)")
        raise SystemExit(1)
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    _build_dummy_smoke_test()
