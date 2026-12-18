"""
稠密 Patch MIL Two-Pass Collaborative Framework。

逻辑闭环：
1. Pass 1 提供冻结的全图视觉文字摘要；
2. 冻结 SGIN F4 的完整 7×7 网格被保留为 49 个局部视觉实例；
3. 当前 Tag 查询直接从 49 个 Patch 与 SGIN 语义图节点中选择证据；
4. 每张图的所有 Tag 表征先聚合，再计算一次属性分和总分监督。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn

try:
    from .research_modules import SetTransformerTagAggregator
    from .third_party.set_transformer import SAB
except ImportError:
    from research_modules import SetTransformerTagAggregator
    from third_party.set_transformer import SAB


TextBatch = Union[str, Sequence[str]]
Pass1TextGenerator = Callable[[Tensor], TextBatch]
Pass1InputBuilder = Callable[[Tensor], Mapping[str, Any]]
Pass2TextBatchBuilder = Callable[
    [Sequence[str], Sequence[str], Optional[Sequence[str]]],
    Mapping[str, Tensor],
]
TextDecoder = Callable[[Tensor], Sequence[str]]


def _validate_rank(name: str, tensor: Tensor, expected_rank: int) -> None:
    """在进入矩阵运算前提供清晰的张量形状错误。"""
    if tensor.ndim != expected_rank:
        raise ValueError(
            f"{name} 必须是 {expected_rank} 维 Tensor，实际 shape 为 {tuple(tensor.shape)}"
        )


def _masked_mean(sequence: Tensor, attention_mask: Optional[Tensor]) -> Tensor:
    """沿序列维做带 mask 的平均池化。"""
    _validate_rank("sequence", sequence, 3)
    if attention_mask is None:
        return sequence.mean(dim=1)  # [B, L, D] -> [B, D]
    _validate_rank("attention_mask", attention_mask, 2)
    if attention_mask.shape != sequence.shape[:2]:
        raise ValueError(
            "attention_mask 必须与 sequence 的前两维对齐，"
            f"实际为 {tuple(attention_mask.shape)} 和 {tuple(sequence.shape[:2])}"
        )
    mask = attention_mask.to(device=sequence.device, dtype=sequence.dtype)  # [B, L]
    weighted_sum = (sequence * mask.unsqueeze(-1)).sum(dim=1)  # [B, L, D] -> [B, D]
    valid_count = mask.sum(dim=1, keepdim=True).clamp_min(1.0)  # [B, 1]
    return weighted_sum / valid_count  # [B, D]


def _as_text_batch(text: TextBatch, batch_size: int, name: str) -> List[str]:
    """将单条文本或文本序列规范为 batch 大小一致的列表。"""
    if isinstance(text, str):
        return [text] * batch_size
    result = list(text)
    if len(result) != batch_size:
        raise ValueError(
            f"{name} 的条数必须等于 batch_size={batch_size}，实际为 {len(result)}"
        )
    if not all(isinstance(item, str) for item in result):
        raise TypeError(f"{name} 中的每一项都必须是 str")
    return result


class LanguageConditionedMILPooling(nn.Module):
    """
    通用语言条件化实例池化。

    ``instances`` 可以是 SGIN 语义图节点，也可以是 F4 的 49 个稠密空间 Patch。
    当前 Tag 查询作为 Query，实例作为 Key / Value，因此输出是与该 Tag 有关的
    证据向量，而不是仅仅对全局节点求平均。
    """

    def __init__(
        self,
        d_instance: int,
        d_query: int,
        attention_dim: Optional[int] = None,
        output_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_instance <= 0 or d_query <= 0:
            raise ValueError("d_instance 与 d_query 必须为正整数")
        self.d_instance = d_instance
        self.d_query = d_query
        self.attention_dim = attention_dim or d_instance
        if self.attention_dim <= 0:
            raise ValueError("attention_dim 必须为正整数")

        self.query_proj = nn.Linear(d_query, self.attention_dim, bias=False)
        self.key_proj = nn.Linear(d_instance, self.attention_dim, bias=False)
        self.value_proj = nn.Linear(d_instance, d_instance, bias=False)
        self.output_norm = nn.LayerNorm(d_instance)
        self.output_dropout = nn.Dropout(output_dropout)
        self.scale = self.attention_dim ** -0.5

    def forward(
        self,
        instances: Tensor,
        text_embeds: Tensor,
        text_attention_mask: Optional[Tensor] = None,
        instance_mask: Optional[Tensor] = None,
        return_attention: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        """
        Args:
            instances: [B, N, D_instance]。
            text_embeds: [B, L, D_query]，当前 Tag 的语言查询。
            text_attention_mask: [B, L]。
            instance_mask: [B, N]，True 表示有效实例。

        Returns:
            pooled: [B, D_instance]；可选 attention: [B, L, N]。
        """
        _validate_rank("instances", instances, 3)
        _validate_rank("text_embeds", text_embeds, 3)
        batch_size, num_instances, instance_dim = instances.shape
        text_batch_size, text_length, query_dim = text_embeds.shape
        if batch_size != text_batch_size:
            raise ValueError("instances 与 text_embeds 的 batch_size 必须一致")
        if instance_dim != self.d_instance or query_dim != self.d_query:
            raise ValueError(
                "实例或查询维度与初始化配置不一致："
                f"实例 {instance_dim}/{self.d_instance}，查询 {query_dim}/{self.d_query}"
            )
        if num_instances == 0 or text_length == 0:
            raise ValueError("实例数与文本 token 数都必须大于 0")

        query = self.query_proj(text_embeds)  # [B, L, D_query] -> [B, L, D_attn]
        key = self.key_proj(instances)  # [B, N, D_instance] -> [B, N, D_attn]
        value = self.value_proj(instances)  # [B, N, D_instance] -> [B, N, D_instance]
        logits = torch.matmul(query, key.transpose(-2, -1)) * self.scale  # [B, L, N]

        if instance_mask is None:
            valid_instances = torch.ones(
                batch_size,
                num_instances,
                dtype=torch.bool,
                device=instances.device,
            )  # [B, N]
        else:
            _validate_rank("instance_mask", instance_mask, 2)
            if instance_mask.shape != (batch_size, num_instances):
                raise ValueError(
                    "instance_mask 的 shape 必须为 [B, N]，"
                    f"实际为 {tuple(instance_mask.shape)}"
                )
            valid_instances = instance_mask.to(device=instances.device, dtype=torch.bool)

        # 通用实例池化支持空 mask；空实例分支显式输出零证据而不是产生 NaN。
        has_instance = valid_instances.any(dim=1)  # [B]
        safe_mask = valid_instances.clone()
        safe_mask[~has_instance, 0] = True
        logits = logits.masked_fill(
            ~safe_mask.unsqueeze(1),
            torch.finfo(logits.dtype).min,
        )  # [B, L, N]
        attention = F.softmax(logits, dim=-1)  # [B, L, N]
        attention = attention * valid_instances.unsqueeze(1).to(attention.dtype)
        attended = torch.matmul(attention, value)  # [B, L, N] @ [B, N, D] -> [B, L, D]
        pooled = _masked_mean(attended, text_attention_mask)  # [B, L, D] -> [B, D]
        pooled = self.output_dropout(self.output_norm(pooled))  # [B, D]
        pooled = pooled * has_instance.unsqueeze(-1).to(pooled.dtype)  # [B, D]

        if return_attention:
            return pooled, attention
        return pooled


@dataclass
class DensePatchRoutingOutput:
    """Tag 条件化稠密 Patch / 图节点路由的可诊断输出。"""

    graph_evidence: Tensor
    patch_evidence: Tensor
    fused_evidence: Tensor
    patch_gate: Tensor
    graph_attention: Tensor
    patch_attention: Tensor


class DensePatchGraphEvidenceRouter(nn.Module):
    """
    在完整 F4 空间网格而非 Pass 1 生成框上选择 Tag 证据。

    7×7 F4 的 49 个空间位置都作为 MIL 实例。当前 Tag Query 直接决定应关注顶部、
    面部、留白或纹理等哪些 patch，避免未监督候选框覆盖整图后退化为全局特征。
    """

    def __init__(
        self,
        d_sgin: int,
        d_vl: int,
        attention_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.graph_pool = LanguageConditionedMILPooling(
            d_instance=d_sgin,
            d_query=d_vl,
            attention_dim=attention_dim,
        )
        self.patch_pool = LanguageConditionedMILPooling(
            d_instance=d_sgin,
            d_query=d_vl,
            attention_dim=attention_dim,
        )
        self.gate = nn.Sequential(
            nn.LayerNorm(2 * d_sgin + 5),
            nn.Linear(2 * d_sgin + 5, d_sgin),
            nn.GELU(),
            nn.Linear(d_sgin, 1),
        )

    def forward(
        self,
        graph_nodes: Tensor,
        patch_features: Tensor,
        query_embeds: Tensor,
        sgin_scores: Tensor,
        query_attention_mask: Optional[Tensor],
    ) -> DensePatchRoutingOutput:
        """
        Args:
            graph_nodes: [B, 6, D_sgin]。
            patch_features: [B, 49, D_sgin]，完整 F4 网格的空间实例。
            query_embeds: [B, L_query, D_vl]。
            sgin_scores: [B, 5]。
        """
        _validate_rank("patch_features", patch_features, 3)
        if patch_features.shape[1] != 49:
            raise ValueError(
                "Dense Patch MIL 需要 F4 的 7×7=49 个空间实例，"
                f"实际为 {patch_features.shape[1]}"
            )
        if patch_features.shape[0] != graph_nodes.shape[0]:
            raise ValueError("patch_features 与 graph_nodes 的 batch_size 必须一致")
        if sgin_scores.shape != (graph_nodes.shape[0], 5):
            raise ValueError("sgin_scores 必须为 [B, 5]")

        graph_evidence, graph_attention = self.graph_pool(
            instances=graph_nodes,
            text_embeds=query_embeds,
            text_attention_mask=query_attention_mask,
            return_attention=True,
        )
        patch_evidence, patch_attention = self.patch_pool(
            instances=patch_features,
            text_embeds=query_embeds,
            text_attention_mask=query_attention_mask,
            return_attention=True,
        )
        gate_input = torch.cat(
            [
                graph_evidence,
                patch_evidence,
                sgin_scores.to(patch_evidence.dtype),
            ],
            dim=-1,
        )  # [B, 2*D_sgin+5]
        patch_gate = torch.sigmoid(self.gate(gate_input))  # [B, 1]
        fused_evidence = (
            patch_gate * patch_evidence
            + (1.0 - patch_gate) * graph_evidence
        )  # [B, D_sgin]
        return DensePatchRoutingOutput(
            graph_evidence=graph_evidence,
            patch_evidence=patch_evidence,
            fused_evidence=fused_evidence,
            patch_gate=patch_gate,
            graph_attention=graph_attention,
            patch_attention=patch_attention,
        )


class SGINSoftPromptAdapter(nn.Module):
    """将融合证据和 SGIN 属性先验映射为 Qwen 隐空间的软提示 Token。"""

    def __init__(
        self,
        d_sgin: int,
        d_vl: int,
        num_prefix_tokens: int,
        num_attributes: int = 5,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if min(d_sgin, d_vl, num_prefix_tokens, num_attributes) <= 0:
            raise ValueError("所有 Soft Prompt 维度参数必须为正整数")
        hidden_dim = hidden_dim or max(d_sgin, d_vl)
        self.d_sgin = d_sgin
        self.d_vl = d_vl
        self.num_prefix_tokens = num_prefix_tokens
        self.num_attributes = num_attributes
        self.input_norm = nn.LayerNorm(d_sgin + num_attributes)
        self.fc1 = nn.Linear(d_sgin + num_attributes, hidden_dim)
        self.hidden_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, num_prefix_tokens * d_vl)
        self.token_norm = nn.LayerNorm(d_vl)

    def forward(self, fused_evidence: Tensor, sgin_scores: Tensor, *, graph_nodes=None, patch_features=None) -> Tensor:
        """[B, D_sgin] 与 [B, 5] -> [B, L_soft, D_vl]。"""
        _validate_rank("fused_evidence", fused_evidence, 2)
        _validate_rank("sgin_scores", sgin_scores, 2)
        if fused_evidence.shape[1] != self.d_sgin:
            raise ValueError("fused_evidence 维度与 d_sgin 不一致")
        if sgin_scores.shape != (fused_evidence.shape[0], self.num_attributes):
            raise ValueError("sgin_scores 必须为 [B, num_attributes]")
        fused = torch.cat([fused_evidence, sgin_scores], dim=-1)  # [B, D+5]
        hidden = self.fc1(self.input_norm(fused))  # [B, D+5] -> [B, H]
        hidden = self.hidden_norm(F.gelu(hidden))  # [B, H]
        tokens = self.fc2(self.dropout(hidden))  # [B, H] -> [B, L_soft*D_vl]
        tokens = tokens.view(
            fused_evidence.shape[0],
            self.num_prefix_tokens,
            self.d_vl,
        )  # [B, L_soft*D_vl] -> [B, L_soft, D_vl]
        return self.token_norm(tokens)  # [B, L_soft, D_vl]


class TagSetAggregator(nn.Module):
    """将同一图片全部 Tag 表征聚合为一个图片级评分表征。"""

    def __init__(self, d_vl: int) -> None:
        super().__init__()
        self.attention = nn.Sequential(
            nn.LayerNorm(d_vl),
            nn.Linear(d_vl, d_vl),
            nn.GELU(),
            nn.Linear(d_vl, 1),
        )
        self.output_norm = nn.LayerNorm(d_vl)

    def forward(
        self,
        tag_features: Tensor,
        image_indices: Tensor,
        num_images: int,
    ) -> Tuple[Tensor, Tensor]:
        """
        Args:
            tag_features: [T, D_vl]。
            image_indices: [T]，每个 Tag 所属的图片索引。
            num_images: 图片数 B。

        Returns:
            image_features: [B, D_vl]。
            attention_weights: [T]。
        """
        _validate_rank("tag_features", tag_features, 2)
        _validate_rank("image_indices", image_indices, 1)
        if image_indices.numel() != tag_features.shape[0]:
            raise ValueError("image_indices 长度必须与 Tag 特征数一致")
        if num_images <= 0:
            raise ValueError("num_images 必须为正整数")

        image_indices = image_indices.to(device=tag_features.device, dtype=torch.long)
        pooled_features = []
        all_weights = torch.zeros(
            tag_features.shape[0],
            dtype=tag_features.dtype,
            device=tag_features.device,
        )
        for image_index in range(num_images):
            positions = torch.nonzero(image_indices == image_index, as_tuple=False).flatten()
            if positions.numel() == 0:
                raise ValueError(f"图片索引 {image_index} 没有任何 Tag 特征")
            features = tag_features.index_select(0, positions)  # [T_i, D]
            logits = self.attention(features).squeeze(-1)  # [T_i]
            weights = F.softmax(logits, dim=0)  # [T_i]
            pooled = torch.sum(weights.unsqueeze(-1) * features, dim=0)  # [D]
            pooled_features.append(pooled)
            all_weights.index_copy_(0, positions, weights)
        image_features = self.output_norm(torch.stack(pooled_features, dim=0))  # [B, D]
        return image_features, all_weights


class JointAttributeTextConsistencyLoss(nn.Module):
    """
    训练目标拆为 Tag 级语言/缺陷损失与图片级评分损失。

    旧设计将可训练的 SGIN score embedding 用作余弦目标，容易让两端同时移动而规避
    约束。这里直接比较预测分数与冻结 SGIN 分数的 profile，教师侧始终 detach。
    """

    def __init__(
        self,
        lambda_score: float,
        lambda_total: float,
        lambda_tag: float,
        lambda_kd: float,
        lambda_align: float,
        lambda_text: float = 1.0,
        lambda_semantic_tag: float = 0.0,
    ) -> None:
        super().__init__()
        if any(value < 0.0 for value in (lambda_score, lambda_total, lambda_tag, lambda_kd, lambda_align)):
            raise ValueError("所有损失权重必须非负")
        self.lambda_score = lambda_score
        self.lambda_total = lambda_total
        self.lambda_tag = lambda_tag
        self.lambda_kd = lambda_kd
        self.lambda_align = lambda_align
        if not math.isfinite(lambda_text) or lambda_text < 0:
            raise ValueError("lambda_text 必须是有限的非负数")
        self.lambda_text = float(lambda_text)
        if not math.isfinite(lambda_semantic_tag) or lambda_semantic_tag < 0:
            raise ValueError('lambda_semantic_tag 必须为有限非负数')
        self.lambda_semantic_tag = float(lambda_semantic_tag)

    def tag_objective(
        self,
        text_loss: Optional[Tensor],
        tag_logits: Tensor,
        has_defect: Optional[Tensor],
        tag_pos_weight: Optional[Tensor],
        semantic_tag_logits: Optional[Tensor] = None,
    ) -> Tuple[Optional[Tensor], Dict[str, Tensor]]:
        """计算一个 Tag 微批次的语言生成与缺陷分类目标。"""
        components: Dict[str, Tensor] = {}
        loss: Optional[Tensor] = None
        if text_loss is not None:
            language_loss = text_loss.mean()
            loss = self.lambda_text * language_loss
            components["loss_text"] = language_loss.detach()
            components["loss_text_weighted"] = loss.detach()
        if has_defect is not None:
            target = has_defect.to(device=tag_logits.device, dtype=tag_logits.dtype).reshape(-1)
            if target.numel() != tag_logits.numel():
                raise ValueError("has_defect 与 tag_logits 的元素数必须一致")
            pos_weight = None
            if tag_pos_weight is not None:
                pos_weight = tag_pos_weight.to(
                    device=tag_logits.device,
                    dtype=tag_logits.dtype,
                ).reshape(-1)
                if pos_weight.numel() != tag_logits.numel() or (pos_weight <= 0).any():
                    raise ValueError("tag_pos_weight 必须与 tag_logits 对齐且全部大于 0")
            tag_loss = F.binary_cross_entropy_with_logits(
                tag_logits,
                target,
                pos_weight=pos_weight,
            )
            weighted_tag_loss = self.lambda_tag * tag_loss
            loss = weighted_tag_loss if loss is None else loss + weighted_tag_loss
            components["loss_tag_bce"] = tag_loss.detach()
            components['loss_tag_bce_weighted'] = weighted_tag_loss.detach()
            if self.lambda_semantic_tag:
                if semantic_tag_logits is None or semantic_tag_logits.shape != tag_logits.shape:
                    raise ValueError('语义监督要求与视觉分类对齐的Qwen反馈分类logits')
                semantic_loss = F.binary_cross_entropy_with_logits(
                    semantic_tag_logits.float(), target.float(),
                    pos_weight=None if pos_weight is None else pos_weight.float())
                weighted_semantic = self.lambda_semantic_tag * semantic_loss
                loss = loss + weighted_semantic
                components['loss_semantic_tag_bce'] = semantic_loss.detach()
                components['loss_semantic_tag_bce_weighted'] = weighted_semantic.detach()
        if loss is not None:
            components["loss_tag_total"] = loss.detach()
        return loss, components

    def image_objective(
        self,
        pred_scores: Tensor,
        gt_scores: Tensor,
        pred_total: Tensor,
        gt_total: Tensor,
        teacher_scores: Tensor,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """在图片聚合之后只计算一次五属性分和总分监督。"""
        if pred_scores.shape != gt_scores.shape or pred_scores.ndim != 2:
            raise ValueError("pred_scores 与 gt_scores 必须是相同的 [B, 5]")
        if pred_scores.shape[1] != 5:
            raise ValueError("图片级属性分必须有 5 个维度")
        pred_total = pred_total.reshape(-1)
        gt_total = gt_total.to(device=pred_total.device, dtype=pred_total.dtype).reshape(-1)
        if pred_total.shape != gt_total.shape:
            raise ValueError("pred_total 与 gt_total 必须均为 [B]")
        teacher_scores = teacher_scores.to(
            device=pred_scores.device,
            dtype=pred_scores.dtype,
        ).detach()
        if teacher_scores.shape != pred_scores.shape:
            raise ValueError("teacher_scores 必须与 pred_scores 同形状")

        score_mse = F.mse_loss(pred_scores, gt_scores)
        total_huber = F.smooth_l1_loss(pred_total, gt_total)
        teacher_kd = F.smooth_l1_loss(pred_scores, teacher_scores)

        student_profile = F.normalize(
            pred_scores - pred_scores.mean(dim=-1, keepdim=True),
            dim=-1,
        )
        teacher_profile = F.normalize(
            teacher_scores - teacher_scores.mean(dim=-1, keepdim=True),
            dim=-1,
        )
        profile_losses = 1.0 - F.cosine_similarity(
            student_profile,
            teacher_profile,
            dim=-1,
        )
        valid_profiles = (teacher_scores.std(dim=-1) > 1e-6).to(profile_losses.dtype)
        profile_align = (profile_losses * valid_profiles).sum() / valid_profiles.sum().clamp_min(1)
        total_loss = (
            self.lambda_score * score_mse
            + self.lambda_total * total_huber
            + self.lambda_kd * teacher_kd
            + self.lambda_align * profile_align
        )
        return total_loss, {
            "loss_score_mse": score_mse.detach(),
            "loss_total_score": total_huber.detach(),
            "loss_teacher_kd": teacher_kd.detach(),
            "loss_score_profile_align": profile_align.detach(),
            "loss_image_total": total_loss.detach(),
        }


@dataclass
class GroundedTwoPassOutput:
    """单个 Tag 微批次的前向输出。"""

    pass1_text: List[str]
    tag_query: List[str]
    graph_evidence: Tensor
    patch_evidence: Tensor
    fused_evidence: Tensor
    patch_gate: Tensor
    graph_attention: Tensor
    patch_attention: Tensor
    soft_prompt_tokens: Tensor
    input_embeds: Tensor
    attention_mask: Tensor
    tag_feature: Tensor
    tag_logits: Tensor
    text_loss: Optional[Tensor]
    loss: Optional[Tensor]
    loss_components: Dict[str, Tensor]
    generated_ids: Optional[Tensor]
    generated_text: Optional[List[str]]
    semantic_tag_logits: Optional[Tensor] = None


class GroundedTwoPassCollaborativeFramework(nn.Module):
    """具备稠密空间 Patch 证据与图片级 Tag 聚合评分的主模型。"""

    def __init__(
        self,
        vlm_model: nn.Module,
        tokenizer: Callable[..., Mapping[str, Any]],
        d_sgin: int,
        d_vl: int,
        num_prefix_tokens: int,
        d_f4: int = 2048,
        num_attributes: int = 5,
        mil_attention_dim: Optional[int] = None,
        adapter_hidden_dim: Optional[int] = None,
        lambda_score: float = 1.5,
        lambda_total: float = 0.5,
        lambda_tag: float = 0.3,
        lambda_kd: float = 0.2,
        lambda_align: float = 0.1,
        lambda_text: float = 1.0,
        patch_context: str = "set_transformer",
        tag_aggregator: str = "set_transformer",
        set_hidden_dim: int = 256,
        set_num_heads: int = 4,
        set_num_inds: int = 16,
        pass1_text_generator: Optional[Pass1TextGenerator] = None,
        pass1_input_builder: Optional[Pass1InputBuilder] = None,
        pass2_text_batch_builder: Optional[Pass2TextBatchBuilder] = None,
        text_decoder: Optional[TextDecoder] = None,
        lambda_semantic_tag: float = 0.0,
        semantic_defect_seed: int = 42,
    ) -> None:
        super().__init__()
        if not hasattr(vlm_model, "get_input_embeddings"):
            raise ValueError("vlm_model 必须实现 get_input_embeddings()")
        if min(d_sgin, d_vl, d_f4, num_prefix_tokens, num_attributes) <= 0:
            raise ValueError("模型维度参数必须为正整数")
        if num_attributes != 5:
            raise ValueError("当前 SGIN 教师固定输出 5 个属性分")

        self.vlm_model = vlm_model
        self.tokenizer = tokenizer
        self.d_sgin = d_sgin
        self.d_vl = d_vl
        self.d_f4 = d_f4
        self.num_prefix_tokens = num_prefix_tokens
        self.pass1_text_generator = pass1_text_generator
        self.pass1_input_builder = pass1_input_builder
        self.pass2_text_batch_builder = pass2_text_batch_builder
        self.text_decoder = text_decoder
        if patch_context not in {"set_transformer", "none"}:
            raise ValueError("patch_context must be set_transformer or none")
        if tag_aggregator not in {"set_transformer", "attention"}:
            raise ValueError("tag_aggregator must be set_transformer or attention")
        if set_num_heads <= 0 or (patch_context == "set_transformer" and d_sgin % set_num_heads):
            raise ValueError("d_sgin must be divisible by set_num_heads")
        self.architecture = "grounded_two_pass_v3"
        self.tag_aggregator_mode = tag_aggregator

        self.patch_projector = nn.Sequential(
            nn.LayerNorm(d_f4),
            nn.Linear(d_f4, d_sgin),
            nn.GELU(),
            nn.LayerNorm(d_sgin),
        )
        self.patch_position_embeddings = nn.Parameter(
            torch.empty(1, 49, d_sgin)
        )
        nn.init.normal_(self.patch_position_embeddings, mean=0.0, std=0.02)
        self.patch_context = (
            nn.Sequential(SAB(d_sgin, d_sgin, set_num_heads, ln=True),
                          SAB(d_sgin, d_sgin, set_num_heads, ln=True))
            if patch_context == "set_transformer" else nn.Identity()
        )
        self.evidence_router = DensePatchGraphEvidenceRouter(
            d_sgin=d_sgin,
            d_vl=d_vl,
            attention_dim=mil_attention_dim,
        )
        self.soft_prompt_adapter = SGINSoftPromptAdapter(
            d_sgin=d_sgin,
            d_vl=d_vl,
            num_prefix_tokens=num_prefix_tokens,
            num_attributes=num_attributes,
            hidden_dim=adapter_hidden_dim,
        )
        self.tag_set_aggregator = (
            SetTransformerTagAggregator(d_vl, set_hidden_dim, set_num_heads, set_num_inds)
            if tag_aggregator == "set_transformer" else TagSetAggregator(d_vl=d_vl)
        )
        self.score_head = nn.Sequential(nn.LayerNorm(d_vl), nn.Linear(d_vl, 5))
        self.total_score_head = nn.Sequential(nn.LayerNorm(d_vl), nn.Linear(d_vl, 1))
        self.tag_defect_head = nn.Sequential(nn.LayerNorm(d_sgin), nn.Linear(d_sgin, 1))
        self.loss_module = JointAttributeTextConsistencyLoss(
            lambda_score=lambda_score,
            lambda_total=lambda_total,
            lambda_tag=lambda_tag,
            lambda_kd=lambda_kd,
            lambda_align=lambda_align,
            lambda_text=lambda_text,
            lambda_semantic_tag=lambda_semantic_tag,
        )
        self.semantic_defect_head = None
        if lambda_semantic_tag > 0:
            from semantic_defect import make_semantic_defect_head
            self.semantic_defect_head = make_semantic_defect_head(d_vl, semantic_defect_seed)

    def _tokenize_texts(self, texts: Sequence[str], device: torch.device) -> Dict[str, Tensor]:
        """将文本列表编码为模型输入 token。"""
        tokenized = self.tokenizer(list(texts), padding=True, return_tensors="pt")
        if "input_ids" not in tokenized:
            raise ValueError("tokenizer 输出必须包含 input_ids")
        input_ids = tokenized["input_ids"].to(device=device, dtype=torch.long)
        attention_mask = tokenized.get("attention_mask")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        else:
            attention_mask = attention_mask.to(device=device)
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def _decode_ids(self, token_ids: Tensor) -> List[str]:
        """使用显式 decoder 或 tokenizer 的 batch_decode 解码。"""
        if self.text_decoder is not None:
            return list(self.text_decoder(token_ids))
        if hasattr(self.tokenizer, "batch_decode"):
            return list(self.tokenizer.batch_decode(token_ids, skip_special_tokens=True))
        raise RuntimeError("缺少文本 decoder；请传入 text_decoder 或带 batch_decode 的 tokenizer")

    def _generate(self, **generation_inputs: Any) -> Tensor:
        """生成阶段临时关闭 VLM dropout，随后恢复原训练状态。"""
        was_training = self.vlm_model.training
        self.vlm_model.eval()
        try:
            with torch.no_grad():
                return self.vlm_model.generate(**generation_inputs)
        finally:
            if was_training:
                self.vlm_model.train()

    def forward_pass1(
        self,
        image: Tensor,
        generation_kwargs: Optional[Mapping[str, Any]] = None,
    ) -> List[str]:
        """在线模式下由原图生成 Pass 1 文本；离线训练直接传入缓存文本。"""
        _validate_rank("image", image, 4)
        batch_size = image.shape[0]
        if self.pass1_text_generator is not None:
            return _as_text_batch(
                self.pass1_text_generator(image),
                batch_size,
                "pass1_text_generator 输出",
            )
        if self.pass1_input_builder is None:
            raise RuntimeError(
                "未配置在线 Pass 1 生成器；离线训练请直接调用 forward_pass2(T1_text=...)"
            )
        inputs = dict(self.pass1_input_builder(image))
        inputs.update(dict(generation_kwargs or {}))
        return self._decode_ids(self._generate(**inputs))

    def _build_pass2_text_batch(
        self,
        pass1_text: Sequence[str],
        prompts: Sequence[str],
        target_text: Optional[Sequence[str]],
        device: torch.device,
    ) -> Tuple[Dict[str, Tensor], List[str]]:
        """构造 Qwen Pass 2 文本 token 与无泄漏 labels。"""
        composed_prompts = [
            "初步视觉候选证据（Pass 1）：\n"
            f"{evidence}\n\n"
            "当前 Tag 诊断任务（Pass 2）：\n"
            f"{prompt}"
            for evidence, prompt in zip(pass1_text, prompts)
        ]
        if self.pass2_text_batch_builder is None:
            if target_text is not None:
                raise ValueError(
                    "有 target_text 的训练必须提供 pass2_text_batch_builder 来构造 Qwen labels"
                )
            return self._tokenize_texts(composed_prompts, device), composed_prompts

        built = dict(self.pass2_text_batch_builder(pass1_text, prompts, target_text))
        if "input_ids" not in built:
            raise ValueError("pass2_text_batch_builder 输出必须包含 input_ids")
        if "attention_mask" not in built:
            built["attention_mask"] = torch.ones_like(built["input_ids"])
        prepared: Dict[str, Tensor] = {}
        for key in ("input_ids", "attention_mask", "labels", "score_attention_mask"):
            value = built.get(key)
            if value is not None:
                if not torch.is_tensor(value):
                    raise TypeError(f"builder 输出 {key} 必须是 Tensor")
                prepared[key] = value.to(device=device)

        _validate_rank("builder input_ids", prepared["input_ids"], 2)
        _validate_rank("builder attention_mask", prepared["attention_mask"], 2)
        shape = prepared["input_ids"].shape
        if prepared["attention_mask"].shape != shape or shape[0] != len(pass1_text):
            raise ValueError("builder 的 batch 或 attention_mask 形状不正确")
        for key in ("labels", "score_attention_mask"):
            if key in prepared:
                _validate_rank(f"builder {key}", prepared[key], 2)
                if prepared[key].shape != shape:
                    raise ValueError(f"builder 的 {key} 必须与 input_ids 同形状")
        if target_text is not None and "labels" not in prepared:
            raise ValueError("训练 target_text 非空时 builder 必须返回 labels")
        return prepared, composed_prompts

    def _virtual_prefix_token_id(self) -> int:
        """为软提示位置计算提供长度对齐的虚拟 token id。"""
        for attribute in ("pad_token_id", "eos_token_id", "bos_token_id"):
            token_id = getattr(self.tokenizer, attribute, None)
            if isinstance(token_id, (tuple, list)):
                token_id = token_id[0] if token_id else None
            if token_id is not None:
                return int(token_id)
        return 0

    def _build_pass2_embeddings(
        self,
        pass1_text: Sequence[str],
        prompts: Sequence[str],
        soft_prompt_tokens: Tensor,
        target_text: Optional[Sequence[str]],
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]:
        """拼接 [P_soft; Text Embeddings]，并保留无泄漏评分 mask。"""
        batch_size, prefix_length, hidden_size = soft_prompt_tokens.shape
        if prefix_length != self.num_prefix_tokens or hidden_size != self.d_vl:
            raise ValueError("soft_prompt_tokens 的形状与框架配置不一致")
        text_batch, _ = self._build_pass2_text_batch(
            pass1_text=pass1_text,
            prompts=prompts,
            target_text=target_text,
            device=soft_prompt_tokens.device,
        )
        input_ids = text_batch["input_ids"].long()  # [B, L_text]
        text_attention = text_batch["attention_mask"]  # [B, L_text]
        text_labels = text_batch.get("labels")
        if text_labels is not None:
            text_labels = text_labels.long()

        score_mask = text_batch.get("score_attention_mask")
        if score_mask is None:
            score_mask = (
                text_attention
                if text_labels is None
                else ((text_labels == -100) & text_attention.bool()).to(text_attention.dtype)
            )
        if not score_mask.bool().any(dim=1).all():
            raise ValueError("每个样本至少要有一个不读取答案 token 的评分位置")

        text_embeds = self.vlm_model.get_input_embeddings()(input_ids)  # [B, L_text, D_vl]
        if text_embeds.shape[-1] != self.d_vl:
            raise ValueError("VLM embedding 维度与 d_vl 不一致")
        soft_prompt_tokens = soft_prompt_tokens.to(dtype=text_embeds.dtype)
        input_embeds = torch.cat([soft_prompt_tokens, text_embeds], dim=1)
        # [B, L_soft, D] + [B, L_text, D] -> [B, L_soft+L_text, D]

        virtual_ids = torch.full(
            (batch_size, self.num_prefix_tokens),
            self._virtual_prefix_token_id(),
            dtype=input_ids.dtype,
            device=input_ids.device,
        )  # [B, L_soft]
        full_input_ids = torch.cat([virtual_ids, input_ids], dim=1)  # [B, L_total]
        prefix_mask = torch.ones(
            batch_size,
            self.num_prefix_tokens,
            dtype=text_attention.dtype,
            device=text_attention.device,
        )
        full_attention = torch.cat([prefix_mask, text_attention], dim=1)  # [B, L_total]
        return input_embeds, full_input_ids, full_attention, score_mask, text_labels

    @staticmethod
    def _last_hidden_state(model_outputs: Any) -> Tensor:
        """兼容 Hugging Face ModelOutput 与 Dummy VLM。"""
        hidden_states = getattr(model_outputs, "hidden_states", None)
        if hidden_states is not None:
            return hidden_states[-1]
        last_hidden_state = getattr(model_outputs, "last_hidden_state", None)
        if last_hidden_state is not None:
            return last_hidden_state
        raise RuntimeError("VLM 输出中没有 hidden_states 或 last_hidden_state")

    def forward_pass2(
        self,
        T1_text: TextBatch,
        tag_query: TextBatch,
        sgin_f4: Tensor,
        graph_nodes: Tensor,
        sgin_scores: Tensor,
        secondary_prompt: TextBatch,
        target_text: Optional[TextBatch] = None,
        has_defect: Optional[Tensor] = None,
        tag_pos_weight: Optional[Tensor] = None,
        generate_text: bool = False,
        max_new_tokens: int = 128,
        generation_kwargs: Optional[Mapping[str, Any]] = None,
    ) -> GroundedTwoPassOutput:
        """
        执行一个 Tag 微批次的 Pass 2。

        F4 的完整 7×7 网格被视为 49 个空间实例；当前 Tag Query 从全部实例中选择
        局部证据，而不依赖 Pass 1 生成的无监督候选框。
        """
        _validate_rank("sgin_f4", sgin_f4, 4)
        _validate_rank("graph_nodes", graph_nodes, 3)
        _validate_rank("sgin_scores", sgin_scores, 2)
        batch_size = graph_nodes.shape[0]
        if sgin_f4.shape[0] != batch_size or sgin_f4.shape[1] != self.d_f4:
            raise ValueError("sgin_f4 必须是 [B, d_f4, H, W] 且与 graph_nodes 对齐")
        if sgin_f4.shape[2:] != (7, 7):
            raise ValueError(
                "Dense Patch MIL 需要 SGIN F4 的 [7, 7] 空间网格，"
                f"实际为 {tuple(sgin_f4.shape[2:])}"
            )
        if graph_nodes.shape[1:] != (6, self.d_sgin):
            raise ValueError(
                f"graph_nodes 必须为 [B, 6, {self.d_sgin}]，实际为 {tuple(graph_nodes.shape)}"
            )
        if sgin_scores.shape != (batch_size, 5):
            raise ValueError("sgin_scores 必须为 [B, 5]")

        pass1_batch = _as_text_batch(T1_text, batch_size, "T1_text")
        query_batch = _as_text_batch(tag_query, batch_size, "tag_query")
        prompt_batch = _as_text_batch(secondary_prompt, batch_size, "secondary_prompt")
        target_batch = (
            _as_text_batch(target_text, batch_size, "target_text")
            if target_text is not None
            else None
        )

        query_tokens = self._tokenize_texts(query_batch, graph_nodes.device)
        query_embeds = self.vlm_model.get_input_embeddings()(
            query_tokens["input_ids"]
        )  # [B, L_query] -> [B, L_query, D_vl]
        raw_patch_features = sgin_f4.flatten(2).transpose(1, 2)  # [B, d_f4, 7, 7] -> [B, 49, d_f4]
        patch_features = self.patch_projector(raw_patch_features)  # [B, 49, d_f4] -> [B, 49, d_sgin]
        patch_features = patch_features + self.patch_position_embeddings.to(
            dtype=patch_features.dtype
        )  # 注入 7×7 的可学习空间位置先验
        patch_features = self.patch_context(patch_features)
        evidence = self.evidence_router(
            graph_nodes=graph_nodes,
            patch_features=patch_features,
            query_embeds=query_embeds,
            sgin_scores=sgin_scores,
            query_attention_mask=query_tokens["attention_mask"],
        )
        soft_prompt_tokens = self.soft_prompt_adapter(
            evidence.fused_evidence,
            sgin_scores,
            graph_nodes=graph_nodes,
            patch_features=patch_features,
        )  # [B, D_sgin] + [B, 5] -> [B, L_soft, D_vl]
        (
            input_embeds,
            full_input_ids,
            attention_mask,
            score_attention_mask,
            text_labels,
        ) = self._build_pass2_embeddings(
            pass1_text=pass1_batch,
            prompts=prompt_batch,
            soft_prompt_tokens=soft_prompt_tokens,
            target_text=target_batch,
        )

        model_kwargs: Dict[str, Any] = {}
        if text_labels is not None:
            prefix_labels = torch.full(
                (batch_size, self.num_prefix_tokens),
                -100,
                dtype=torch.long,
                device=text_labels.device,
            )
            model_kwargs["labels"] = torch.cat([prefix_labels, text_labels], dim=1)
            # [B, L_soft] + [B, L_text] -> [B, L_total]

        model_outputs = self.vlm_model(
            input_ids=full_input_ids,
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
            **model_kwargs,
        )
        hidden = self._last_hidden_state(model_outputs)  # [B, L_total, D_vl]
        text_hidden = hidden[:, self.num_prefix_tokens :, :]  # [B, L_text, D_vl]
        tag_feature = _masked_mean(text_hidden, score_attention_mask)  # [B, D_vl]
        tag_logits = self.tag_defect_head(evidence.fused_evidence).squeeze(-1)  # [B]
        semantic_tag_logits = (self.semantic_defect_head(tag_feature).squeeze(-1)
                               if self.semantic_defect_head is not None else None)
        text_loss = getattr(model_outputs, "loss", None)
        if target_batch is not None and text_loss is None:
            raise RuntimeError("传入 target_text 后 VLM 未返回语言模型 loss")
        tag_loss, components = self.loss_module.tag_objective(
            text_loss=text_loss,
            tag_logits=tag_logits,
            semantic_tag_logits=semantic_tag_logits,
            has_defect=has_defect,
            tag_pos_weight=tag_pos_weight,
        )

        generated_ids: Optional[Tensor] = None
        generated_text: Optional[List[str]] = None
        if generate_text:
            if target_batch is not None:
                raise ValueError("Text generation requires target_text=None to exclude reference answers")
            generate_kwargs = dict(generation_kwargs or {})
            forbidden = {"input_ids", "inputs_embeds", "attention_mask", "labels"}
            overlap = forbidden & set(generate_kwargs)
            if overlap:
                raise ValueError(f"generation_kwargs 不可覆盖 {sorted(overlap)}")
            generated_ids = self._generate(
                input_ids=full_input_ids,
                inputs_embeds=input_embeds,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                **generate_kwargs,
            )
            if (generated_ids.shape[1] >= full_input_ids.shape[1]
                    and torch.equal(generated_ids[:, :full_input_ids.shape[1]], full_input_ids)):
                generated_ids = generated_ids[:, full_input_ids.shape[1] :]
            generated_text = self._decode_ids(generated_ids)

        return GroundedTwoPassOutput(
            pass1_text=pass1_batch,
            tag_query=query_batch,
            graph_evidence=evidence.graph_evidence,
            patch_evidence=evidence.patch_evidence,
            fused_evidence=evidence.fused_evidence,
            patch_gate=evidence.patch_gate,
            graph_attention=evidence.graph_attention,
            patch_attention=evidence.patch_attention,
            soft_prompt_tokens=soft_prompt_tokens,
            input_embeds=input_embeds,
            attention_mask=attention_mask,
            tag_feature=tag_feature,
            tag_logits=tag_logits,
            text_loss=text_loss,
            loss=tag_loss,
            loss_components=components,
            generated_ids=generated_ids,
            generated_text=generated_text,
            semantic_tag_logits=semantic_tag_logits,
        )

    def aggregate_tag_features(
        self,
        tag_features: Tensor,
        image_indices: Tensor,
        num_images: int,
        score_evidence=None,
    ) -> Tuple[Tensor, Tensor]:
        """将同一图片的 Tag 表征聚合为图片级表征。"""
        return self.tag_set_aggregator(tag_features, image_indices, num_images)

    def predict_image_scores(self, image_features: Tensor, score_evidence=None) -> Tuple[Tensor, Tensor]:
        """从图片级聚合表征预测五属性分和总分。"""
        if image_features.ndim not in (2, 3):
            raise ValueError("image_features must be [B,D] or [B,6,D]")
        if image_features.shape[-1] != self.d_vl:
            raise ValueError("image_features 最后一维必须等于 d_vl")
        if image_features.ndim == 3:
            if image_features.shape[1] != 6:
                raise ValueError("Expected five attribute slots followed by one total slot")
            attr_logits = self.score_head(image_features[:, :5]).diagonal(dim1=1, dim2=2)
            total_logits = self.total_score_head(image_features[:, 5]).squeeze(-1)
        else:
            attr_logits = self.score_head(image_features)
            total_logits = self.total_score_head(image_features).squeeze(-1)
        pred_scores = 1.0 + 4.0 * torch.sigmoid(
            attr_logits
        )  # [B, D_vl] -> [B, 5]
        pred_total = 60.0 + 40.0 * torch.sigmoid(
            total_logits
        )  # [B]
        return pred_scores, pred_total

    def compute_image_score_loss(
        self,
        tag_features: Tensor,
        image_indices: Tensor,
        num_images: int,
        gt_scores: Tensor,
        gt_total_scores: Tensor,
        teacher_scores: Tensor,
        score_evidence=None,
    ) -> Tuple[Tensor, Dict[str, Tensor], Tensor, Tensor, Tensor]:
        """聚合同图 Tag 后计算一次图片级评分、蒸馏和 profile 对齐损失。"""
        image_features, tag_attention = self.aggregate_tag_features(
            tag_features=tag_features,
            image_indices=image_indices,
            num_images=num_images,
        )
        pred_scores, pred_total = self.predict_image_scores(image_features)
        loss, components = self.loss_module.image_objective(
            pred_scores=pred_scores,
            gt_scores=gt_scores.to(device=pred_scores.device, dtype=pred_scores.dtype),
            pred_total=pred_total,
            gt_total=gt_total_scores,
            teacher_scores=teacher_scores,
        )
        return loss, components, pred_scores, pred_total, tag_attention

    def forward(
        self,
        image: Tensor,
        tag_query: TextBatch,
        sgin_f4: Tensor,
        graph_nodes: Tensor,
        sgin_scores: Tensor,
        secondary_prompt: TextBatch,
        **pass2_kwargs: Any,
    ) -> GroundedTwoPassOutput:
        """在线完整入口：原图生成 T1，再进入稠密 Patch MIL 的 Pass 2。"""
        pass1_text = self.forward_pass1(image)
        return self.forward_pass2(
            T1_text=pass1_text,
            tag_query=tag_query,
            sgin_f4=sgin_f4,
            graph_nodes=graph_nodes,
            sgin_scores=sgin_scores,
            secondary_prompt=secondary_prompt,
            **pass2_kwargs,
        )


class DummyTokenizer:
    """用于本文件无外部模型依赖的 shape / gradient 冒烟测试。"""

    def __init__(self, vocab_size: int = 257) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1

    def __call__(
        self,
        texts: Sequence[str],
        padding: bool = True,
        return_tensors: str = "pt",
    ) -> Dict[str, Tensor]:
        if not padding or return_tensors != "pt":
            raise ValueError("DummyTokenizer 仅支持 padding=True 与 return_tensors='pt'")
        encoded = [
            [2 + (ord(character) % (self.vocab_size - 2)) for character in text] or [2]
            for text in texts
        ]
        maximum = max(len(row) for row in encoded)
        input_ids = torch.full((len(encoded), maximum), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        for index, row in enumerate(encoded):
            input_ids[index, : len(row)] = torch.tensor(row, dtype=torch.long)
            attention_mask[index, : len(row)] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def batch_decode(self, token_ids: Tensor, skip_special_tokens: bool = True) -> List[str]:
        del skip_special_tokens
        return [f"<dummy {row.tolist()}>" for row in token_ids.detach().cpu()]


class DummyVLM(nn.Module):
    """模拟 Qwen 所需接口，验证空间证据到 loss 的完整梯度路径。"""

    def __init__(self, vocab_size: int, d_vl: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_vl)
        self.decoder = nn.GRU(d_vl, d_vl, batch_first=True)
        self.lm_head = nn.Linear(d_vl, vocab_size)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embedding

    def forward(
        self,
        input_ids: Optional[Tensor] = None,
        inputs_embeds: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        output_hidden_states: bool = False,
        use_cache: bool = False,
        labels: Optional[Tensor] = None,
        **kwargs: Any,
    ) -> SimpleNamespace:
        del input_ids, attention_mask, output_hidden_states, use_cache, labels, kwargs
        if inputs_embeds is None:
            raise ValueError("DummyVLM 测试需要 inputs_embeds")
        hidden, _ = self.decoder(inputs_embeds)  # [B, L, D]
        logits = self.lm_head(hidden)  # [B, L, V]
        return SimpleNamespace(
            hidden_states=(hidden,),
            last_hidden_state=hidden,
            logits=logits,
            loss=None,
        )

    def generate(
        self,
        input_ids: Optional[Tensor] = None,
        inputs_embeds: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        max_new_tokens: int = 4,
        **kwargs: Any,
    ) -> Tensor:
        del input_ids, attention_mask, kwargs
        if inputs_embeds is None:
            raise ValueError("DummyVLM.generate 需要 inputs_embeds")
        hidden, _ = self.decoder(inputs_embeds)
        next_token = self.lm_head(hidden[:, -1]).argmax(dim=-1)
        return torch.stack(
            [(next_token + step) % self.embedding.num_embeddings for step in range(max_new_tokens)],
            dim=1,
        )


if __name__ == "__main__":
    torch.manual_seed(42)
    batch_size, tags_per_image = 2, 3
    d_f4, d_sgin, d_vl = 16, 8, 12
    tokenizer = DummyTokenizer()
    framework = GroundedTwoPassCollaborativeFramework(
        vlm_model=DummyVLM(tokenizer.vocab_size, d_vl),
        tokenizer=tokenizer,
        d_sgin=d_sgin,
        d_vl=d_vl,
        d_f4=d_f4,
        num_prefix_tokens=4,
    )
    total_tags = batch_size * tags_per_image
    image_indices = torch.arange(batch_size).repeat_interleave(tags_per_image)
    output = framework.forward_pass2(
        T1_text=["画面顶部留白和面部结构值得进一步检查。" for _ in range(total_tags)],
        tag_query=["维度=结构；标签=鼻梁偏移。" for _ in range(total_tags)],
        sgin_f4=torch.randn(total_tags, d_f4, 7, 7),
        graph_nodes=torch.randn(total_tags, 6, d_sgin),
        sgin_scores=1.0 + 4.0 * torch.rand(total_tags, 5),
        secondary_prompt=["请诊断当前 Tag。" for _ in range(total_tags)],
        has_defect=torch.randint(0, 2, (total_tags,), dtype=torch.float32),
    )
    assert output.loss is not None
    image_loss, _, pred_scores, pred_total, tag_attention = framework.compute_image_score_loss(
        tag_features=output.tag_feature,
        image_indices=image_indices,
        num_images=batch_size,
        gt_scores=1.0 + 4.0 * torch.rand(batch_size, 5),
        gt_total_scores=60.0 + 40.0 * torch.rand(batch_size),
        teacher_scores=1.0 + 4.0 * torch.rand(batch_size, 5),
    )
    (output.loss + image_loss).backward()
    print("patch evidence:", tuple(output.patch_evidence.shape))
    print("fused evidence:", tuple(output.fused_evidence.shape))
    print("soft prompts:", tuple(output.soft_prompt_tokens.shape))
    print("tag feature:", tuple(output.tag_feature.shape))
    print("image scores:", tuple(pred_scores.shape), tuple(pred_total.shape))
    print("tag attention:", tuple(tag_attention.shape))
    print("Dummy grounded two-pass backward: success")
