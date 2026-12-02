"""
Small-Teaches-Large 两阶段协同画作评估框架。

本文件不直接加载 Qwen2.5-VL-7B-Instruct 或 SGIN 权重，而是通过依赖注入
接收已经加载好的模型、Tokenizer 和 Pass 1 图文预处理函数。因此：

1. Dummy 测试只依赖 PyTorch，可以直接运行；
2. 接入真实 Qwen 时，只需传入 Hugging Face 模型、Tokenizer，以及将图像转换为
   Qwen `generate()` 输入的 `pass1_input_builder`；
3. 不修改现有 SGINet 的 `forward` 返回值。`SGINGraphFeatureAdapter` 通过
   `aag` 的前向钩子取得图节点，保持既有训练代码兼容。

真实 Qwen 接入时，Pass 2 默认将专家软提示与文本 token embedding 拼接。
如果还要在 Pass 2 重新传入视觉像素，调用方必须同时构造与视觉 token 对应的
占位输入；不要只传 `pixel_values` 而没有对应的图像 token。
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn


TextBatch = Union[str, Sequence[str]]
Pass1TextGenerator = Callable[[Tensor], TextBatch]
Pass1InputBuilder = Callable[[Tensor], Mapping[str, Any]]
Pass2ImageKwargsBuilder = Callable[[Tensor], Mapping[str, Any]]
Pass2TextBatchBuilder = Callable[
    [Sequence[str], Sequence[str], Optional[Sequence[str]]],
    Mapping[str, Tensor],
]
TextDecoder = Callable[[Tensor], Sequence[str]]


def _validate_rank(name: str, tensor: Tensor, expected_rank: int) -> None:
    """在进入矩阵运算前提供清晰的张量形状错误信息。"""
    if tensor.ndim != expected_rank:
        raise ValueError(
            f"{name} 必须是 {expected_rank} 维 Tensor，实际 shape 为 {tuple(tensor.shape)}"
        )


def _masked_mean(sequence: Tensor, attention_mask: Optional[Tensor]) -> Tensor:
    """
    对序列维度做可选 Mask 的均值池化。

    Args:
        sequence: [B, L, D]
        attention_mask: [B, L]，1/True 表示有效 token。

    Returns:
        pooled: [B, D]
    """
    _validate_rank("sequence", sequence, 3)
    if attention_mask is None:
        return sequence.mean(dim=1)  # [B, L, D] -> [B, D]

    _validate_rank("attention_mask", attention_mask, 2)
    if attention_mask.shape != sequence.shape[:2]:
        raise ValueError(
            "attention_mask 的 [B, L] 必须与 sequence 前两维一致，"
            f"实际为 {tuple(attention_mask.shape)} 和 {tuple(sequence.shape[:2])}"
        )

    mask = attention_mask.to(device=sequence.device, dtype=sequence.dtype)  # [B, L]
    weighted_sum = (sequence * mask.unsqueeze(-1)).sum(dim=1)  # [B, L, D] -> [B, D]
    valid_count = mask.sum(dim=1, keepdim=True).clamp_min(1.0)  # [B, L] -> [B, 1]
    return weighted_sum / valid_count  # [B, D]


def _as_text_batch(text: TextBatch, batch_size: int, name: str) -> List[str]:
    """将单条文本或文本序列规范为长度等于 batch_size 的列表。"""
    if isinstance(text, str):
        return [text] * batch_size

    text_list = list(text)
    if len(text_list) != batch_size:
        raise ValueError(
            f"{name} 的条数必须等于 batch_size={batch_size}，实际为 {len(text_list)}"
        )
    if not all(isinstance(item, str) for item in text_list):
        raise TypeError(f"{name} 中的每一项都必须是 str")
    return text_list


class LanguageConditionedMILPooling(nn.Module):
    """
    语言条件化图节点 MIL Pooling。

    文本 token 是 Query，SGIN 图节点分别是 Key 和 Value。每个文本 token 先对所有
    图节点做 Cross-Attention，再沿文本序列进行带 Mask 的平均，得到单个包特征。
    """

    def __init__(
        self,
        d_sgin: int,
        d_vl: int,
        attention_dim: Optional[int] = None,
        output_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_sgin <= 0 or d_vl <= 0:
            raise ValueError("d_sgin 与 d_vl 必须为正整数")

        self.d_sgin = d_sgin
        self.d_vl = d_vl
        self.attention_dim = attention_dim or d_sgin
        if self.attention_dim <= 0:
            raise ValueError("attention_dim 必须为正整数")

        self.query_proj = nn.Linear(d_vl, self.attention_dim, bias=False)
        self.key_proj = nn.Linear(d_sgin, self.attention_dim, bias=False)
        self.value_proj = nn.Linear(d_sgin, d_sgin, bias=False)
        self.output_norm = nn.LayerNorm(d_sgin)
        self.output_dropout = nn.Dropout(output_dropout)
        self.scale = self.attention_dim ** -0.5

    def forward(
        self,
        graph_nodes: Tensor,
        text_embeds: Tensor,
        text_attention_mask: Optional[Tensor] = None,
        graph_node_mask: Optional[Tensor] = None,
        return_attention: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        """
        Args:
            graph_nodes: SGIN 图节点，shape [B, N, D_sgin]。
            text_embeds: Pass 1 文本嵌入，shape [B, L, D_vl]。
            text_attention_mask: 文本有效位 Mask，shape [B, L]。
            graph_node_mask: 图节点有效位 Mask，shape [B, N]。
            return_attention: 为 True 时额外返回未池化 attention [B, L, N]。

        Returns:
            f_bag: 语言条件化后的包特征，shape [B, D_sgin]。
        """
        _validate_rank("graph_nodes", graph_nodes, 3)
        _validate_rank("text_embeds", text_embeds, 3)

        batch_size, num_nodes, node_dim = graph_nodes.shape
        text_batch_size, text_length, text_dim = text_embeds.shape
        if batch_size != text_batch_size:
            raise ValueError(
                f"graph_nodes 与 text_embeds 的 batch 不一致：{batch_size} != {text_batch_size}"
            )
        if node_dim != self.d_sgin or text_dim != self.d_vl:
            raise ValueError(
                "输入特征维度与初始化参数不一致："
                f"graph_nodes 最后一维应为 {self.d_sgin}，实际为 {node_dim}；"
                f"text_embeds 最后一维应为 {self.d_vl}，实际为 {text_dim}"
            )
        if num_nodes == 0 or text_length == 0:
            raise ValueError("graph_nodes 的 N 与 text_embeds 的 L 都必须大于 0")

        query = self.query_proj(text_embeds)  # [B, L, D_vl] -> [B, L, D_attn]
        key = self.key_proj(graph_nodes)  # [B, N, D_sgin] -> [B, N, D_attn]
        value = self.value_proj(graph_nodes)  # [B, N, D_sgin] -> [B, N, D_sgin]

        attention_logits = torch.matmul(query, key.transpose(-2, -1))  # [B, L, N]
        attention_logits = attention_logits * self.scale  # [B, L, N]

        if graph_node_mask is not None:
            _validate_rank("graph_node_mask", graph_node_mask, 2)
            if graph_node_mask.shape != (batch_size, num_nodes):
                raise ValueError(
                    "graph_node_mask 的 shape 必须为 [B, N]，"
                    f"实际为 {tuple(graph_node_mask.shape)}，期望为 {(batch_size, num_nodes)}"
                )
            valid_nodes = graph_node_mask.to(device=graph_nodes.device, dtype=torch.bool)  # [B, N]
            if not valid_nodes.any(dim=1).all():
                raise ValueError("每个样本至少需要一个有效 graph node")
            attention_logits = attention_logits.masked_fill(
                ~valid_nodes.unsqueeze(1), torch.finfo(attention_logits.dtype).min
            )  # [B, L, N]

        attention_weights = F.softmax(attention_logits, dim=-1)  # [B, L, N]
        attended_nodes = torch.matmul(attention_weights, value)  # [B, L, N] @ [B, N, D] -> [B, L, D]
        f_bag = _masked_mean(attended_nodes, text_attention_mask)  # [B, L, D_sgin] -> [B, D_sgin]
        f_bag = self.output_dropout(self.output_norm(f_bag))  # [B, D_sgin] -> [B, D_sgin]

        if return_attention:
            return f_bag, attention_weights
        return f_bag


class SGINSoftPromptAdapter(nn.Module):
    """
    将 SGIN 包特征和属性得分转换为 Qwen 隐层空间中的专家软提示 token。
    """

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
            raise ValueError("d_sgin、d_vl、num_prefix_tokens 与 num_attributes 都必须为正整数")

        self.d_sgin = d_sgin
        self.d_vl = d_vl
        self.num_prefix_tokens = num_prefix_tokens
        self.num_attributes = num_attributes
        input_dim = d_sgin + num_attributes
        hidden_dim = hidden_dim or max(d_sgin, d_vl)

        self.input_norm = nn.LayerNorm(input_dim)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.hidden_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, num_prefix_tokens * d_vl)
        self.token_norm = nn.LayerNorm(d_vl)

    def forward(self, f_bag: Tensor, sgin_scores: Tensor) -> Tensor:
        """
        Args:
            f_bag: MIL 聚合包特征，shape [B, D_sgin]。
            sgin_scores: SGIN 5 维属性得分，shape [B, 5]。

        Returns:
            soft_prompt_tokens: 专家软提示，shape [B, L_soft, D_vl]。
        """
        _validate_rank("f_bag", f_bag, 2)
        _validate_rank("sgin_scores", sgin_scores, 2)
        if f_bag.shape[0] != sgin_scores.shape[0]:
            raise ValueError("f_bag 与 sgin_scores 的 batch_size 必须一致")
        if f_bag.shape[1] != self.d_sgin:
            raise ValueError(
                f"f_bag 最后一维应为 d_sgin={self.d_sgin}，实际为 {f_bag.shape[1]}"
            )
        if sgin_scores.shape[1] != self.num_attributes:
            raise ValueError(
                f"sgin_scores 最后一维应为 {self.num_attributes}，实际为 {sgin_scores.shape[1]}"
            )

        fused = torch.cat([f_bag, sgin_scores], dim=-1)  # [B, D_sgin] + [B, 5] -> [B, D_sgin + 5]
        hidden = self.fc1(self.input_norm(fused))  # [B, D_sgin + 5] -> [B, D_hidden]
        hidden = self.hidden_norm(F.gelu(hidden))  # [B, D_hidden] -> [B, D_hidden]
        flattened_tokens = self.fc2(self.dropout(hidden))  # [B, D_hidden] -> [B, L_soft * D_vl]
        soft_prompt_tokens = flattened_tokens.view(
            f_bag.shape[0], self.num_prefix_tokens, self.d_vl
        )  # [B, L_soft * D_vl] -> [B, L_soft, D_vl]
        return self.token_norm(soft_prompt_tokens)  # [B, L_soft, D_vl]


class JointAttributeTextConsistencyLoss(nn.Module):
    """
    联合属性回归、文本生成与图文一致性损失。

    文本交叉熵通常由 Qwen 的 CausalLM 输出计算，因此通过 text_loss 传入；当训练
    只优化评分分支时，可以省略 text_loss，此时该项为 0。
    """

    def __init__(self, lambda_score: float = 1.0, lambda_align: float = 0.1) -> None:
        super().__init__()
        if lambda_score < 0.0 or lambda_align < 0.0:
            raise ValueError("lambda_score 与 lambda_align 不可为负数")
        self.lambda_score = lambda_score
        self.lambda_align = lambda_align

    def forward(
        self,
        pred_scores: Tensor,
        gt_scores: Tensor,
        text_hidden_states: Tensor,
        sgin_score_embeds: Tensor,
        text_loss: Optional[Tensor] = None,
        text_attention_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """
        Args:
            pred_scores: 学生模型属性得分，shape [B, 5]。
            gt_scores: 真实属性得分，shape [B, 5]。
            text_hidden_states: 仅文本位置的 Qwen 隐状态，shape [B, L, D_vl]。
            sgin_score_embeds: SGIN 得分映射后的向量，shape [B, D_vl]。
            text_loss: 可选语言模型交叉熵标量。
            text_attention_mask: 文本有效位 Mask，shape [B, L]。

        Returns:
            total_loss: L_text + lambda_score * L_score_mse + lambda_align * L_align。
            components: 便于日志记录的各损失项。
        """
        _validate_rank("pred_scores", pred_scores, 2)
        _validate_rank("gt_scores", gt_scores, 2)
        _validate_rank("text_hidden_states", text_hidden_states, 3)
        _validate_rank("sgin_score_embeds", sgin_score_embeds, 2)

        if pred_scores.shape != gt_scores.shape:
            raise ValueError(
                f"pred_scores 与 gt_scores shape 必须一致，实际为 "
                f"{tuple(pred_scores.shape)} 和 {tuple(gt_scores.shape)}"
            )
        batch_size, _ = pred_scores.shape
        if text_hidden_states.shape[0] != batch_size or sgin_score_embeds.shape[0] != batch_size:
            raise ValueError("所有输入 Tensor 的 batch_size 必须一致")
        if text_hidden_states.shape[-1] != sgin_score_embeds.shape[-1]:
            raise ValueError(
                "text_hidden_states 与 sgin_score_embeds 的隐藏维度必须一致，"
                f"实际为 {text_hidden_states.shape[-1]} 和 {sgin_score_embeds.shape[-1]}"
            )

        score_mse = F.mse_loss(pred_scores, gt_scores)  # [B, 5] vs [B, 5] -> scalar
        text_summary = _masked_mean(
            text_hidden_states, text_attention_mask
        )  # [B, L, D_vl] -> [B, D_vl]
        align_targets = torch.ones(batch_size, device=pred_scores.device)  # [B]
        align_loss = F.cosine_embedding_loss(
            text_summary, sgin_score_embeds, align_targets
        )  # [B, D_vl] vs [B, D_vl] -> scalar

        if text_loss is None:
            language_loss = score_mse.new_zeros(())  # scalar
        else:
            language_loss = text_loss.mean()  # scalar，兼容逐样本或标量 CE

        total_loss = (
            language_loss
            + self.lambda_score * score_mse
            + self.lambda_align * align_loss
        )  # scalar
        components = {
            "loss_total": total_loss.detach(),
            "loss_text": language_loss.detach(),
            "loss_score_mse": score_mse.detach(),
            "loss_align": align_loss.detach(),
        }
        return total_loss, components


class SGINGraphFeatureAdapter(nn.Module):
    """
    非侵入式地将现有 SGINet 输出适配成 H_g 与 S_sgin。

    现有 SGINet 的 `aag` 正好输出 [Global, Attr1, ..., Attr5] 六个图节点。本类
    用前向 hook 捕获该输出，不改变 SGINet 的已有 `(total_score, attrs_output)` 返回值。
    """

    def __init__(
        self,
        sgin_model: nn.Module,
        attribute_order: Optional[Sequence[str]] = None,
    ) -> None:
        super().__init__()
        if not hasattr(sgin_model, "aag"):
            raise ValueError("sgin_model 必须具有 aag 子模块，才能提取精炼图节点")

        self.sgin_model = sgin_model
        default_order = getattr(sgin_model, "attr_names", None)
        self.attribute_order = tuple(attribute_order or default_order or ())
        if len(self.attribute_order) != 5:
            raise ValueError("attribute_order 必须恰好包含 5 个 SGIN 属性名称")

        self._captured_nodes: Optional[Tensor] = None
        self._hook_handle = self.sgin_model.aag.register_forward_hook(self._capture_nodes)

    def _capture_nodes(
        self, module: nn.Module, inputs: Tuple[Tensor, ...], output: Tensor
    ) -> None:
        del module, inputs
        self._captured_nodes = output  # [B, 6, D_sgin]

    def remove_hook(self) -> None:
        """在不再需要本适配器时显式移除 hook，避免长期服务中重复注册。"""
        self._hook_handle.remove()

    def forward(self, image: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Args:
            image: SGIN 输入图像，shape [B, C, H, W]。

        Returns:
            graph_nodes: AAG 精炼图节点，shape [B, 6, D_sgin]。
            sgin_scores: 5 个 ordinal expected scores，shape [B, 5]。
        """
        self._captured_nodes = None
        _, attribute_logits = self.sgin_model(image)
        if self._captured_nodes is None:
            raise RuntimeError("未捕获到 SGIN aag 输出；请确认 SGINet.forward 会调用 aag")

        graph_nodes = self._captured_nodes  # [B, 6, D_sgin]
        ordered_logits = torch.stack(
            [attribute_logits[name] for name in self.attribute_order], dim=1
        )  # 5 * [B, 4] -> [B, 5, 4]
        sgin_scores = 1.0 + torch.sigmoid(ordered_logits).sum(dim=-1)  # [B, 5, 4] -> [B, 5]
        return graph_nodes, sgin_scores


@dataclass
class TwoPassOutput:
    """Pass 2 的结构化输出，保留训练、可视化和生成所需的中间结果。"""

    pass1_text: List[str]
    f_bag: Tensor
    soft_prompt_tokens: Tensor
    input_embeds: Tensor
    attention_mask: Tensor
    text_hidden_states: Tensor
    pred_scores: Tensor
    pred_total: Tensor
    tag_logits: Tensor
    sgin_score_embeds: Tensor
    text_labels: Optional[Tensor]
    generated_ids: Optional[Tensor]
    generated_text: Optional[List[str]]
    loss: Optional[Tensor]
    loss_components: Optional[Dict[str, Tensor]]


class TwoPassCollaborativeFramework(nn.Module):
    """
    Small-Teaches-Large 两阶段协同框架主模型。

    `vlm_model` 需要至少实现：
      - get_input_embeddings() -> token embedding layer；
      - forward(inputs_embeds=..., attention_mask=..., output_hidden_states=True)；
      - generate(inputs_embeds=..., attention_mask=...)。

    对 Hugging Face Qwen2.5-VL，通常传入 `processor.tokenizer` 作为 tokenizer，
    并通过 pass1_input_builder 封装 processor 的图像预处理和 chat template。
    """

    DEFAULT_SECONDARY_PROMPT = (
        "请结合初步视觉定位、SGIN 专家评分先验与图节点证据，"
        "输出五个属性分，并给出带有细粒度依据的最终诊断。"
    )

    def __init__(
        self,
        vlm_model: nn.Module,
        tokenizer: Callable[..., Mapping[str, Any]],
        d_sgin: int,
        d_vl: int,
        num_prefix_tokens: int,
        num_attributes: int = 5,
        mil_attention_dim: Optional[int] = None,
        adapter_hidden_dim: Optional[int] = None,
        lambda_score: float = 1.0,
        lambda_align: float = 0.1,
        lambda_total: float = 0.5,
        lambda_tag: float = 0.3,
        pass1_text_generator: Optional[Pass1TextGenerator] = None,
        pass1_input_builder: Optional[Pass1InputBuilder] = None,
        pass2_image_kwargs_builder: Optional[Pass2ImageKwargsBuilder] = None,
        pass2_text_batch_builder: Optional[Pass2TextBatchBuilder] = None,
        text_decoder: Optional[TextDecoder] = None,
    ) -> None:
        super().__init__()
        if not hasattr(vlm_model, "get_input_embeddings"):
            raise ValueError("vlm_model 必须实现 get_input_embeddings()")
        if lambda_total < 0.0 or lambda_tag < 0.0:
            raise ValueError("lambda_total 与 lambda_tag 不可为负数")

        self.vlm_model = vlm_model
        self.tokenizer = tokenizer
        self.d_sgin = d_sgin
        self.d_vl = d_vl
        self.num_prefix_tokens = num_prefix_tokens
        self.num_attributes = num_attributes
        self.pass1_text_generator = pass1_text_generator
        self.pass1_input_builder = pass1_input_builder
        self.pass2_image_kwargs_builder = pass2_image_kwargs_builder
        self.pass2_text_batch_builder = pass2_text_batch_builder
        self.text_decoder = text_decoder
        self.lambda_total = lambda_total
        self.lambda_tag = lambda_tag

        self.mil_pooling = LanguageConditionedMILPooling(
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
        self.sgin_score_embedder = nn.Sequential(
            nn.Linear(num_attributes, d_vl),
            nn.GELU(),
            nn.LayerNorm(d_vl),
        )
        self.score_head = nn.Sequential(
            nn.LayerNorm(d_vl),
            nn.Linear(d_vl, num_attributes),
        )
        self.total_score_head = nn.Sequential(
            nn.LayerNorm(d_vl),
            nn.Linear(d_vl, 1),
        )
        self.tag_defect_head = nn.Sequential(
            nn.LayerNorm(d_sgin),
            nn.Linear(d_sgin, 1),
        )
        self.joint_loss = JointAttributeTextConsistencyLoss(
            lambda_score=lambda_score,
            lambda_align=lambda_align,
        )

    def _decode_ids(self, token_ids: Tensor) -> List[str]:
        """使用显式 decoder 或 Hugging Face 风格的 tokenizer.batch_decode 解码。"""
        if self.text_decoder is not None:
            return list(self.text_decoder(token_ids))
        if hasattr(self.tokenizer, "batch_decode"):
            return list(self.tokenizer.batch_decode(token_ids, skip_special_tokens=True))
        raise RuntimeError(
            "无法将 token ids 解码成文本：请传入 text_decoder，"
            "或提供具有 batch_decode() 的 tokenizer"
        )

    def _tokenize_texts(self, texts: Sequence[str], device: torch.device) -> Dict[str, Tensor]:
        """将 Pass 1 文本和二次 Prompt 转为 LLM 输入 token。"""
        tokenized = self.tokenizer(list(texts), padding=True, return_tensors="pt")
        if "input_ids" not in tokenized:
            raise ValueError("tokenizer 输出必须包含 input_ids")

        input_ids = tokenized["input_ids"].to(device=device, dtype=torch.long)  # [B, L_text]
        attention_mask = tokenized.get("attention_mask")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)  # [B, L_text]
        else:
            attention_mask = attention_mask.to(device=device)  # [B, L_text]
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def _generate(self, **generation_inputs: Any) -> Tensor:
        """生成阶段关闭 dropout，随后恢复 VLM 原来的训练状态。"""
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
        """
        Pass 1：用原始图像生成包含 Grounding 坐标和微观结构描述的 T1。

        Args:
            image: 输入图像，shape [B, C, H, W]。
            generation_kwargs: 传给真实 VLM `generate()` 的额外参数。

        Returns:
            pass1_text: 长度为 B 的初始诊断文本列表。
        """
        _validate_rank("image", image, 4)
        batch_size = image.shape[0]

        if self.pass1_text_generator is not None:
            generated_text = self.pass1_text_generator(image)
            return _as_text_batch(generated_text, batch_size, "pass1_text_generator 输出")

        if self.pass1_input_builder is None:
            raise RuntimeError(
                "当前框架未配置在线 Pass 1 生成器；离线缓存训练请直接调用 "
                "forward_pass2(T1_text=...)，在线推理请传入 pass1_text_generator "
                "或 pass1_input_builder"
            )
        model_inputs = dict(self.pass1_input_builder(image))
        model_inputs.update(dict(generation_kwargs or {}))
        generated_ids = self._generate(**model_inputs)
        return self._decode_ids(generated_ids)

    def _build_pass2_text_batch(
        self,
        pass1_text: Sequence[str],
        secondary_prompt: Sequence[str],
        target_text: Optional[Sequence[str]],
        device: torch.device,
    ) -> Tuple[Dict[str, Tensor], List[str]]:
        """
        构造未加 Soft Prompt 的 Pass 2 文本 token。

        有监督训练应传入 pass2_text_batch_builder，由它使用对应模型的 chat
        template 产生 labels。默认分支只支持推理/无标签前向，避免用通用字符串
        拼接错误地推断 Qwen 的 assistant token 边界。
        """
        composed_prompts = [
            "初步视觉诊断（Pass 1）：\n"
            f"{t1}\n\n"
            "二次任务（Pass 2）：\n"
            f"{prompt}"
            for t1, prompt in zip(pass1_text, secondary_prompt)
        ]

        if self.pass2_text_batch_builder is None:
            if target_text is not None:
                raise ValueError(
                    "传入 target_text 进行文本监督时，必须提供 pass2_text_batch_builder，"
                    "以便根据 Qwen chat template 正确构造 labels"
                )
            return self._tokenize_texts(composed_prompts, device), composed_prompts

        built = dict(
            self.pass2_text_batch_builder(
                pass1_text, secondary_prompt, target_text
            )
        )
        if "input_ids" not in built:
            raise ValueError("pass2_text_batch_builder 输出必须包含 input_ids")
        if "attention_mask" not in built:
            built["attention_mask"] = torch.ones_like(built["input_ids"])

        prepared: Dict[str, Tensor] = {}
        for key in ("input_ids", "attention_mask", "labels", "score_attention_mask"):
            value = built.get(key)
            if value is not None:
                if not torch.is_tensor(value):
                    raise TypeError(
                        f"pass2_text_batch_builder 输出 {key} 必须是 Tensor，"
                        f"实际为 {type(value).__name__}"
                    )
                prepared[key] = value.to(device=device)

        _validate_rank("builder input_ids", prepared["input_ids"], 2)
        _validate_rank("builder attention_mask", prepared["attention_mask"], 2)
        expected_shape = prepared["input_ids"].shape
        if prepared["attention_mask"].shape != expected_shape:
            raise ValueError("builder 的 input_ids 与 attention_mask shape 必须一致")
        if expected_shape[0] != len(pass1_text):
            raise ValueError(
                "builder 输出的 batch_size 与输入文本数量不一致："
                f"{expected_shape[0]} != {len(pass1_text)}"
            )
        for optional_key in ("labels", "score_attention_mask"):
            value = prepared.get(optional_key)
            if value is not None:
                _validate_rank(f"builder {optional_key}", value, 2)
                if value.shape != expected_shape:
                    raise ValueError(
                        f"builder 的 {optional_key} 必须与 input_ids shape 一致"
                    )

        if target_text is not None and "labels" not in prepared:
            raise ValueError(
                "target_text 非空但 pass2_text_batch_builder 未返回 labels，"
                "会导致文本生成目标没有监督"
            )
        return prepared, composed_prompts

    def _virtual_prefix_token_id(self) -> int:
        """
        为 Soft Prompt 构造仅供位置编码使用的虚拟 input_id。

        Qwen2.5-VL 的部分 Transformers 版本会在传入 inputs_embeds 时仍使用
        input_ids 计算多模态 RoPE 位置。前缀位置没有真实词表 token，使用 PAD/EOS
        的 id 仅用于该位置计算；实际语义始终来自 soft_prompt_tokens。
        """
        for attribute in ("pad_token_id", "eos_token_id", "bos_token_id"):
            token_id = getattr(self.tokenizer, attribute, None)
            if isinstance(token_id, (list, tuple)):
                token_id = token_id[0] if token_id else None
            if token_id is not None:
                return int(token_id)
        return 0

    def build_pass2_embeddings(
        self,
        pass1_text: TextBatch,
        secondary_prompt: TextBatch,
        soft_prompt_tokens: Tensor,
        target_text: Optional[TextBatch] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Optional[Tensor], List[str]]:
        """
        在 Embedding 层拼接专家软提示与文本 token。

        Returns:
            input_embeds: [B, L_soft + L_text, D_vl]。
            full_input_ids: [B, L_soft + L_text]，为 Qwen RoPE 位置计算提供长度对齐 ID。
            full_attention_mask: [B, L_soft + L_text]。
            text_attention_mask: [B, L_text]。
            score_attention_mask: [B, L_text]，评分与图文对齐可见位置。
            text_labels: 可选 [B, L_text]，未加 Soft Prompt 前的语言模型 labels。
            composed_prompts: 长度 B 的最终文本 Prompt。
        """
        _validate_rank("soft_prompt_tokens", soft_prompt_tokens, 3)
        batch_size, num_soft_tokens, embed_dim = soft_prompt_tokens.shape
        if num_soft_tokens != self.num_prefix_tokens or embed_dim != self.d_vl:
            raise ValueError(
                "soft_prompt_tokens 的 shape 与配置不一致："
                f"得到 {tuple(soft_prompt_tokens.shape)}，"
                f"期望 [B, {self.num_prefix_tokens}, {self.d_vl}]"
            )

        t1_batch = _as_text_batch(pass1_text, batch_size, "pass1_text")
        prompt_batch = _as_text_batch(secondary_prompt, batch_size, "secondary_prompt")
        target_batch = (
            _as_text_batch(target_text, batch_size, "target_text")
            if target_text is not None
            else None
        )
        text_batch, composed_prompts = self._build_pass2_text_batch(
            pass1_text=t1_batch,
            secondary_prompt=prompt_batch,
            target_text=target_batch,
            device=soft_prompt_tokens.device,
        )

        input_ids = text_batch["input_ids"].long()  # [B, L_text]
        text_attention_mask = text_batch["attention_mask"]  # [B, L_text]
        text_labels = text_batch.get("labels")
        if text_labels is not None:
            text_labels = text_labels.to(dtype=torch.long)  # [B, L_text]

        score_attention_mask = text_batch.get("score_attention_mask")
        if score_attention_mask is None:
            if text_labels is None:
                score_attention_mask = text_attention_mask  # [B, L_text]
            else:
                score_attention_mask = (
                    (text_labels == -100) & text_attention_mask.bool()
                ).to(dtype=text_attention_mask.dtype)  # [B, L_text]
        if not score_attention_mask.bool().any(dim=1).all():
            raise ValueError("每个样本至少需要一个可用于评分的文本 token")

        text_embeds = self.vlm_model.get_input_embeddings()(
            input_ids
        )  # [B, L_text] -> [B, L_text, D_vl]
        if text_embeds.shape[-1] != self.d_vl:
            raise ValueError(
                f"VLM token embedding 维度应为 d_vl={self.d_vl}，"
                f"实际为 {text_embeds.shape[-1]}"
            )

        soft_prompt_tokens = soft_prompt_tokens.to(dtype=text_embeds.dtype)  # [B, L_soft, D_vl]
        input_embeds = torch.cat(
            [soft_prompt_tokens, text_embeds], dim=1
        )  # [B, L_soft, D_vl] + [B, L_text, D_vl] -> [B, L_soft + L_text, D_vl]
        virtual_prefix_ids = torch.full(
            (batch_size, self.num_prefix_tokens),
            fill_value=self._virtual_prefix_token_id(),
            dtype=input_ids.dtype,
            device=input_ids.device,
        )  # [B, L_soft]
        full_input_ids = torch.cat(
            [virtual_prefix_ids, input_ids], dim=1
        )  # [B, L_soft] + [B, L_text] -> [B, L_soft + L_text]
        soft_mask = torch.ones(
            batch_size,
            self.num_prefix_tokens,
            dtype=text_attention_mask.dtype,
            device=text_attention_mask.device,
        )  # [B, L_soft]
        full_attention_mask = torch.cat(
            [soft_mask, text_attention_mask], dim=1
        )  # [B, L_soft] + [B, L_text] -> [B, L_soft + L_text]
        return (
            input_embeds,
            full_input_ids,
            full_attention_mask,
            text_attention_mask,
            score_attention_mask,
            text_labels,
            composed_prompts,
        )

    @staticmethod
    def _last_hidden_state(model_outputs: Any) -> Tensor:
        """兼容 Hugging Face ModelOutput 与简化测试模型的 hidden state 提取。"""
        hidden_states = getattr(model_outputs, "hidden_states", None)
        if hidden_states is not None:
            return hidden_states[-1]  # [B, L_total, D_vl]
        last_hidden_state = getattr(model_outputs, "last_hidden_state", None)
        if last_hidden_state is not None:
            return last_hidden_state  # [B, L_total, D_vl]
        raise RuntimeError(
            "VLM 输出中没有 hidden_states 或 last_hidden_state；"
            "请在调用模型时启用 output_hidden_states=True"
        )

    def forward_pass2(
        self,
        image: Optional[Tensor],
        T1_text: TextBatch,
        graph_nodes: Tensor,
        sgin_scores: Tensor,
        secondary_prompt: TextBatch = DEFAULT_SECONDARY_PROMPT,
        target_text: Optional[TextBatch] = None,
        gt_scores: Optional[Tensor] = None,
        gt_total_score: Optional[Tensor] = None,
        has_defect: Optional[Tensor] = None,
        tag_pos_weight: Optional[Tensor] = None,
        text_loss: Optional[Tensor] = None,
        graph_node_mask: Optional[Tensor] = None,
        pass2_model_kwargs: Optional[Mapping[str, Any]] = None,
        generate_text: bool = True,
        max_new_tokens: int = 128,
        generation_kwargs: Optional[Mapping[str, Any]] = None,
    ) -> TwoPassOutput:
        """
        Pass 2：语言条件 MIL -> SGIN 软提示 -> Qwen 二次评分与诊断。

        Args:
            image: 可选原始图像 [B, C, H, W]。离线缓存 Pass 1 时可为 None；
                若需要 Pass 2 视觉输入，则必须提供，并由
                pass2_image_kwargs_builder 生成附加模型参数。
            T1_text: Pass 1 初始诊断文本，单条文本或长度 B 文本序列。
            graph_nodes: SGIN 图节点 H_g，shape [B, N, D_sgin]。
            sgin_scores: SGIN 五维属性分 S_sgin，shape [B, 5]。
            target_text: 可选目标诊断文本；配合 pass2_text_batch_builder 产生 LM labels。
            gt_scores: 可选真实属性分，shape [B, 5]。
            gt_total_score: 可选总分，shape [B]。
            has_defect: 可选当前 Tag 的缺陷标记，shape [B] 或 [B, 1]。
            tag_pos_weight: 可选当前 Tag 的 BCE 正例权重，shape [B]。

        Returns:
            TwoPassOutput：包含 F_bag、软提示、最终评分、隐藏状态和可选 T2。
        """
        _validate_rank("graph_nodes", graph_nodes, 3)
        _validate_rank("sgin_scores", sgin_scores, 2)
        batch_size = graph_nodes.shape[0]
        if sgin_scores.shape[0] != batch_size:
            raise ValueError("graph_nodes 与 sgin_scores 的 batch_size 必须一致")
        if image is not None:
            _validate_rank("image", image, 4)
            if image.shape[0] != batch_size:
                raise ValueError("image、graph_nodes 与 sgin_scores 的 batch_size 必须一致")
        elif self.pass2_image_kwargs_builder is not None:
            raise ValueError(
                "已配置 pass2_image_kwargs_builder，但 forward_pass2 的 image 为 None"
            )

        t1_batch = _as_text_batch(T1_text, batch_size, "T1_text")
        t1_tokens = self._tokenize_texts(t1_batch, graph_nodes.device)
        t1_embeds = self.vlm_model.get_input_embeddings()(
            t1_tokens["input_ids"]
        )  # [B, L_T1] -> [B, L_T1, D_vl]
        if t1_embeds.shape[-1] != self.d_vl:
            raise ValueError(
                f"Pass 1 文本 embedding 维度应为 d_vl={self.d_vl}，实际为 {t1_embeds.shape[-1]}"
            )

        f_bag = self.mil_pooling(
            graph_nodes=graph_nodes,
            text_embeds=t1_embeds,
            text_attention_mask=t1_tokens["attention_mask"],
            graph_node_mask=graph_node_mask,
        )  # [B, N, D_sgin] + [B, L_T1, D_vl] -> [B, D_sgin]
        soft_prompt_tokens = self.soft_prompt_adapter(
            f_bag, sgin_scores
        )  # [B, D_sgin] + [B, 5] -> [B, L_soft, D_vl]
        (
            input_embeds,
            full_input_ids,
            attention_mask,
            text_attention_mask,
            score_attention_mask,
            text_labels,
            _,
        ) = self.build_pass2_embeddings(
            pass1_text=t1_batch,
            secondary_prompt=secondary_prompt,
            soft_prompt_tokens=soft_prompt_tokens,
            target_text=target_text,
        )

        model_kwargs: Dict[str, Any] = {}
        if self.pass2_image_kwargs_builder is not None:
            assert image is not None
            model_kwargs.update(dict(self.pass2_image_kwargs_builder(image)))
        if pass2_model_kwargs is not None:
            model_kwargs.update(dict(pass2_model_kwargs))
        if (
            "input_ids" in model_kwargs
            or "inputs_embeds" in model_kwargs
            or "attention_mask" in model_kwargs
            or "labels" in model_kwargs
        ):
            raise ValueError(
                "pass2_model_kwargs 不可覆盖 input_ids、inputs_embeds、attention_mask 或 labels；"
                "请使用 build_pass2_embeddings 返回的拼接结果"
            )
        if text_labels is not None:
            soft_labels = torch.full(
                (batch_size, self.num_prefix_tokens),
                fill_value=-100,
                dtype=torch.long,
                device=text_labels.device,
            )  # [B, L_soft]
            model_kwargs["labels"] = torch.cat(
                [soft_labels, text_labels], dim=1
            )  # [B, L_soft] + [B, L_text] -> [B, L_soft + L_text]

        model_outputs = self.vlm_model(
            input_ids=full_input_ids,  # [B, L_soft + L_text]，仅用于位置编码
            inputs_embeds=input_embeds,  # [B, L_soft + L_text, D_vl]
            attention_mask=attention_mask,  # [B, L_soft + L_text]
            output_hidden_states=True,
            use_cache=False,
            **model_kwargs,
        )
        last_hidden = self._last_hidden_state(model_outputs)  # [B, L_soft + L_text, D_vl]
        text_hidden_states = last_hidden[:, self.num_prefix_tokens :, :]  # [B, L_text, D_vl]
        text_summary = _masked_mean(
            text_hidden_states, score_attention_mask
        )  # [B, L_text, D_vl] -> [B, D_vl]，不读取训练答案 token
        pred_scores = 1.0 + 4.0 * torch.sigmoid(
            self.score_head(text_summary)
        )  # [B, D_vl] -> [B, 5]，映射到 [1, 5]
        pred_total = 60.0 + 40.0 * torch.sigmoid(
            self.total_score_head(text_summary)
        ).squeeze(-1)  # [B, D_vl] -> [B]，映射到 [60, 100]
        tag_logits = self.tag_defect_head(
            f_bag
        ).squeeze(-1)  # [B, D_sgin] -> [B]
        sgin_score_embeds = self.sgin_score_embedder(
            sgin_scores
        )  # [B, 5] -> [B, D_vl]

        effective_text_loss = text_loss
        if effective_text_loss is None:
            effective_text_loss = getattr(model_outputs, "loss", None)

        loss: Optional[Tensor] = None
        loss_components: Optional[Dict[str, Tensor]] = None
        if gt_scores is not None:
            loss, loss_components = self.joint_loss(
                pred_scores=pred_scores,
                gt_scores=gt_scores,
                text_hidden_states=text_hidden_states,
                sgin_score_embeds=sgin_score_embeds,
                text_loss=effective_text_loss,
                text_attention_mask=score_attention_mask,
            )

        total_score_loss: Optional[Tensor] = None
        if gt_total_score is not None:
            gt_total_score = gt_total_score.to(
                device=pred_total.device, dtype=pred_total.dtype
            ).reshape(-1)  # [B]
            if gt_total_score.numel() != batch_size:
                raise ValueError(
                    f"gt_total_score 应有 {batch_size} 个元素，实际为 {gt_total_score.numel()}"
                )
            total_score_loss = F.smooth_l1_loss(
                pred_total, gt_total_score
            )  # [B] vs [B] -> scalar
            weighted_total_loss = self.lambda_total * total_score_loss
            loss = weighted_total_loss if loss is None else loss + weighted_total_loss
            if loss_components is None:
                loss_components = {}
            loss_components["loss_total_score"] = total_score_loss.detach()

        tag_loss: Optional[Tensor] = None
        if has_defect is not None:
            has_defect = has_defect.to(
                device=tag_logits.device, dtype=tag_logits.dtype
            ).reshape(-1)  # [B]
            if has_defect.numel() != batch_size:
                raise ValueError(
                    f"has_defect 应有 {batch_size} 个元素，实际为 {has_defect.numel()}"
                )
            if tag_pos_weight is not None:
                tag_pos_weight = tag_pos_weight.to(
                    device=tag_logits.device, dtype=tag_logits.dtype
                ).reshape(-1)  # [B]
                if tag_pos_weight.numel() != batch_size:
                    raise ValueError(
                        f"tag_pos_weight 应有 {batch_size} 个元素，"
                        f"实际为 {tag_pos_weight.numel()}"
                    )
                if (tag_pos_weight <= 0).any():
                    raise ValueError("tag_pos_weight 的每个元素都必须大于 0")
            tag_loss = F.binary_cross_entropy_with_logits(
                tag_logits, has_defect, pos_weight=tag_pos_weight
            )  # [B] vs [B] -> scalar
            weighted_tag_loss = self.lambda_tag * tag_loss
            loss = weighted_tag_loss if loss is None else loss + weighted_tag_loss
            if loss_components is None:
                loss_components = {}
            loss_components["loss_tag_bce"] = tag_loss.detach()

        if loss is None and effective_text_loss is not None:
            loss = effective_text_loss.mean()
            loss_components = {
                "loss_text": loss.detach(),
            }
        if loss_components is not None and loss is not None:
            loss_components["loss_total"] = loss.detach()

        generated_ids: Optional[Tensor] = None
        generated_text: Optional[List[str]] = None
        if generate_text:
            generate_kwargs = dict(generation_kwargs or {})
            if (
                "input_ids" in generate_kwargs
                or "inputs_embeds" in generate_kwargs
                or "attention_mask" in generate_kwargs
            ):
                raise ValueError(
                    "generation_kwargs 不可覆盖 input_ids、inputs_embeds 或 attention_mask"
                )
            generation_model_kwargs = dict(model_kwargs)
            generation_model_kwargs.pop("labels", None)
            generate_kwargs.update(generation_model_kwargs)
            generated_ids = self._generate(
                input_ids=full_input_ids,  # [B, L_soft + L_text]
                inputs_embeds=input_embeds,  # [B, L_soft + L_text, D_vl]
                attention_mask=attention_mask,  # [B, L_soft + L_text]
                max_new_tokens=max_new_tokens,
                **generate_kwargs,
            )
            if generated_ids.shape[1] > full_input_ids.shape[1]:
                generated_ids = generated_ids[:, full_input_ids.shape[1] :]
            generated_text = self._decode_ids(generated_ids)

        return TwoPassOutput(
            pass1_text=t1_batch,
            f_bag=f_bag,
            soft_prompt_tokens=soft_prompt_tokens,
            input_embeds=input_embeds,
            attention_mask=attention_mask,
            text_hidden_states=text_hidden_states,
            pred_scores=pred_scores,
            pred_total=pred_total,
            tag_logits=tag_logits,
            sgin_score_embeds=sgin_score_embeds,
            text_labels=text_labels,
            generated_ids=generated_ids,
            generated_text=generated_text,
            loss=loss,
            loss_components=loss_components,
        )

    def forward(
        self,
        image: Tensor,
        graph_nodes: Tensor,
        sgin_scores: Tensor,
        secondary_prompt: TextBatch = DEFAULT_SECONDARY_PROMPT,
        **pass2_kwargs: Any,
    ) -> TwoPassOutput:
        """完整两阶段入口：Pass 1 生成 T1 后立即进入 Pass 2。"""
        t1_text = self.forward_pass1(image)  # [B, C, H, W] -> List[str](B)
        return self.forward_pass2(
            image=image,
            T1_text=t1_text,
            graph_nodes=graph_nodes,
            sgin_scores=sgin_scores,
            secondary_prompt=secondary_prompt,
            **pass2_kwargs,
        )


class DummyTokenizer:
    """仅用于本文件的可运行 Dummy 测试，接口与 Hugging Face tokenizer 对齐。"""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0

    def __call__(
        self, texts: Sequence[str], padding: bool = True, return_tensors: str = "pt"
    ) -> Dict[str, Tensor]:
        if not padding or return_tensors != "pt":
            raise ValueError("DummyTokenizer 仅支持 padding=True 和 return_tensors='pt'")

        encoded = [
            [1 + (ord(character) % (self.vocab_size - 1)) for character in text] or [1]
            for text in texts
        ]
        max_length = max(len(row) for row in encoded)
        input_ids = torch.full(
            (len(encoded), max_length), self.pad_token_id, dtype=torch.long
        )  # [B, L]
        attention_mask = torch.zeros_like(input_ids)  # [B, L]
        for index, row in enumerate(encoded):
            input_ids[index, : len(row)] = torch.tensor(row, dtype=torch.long)
            attention_mask[index, : len(row)] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def batch_decode(
        self, token_ids: Tensor, skip_special_tokens: bool = True
    ) -> List[str]:
        del skip_special_tokens
        return [
            "<dummy T2: " + " ".join(map(str, row.tolist())) + ">"
            for row in token_ids.detach().cpu()
        ]


class DummyVLM(nn.Module):
    """
    轻量测试 VLM：模拟 get_input_embeddings、hidden_states 和 generate 接口。

    它不是语言模型，只用于验证本文件的张量形状、拼接路径与反向传播。
    """

    def __init__(self, vocab_size: int, d_vl: int) -> None:
        super().__init__()
        self.token_embeddings = nn.Embedding(vocab_size, d_vl)
        self.decoder = nn.GRU(d_vl, d_vl, batch_first=True)
        self.output_norm = nn.LayerNorm(d_vl)
        self.lm_head = nn.Linear(d_vl, vocab_size)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.token_embeddings

    def forward(
        self,
        input_ids: Optional[Tensor] = None,
        inputs_embeds: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        output_hidden_states: bool = False,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> SimpleNamespace:
        del attention_mask, output_hidden_states, use_cache, kwargs
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("DummyVLM 需要 input_ids 或 inputs_embeds")
            inputs_embeds = self.token_embeddings(input_ids)  # [B, L] -> [B, L, D_vl]

        hidden_states, _ = self.decoder(inputs_embeds)  # [B, L, D_vl] -> [B, L, D_vl]
        hidden_states = self.output_norm(hidden_states)  # [B, L, D_vl]
        logits = self.lm_head(hidden_states)  # [B, L, D_vl] -> [B, L, V]
        return SimpleNamespace(
            logits=logits,
            hidden_states=(hidden_states,),
            last_hidden_state=hidden_states,
            loss=None,
        )

    def generate(
        self,
        input_ids: Optional[Tensor] = None,
        inputs_embeds: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        max_new_tokens: int = 8,
        **kwargs: Any,
    ) -> Tensor:
        del attention_mask, kwargs
        outputs = self.forward(input_ids=input_ids, inputs_embeds=inputs_embeds)
        next_token = outputs.logits[:, -1, :].argmax(dim=-1)  # [B]
        generated = [
            (next_token + step) % self.token_embeddings.num_embeddings
            for step in range(max_new_tokens)
        ]
        return torch.stack(generated, dim=1)  # List[[B]] -> [B, L_generated]


if __name__ == "__main__":
    torch.manual_seed(42)

    # 可按真实 SGIN/Qwen 配置替换以下维度。
    batch_size = 2
    num_graph_nodes = 6  # SGIN 的 [全局节点 + 5 个属性节点]
    d_sgin = 512
    d_vl = 128
    num_prefix_tokens = 4
    num_attributes = 5

    dummy_tokenizer = DummyTokenizer(vocab_size=256)
    dummy_vlm = DummyVLM(vocab_size=256, d_vl=d_vl)

    def dummy_pass1_generator(images: Tensor) -> List[str]:
        """模拟 Qwen Pass 1 输出：实际接入时替换为带 Grounding 坐标的生成结果。"""
        return [
            f"图像 {index}：<box>(120, 80),(260, 310)</box> 的五官结构比例需要检查。"
            for index in range(images.shape[0])
        ]

    framework = TwoPassCollaborativeFramework(
        vlm_model=dummy_vlm,
        tokenizer=dummy_tokenizer,
        d_sgin=d_sgin,
        d_vl=d_vl,
        num_prefix_tokens=num_prefix_tokens,
        num_attributes=num_attributes,
        mil_attention_dim=256,
        adapter_hidden_dim=256,
        lambda_score=1.0,
        lambda_align=0.2,
        pass1_text_generator=dummy_pass1_generator,
    )

    images = torch.randn(batch_size, 1, 224, 224)  # [B, C, H, W]
    graph_nodes = torch.randn(batch_size, num_graph_nodes, d_sgin)  # [B, N, D_sgin]
    sgin_scores = 1.0 + 4.0 * torch.rand(batch_size, num_attributes)  # [B, 5]
    gt_scores = 1.0 + 4.0 * torch.rand(batch_size, num_attributes)  # [B, 5]

    # 完整 Pass 1 -> Pass 2 前向传播。
    output = framework(
        image=images,
        graph_nodes=graph_nodes,
        sgin_scores=sgin_scores,
        gt_scores=gt_scores,
        max_new_tokens=6,
    )

    print("Pass 1 文本:", output.pass1_text)
    print("F_bag shape:", tuple(output.f_bag.shape))  # 预期 [B, D_sgin]
    print("soft_prompt_tokens shape:", tuple(output.soft_prompt_tokens.shape))  # 预期 [B, L_soft, D_vl]
    print("input_embeds shape:", tuple(output.input_embeds.shape))  # 预期 [B, L_soft + L_text, D_vl]
    print("text_hidden_states shape:", tuple(output.text_hidden_states.shape))  # 预期 [B, L_text, D_vl]
    print("pred_scores shape:", tuple(output.pred_scores.shape))  # 预期 [B, 5]
    print("generated_ids shape:", tuple(output.generated_ids.shape))  # 预期 [B, L_generated]
    print("Pass 2 文本:", output.generated_text)
    print("joint loss:", float(output.loss))
    print("loss components:", {name: float(value) for name, value in output.loss_components.items()})

    # 验证评分、MIL、Soft-Prompt 和 Dummy VLM 均可参与反向传播。
    output.loss.backward()
    print("Dummy backward: success")
