import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from sketch_modules import (
    MILModule, EvidenceProjector, MILPoolingHead, ScorePositionSelector,
    LanguageQueryEncoder, ExpertEvidenceRouter,
)
from sketch_metrics import OrdinalScoreHead, Stage1FullLoss


def _resolve_vlm_model(model):
    def _has_both(obj):
        return hasattr(obj, "get_image_features") and hasattr(obj, "visual")
    if _has_both(model):
        return model
    if hasattr(model, "model"):
        inner = model.model
        if _has_both(inner):
            return inner
        if hasattr(inner, "model"):
            inner2 = inner.model
            if _has_both(inner2):
                return inner2
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        m1 = model.base_model.model
        if _has_both(m1):
            return m1
        if hasattr(m1, "model"):
            m2 = m1.model
            if _has_both(m2):
                return m2
    raise AttributeError(
        f"Cannot find VLM with both get_image_features + visual on {type(model).__name__}. "
        f"Tried: direct, .model, .model.model, .base_model.model, .base_model.model.model."
    )


def _resolve_vision_encoder(model):
    candidates = ["visual", "vision_tower", "vision_model"]
    for attr in candidates:
        if hasattr(model, attr):
            return getattr(model, attr)
    if hasattr(model, "model"):
        inner = model.model
        for attr in candidates:
            if hasattr(inner, attr):
                return getattr(inner, attr)
    if hasattr(model, "model") and hasattr(model.model, "model"):
        inner = model.model.model
        for attr in candidates:
            if hasattr(inner, attr):
                return getattr(inner, attr)
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        m1 = model.base_model.model
        for attr in candidates:
            if hasattr(m1, attr):
                return getattr(m1, attr)
        if hasattr(m1, "model"):
            m2 = m1.model
            for attr in candidates:
                if hasattr(m2, attr):
                    return getattr(m2, attr)
    all_vis = []
    def _walk(obj, depth=0):
        if depth > 6:
            return
        for n, c in obj.named_children():
            if 'vis' in n.lower() or 'patch' in n.lower():
                all_vis.append(f"{'  '*depth}{n}: {type(c).__name__}")
            _walk(c, depth + 1)
    _walk(model)
    detail = "\n".join(all_vis) if all_vis else "  (none)"
    raise AttributeError(
        f"Cannot find vision encoder on {type(model).__name__}. "
        f"Tried: direct, .model, .model.model, .base_model.model, .base_model.model.model. "
        f"Vision-related attrs found:\n{detail}"
    )


class SketchStage1Model(nn.Module):
    IMAGE_PAD_TOKEN_ID = 151655
    IM_START_TOKEN_ID = 151644
    ASSISTANT_SCORE_OFFSET = 1

    DIM_NAME_TO_CHANNEL = {
        '构图': 0, 'composition': 0,
        '明暗': 1, 'light': 1,
        '质感': 2, 'texture': 2,
        '结构': 3, 'structure': 3,
    }
    LANG_SOURCES = ("tag", "tag_dim", "prompt")
    TAG_TO_INDEX = {
        '头顶天': 0, '动态僵硬': 1, '空间感缺失': 2, '极大极小': 3, '视觉留白不足': 4,
        '头发明暗处理欠佳': 5, '明暗交界线处理欠佳': 6, '脖子明暗处理欠佳': 7,
        '色调没有拉开': 8, '衣服明暗处理欠佳': 9, '整体明暗不一致': 10,
        '嘴部质感塑造欠佳': 11, '眼睛质感塑造欠佳': 12, '耳朵质感塑造欠佳': 13,
        '鼻子质感塑造欠佳': 14, '颧骨质感塑造欠佳': 15, '轮廓线质感塑造欠佳': 16,
        '整体质感塑造欠佳': 17, '画面质感塑造欠佳': 18,
        '头部结构把控不准': 19, '脸部轮廓把控不准': 20, '眼睛结构把控不准': 21,
        '鼻子结构把控不准': 22, '嘴部结构把控不准': 23, '耳朵结构把控不准': 24,
    }

    STUDENT_CHANNEL_TO_TEACHER_INDEX = [1, 3, 2, 4]

    def __init__(self, qwen_model, lambda_attr=0.1, lambda_total=0.02, lambda_mil=1.0,
                 lang_source="tag", tag_query_mode="text", tag_hidden_dim=256,
                 expert_dim=None, teacher_dim=2048, teacher_grid=7,
                 mode="full"):
        super().__init__()
        self.qwen = qwen_model
        self._vlm = _resolve_vlm_model(qwen_model)
        self._vision = self._vlm.visual

        merge_size = getattr(self._vision, 'spatial_merge_size', 1)
        self._merge_size = merge_size

        vis_hidden = getattr(self._vision.config, 'hidden_size', 1024)
        lm_hidden = getattr(self._vlm.config, 'hidden_size', 3584)
        patch_channels = lm_hidden

        if lang_source not in self.LANG_SOURCES:
            raise ValueError(
                f"lang_source 必须是 {self.LANG_SOURCES} 之一, 实际为 {lang_source!r}"
            )
        if tag_query_mode not in MILModule.QUERY_MODES:
            raise ValueError(
                f"tag_query_mode 必须是 {MILModule.QUERY_MODES} 之一, "
                f"实际为 {tag_query_mode!r}"
            )
        self.lang_source = lang_source
        self.tag_query_mode = tag_query_mode
        self.tag_hidden_dim = tag_hidden_dim

        print(f"[SketchStage1Model] visual hidden={vis_hidden}, merge_size={merge_size}, lm hidden={lm_hidden}")
        print(f"[SketchStage1Model] get_image_features returns merger'd feat, channels={patch_channels}")
        print(f"[SketchStage1Model] lang_source={lang_source}, tag_query_mode={tag_query_mode}")

        self.mil = MILModule(
            in_channels=patch_channels,
            num_tags=len(self.TAG_TO_INDEX),
            tag_hidden_dim=tag_hidden_dim,
            tag_query_mode=tag_query_mode,
        )
        self.mil_head = MILPoolingHead(in_channels=patch_channels)
        self.evidence_projector = EvidenceProjector(in_channels=patch_channels, out_channels=lm_hidden)
        self.score_selector = ScorePositionSelector()

        self.expert_dim = expert_dim
        self.expert_router = None
        router_out_dim = expert_dim
        if expert_dim is not None:
            self.expert_router = ExpertEvidenceRouter(
                teacher_dim=teacher_dim,
                out_dim=expert_dim,
                query_dim=tag_hidden_dim,
                teacher_grid=teacher_grid,
            )
            print(f"[SketchStage1Model] ExpertEvidenceRouter enabled: "
                  f"teacher_dim={teacher_dim}, out_dim={expert_dim}, grid={teacher_grid}")

        self.score_head = OrdinalScoreHead(
            hidden_size=lm_hidden,
            expert_dim=router_out_dim,
        )
        self.lang_encoder = (
            LanguageQueryEncoder(
                text_dim=lm_hidden,
                tag_hidden_dim=tag_hidden_dim,
                num_dimensions=0,
            )
            if tag_query_mode == "text" else None
        )
        self.criterion = Stage1FullLoss(
            lambda_attr=lambda_attr,
            lambda_total=lambda_total,
            lambda_mil=lambda_mil,
        )

        self._vis_dtype = next(self._vision.parameters()).dtype
        custom_heads = [self.mil, self.mil_head, self.evidence_projector, self.score_head]
        if self.lang_encoder is not None:
            custom_heads.append(self.lang_encoder)
        if self.expert_router is not None:
            custom_heads.append(self.expert_router)
        for m in custom_heads:
            m.to(self._vis_dtype)
        self._pos_weight = None
        self._tag_pos_weights = None
        print(f"[SketchStage1Model] custom heads dtype synced to visual: {self._vis_dtype}")

    def _route_expert_evidence(self, teacher_F4, heatmap_list, lang_query, tag_indices=None):
        """
        把教师 F4 特征按学生自己的定位假设（热图 + tag query）读成 [B, expert_dim]。
        lang_query 可选；teacher_F4 可以是 None（教师未启用）。
        """
        if self.expert_router is None or teacher_F4 is None:
            return None, None
        B = len(heatmap_list)
        target_grid = self.expert_router.teacher_grid
        pooled_hms = [
            F.adaptive_avg_pool2d(hm, (target_grid, target_grid))
            for hm in heatmap_list
        ]
        stacked_heatmaps = torch.cat(pooled_hms, dim=0)
        item_lang_query = lang_query if lang_query is not None else None
        if item_lang_query is not None and item_lang_query.size(0) != B:
            if item_lang_query.size(0) == 1 and B > 1:
                item_lang_query = item_lang_query.expand(B, -1)
            else:
                item_lang_query = item_lang_query[:B]
        evidence, weights = self.expert_router(
            teacher_F4,
            tag_query=item_lang_query,
            student_heatmap=stacked_heatmaps,
        )
        return evidence, weights

    def encode_language_query(self, lang_ids, lang_mask=None, dim_index=None):
        """把标签文本编码成 tag query [B, tag_hidden_dim]。tag_query_mode=embedding 时返回 None。"""
        if self.lang_encoder is None:
            return None
        if lang_ids is None:
            raise ValueError("tag_query_mode=text 时必须传入 lang_ids")
        embedding_table = self.qwen.get_input_embeddings()
        with torch.no_grad():
            text_embeds = embedding_table(lang_ids.to(embedding_table.weight.device))
        text_embeds = text_embeds.to(self.lang_encoder.proj_in.weight.dtype)
        return self.lang_encoder(text_embeds, lang_mask, dim_index)

    @classmethod
    def dims_to_channel_indices(cls, dim_names):
        return [cls.DIM_NAME_TO_CHANNEL.get(str(d), -1) for d in dim_names]

    @classmethod
    def tags_to_indices(cls, tag_names, strict=True):
        """
        标签名 → 下标。

        strict=True: 未注册标签直接报错 (训练路径, 需要查 pos_weight)。
        strict=False: 未注册标签返回 -1 (零样本推理路径, 用文本 query 定位,
                      不需要 embedding 下标)。
        """
        indices = [cls.TAG_TO_INDEX.get(str(tag), -1) for tag in tag_names]
        unknown_tags = [str(tag) for tag, index in zip(tag_names, indices) if index < 0]
        if unknown_tags and strict:
            raise ValueError(
                f"发现未注册的缺陷标签: {sorted(set(unknown_tags))}; "
                f"请同步更新 SketchStage1Model.TAG_TO_INDEX，"
                f"或使用严格模式关闭的调用 (strict=False)"
            )
        return indices

    def configure_global_mil_pos_weight(self, pos_weight):
        """Use one positive-class BCE weight for every tag (legacy experiment mode)."""
        value = float(pos_weight)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"全局 MIL pos_weight 必须是有限正数，实际为 {pos_weight!r}")
        self._pos_weight = value
        self._tag_pos_weights = None

    def configure_tag_mil_pos_weights(self, pos_weights):
        """Configure one positive-class BCE weight per registered atomic-defect tag."""
        values = [float(value) for value in pos_weights]
        expected_count = len(self.TAG_TO_INDEX)
        if len(values) != expected_count:
            raise ValueError(
                f"tag MIL pos_weight 数量应为 {expected_count}，实际为 {len(values)}"
            )
        invalid = [value for value in values if not math.isfinite(value) or value <= 0]
        if invalid:
            raise ValueError(
                f"tag MIL pos_weight 必须全部为有限正数，发现无效值: {invalid[:5]}"
            )
        self._tag_pos_weights = tuple(values)
        self._pos_weight = None

    def _get_image_embeds(self, pixel_values, image_grid_thw):
        with torch.no_grad():
            vision_out = self._vlm.get_image_features(pixel_values, image_grid_thw)
        if hasattr(vision_out, 'vision_embeds'):
            return vision_out.vision_embeds
        if hasattr(vision_out, 'pooler_output'):
            return vision_out.pooler_output
        if isinstance(vision_out, (list, tuple)):
            return vision_out
        return vision_out

    def _build_evidence(self, inputs, precomputed_embeds=None, precomputed_grid=None,
                        dim_indices=None, tag_indices=None,
                        lang_ids=None, lang_mask=None):
        """
        precomputed_embeds: list[Tensor[N_patches, C]]  每张图预提取的 vision embeds
        precomputed_grid:   Tensor[B, 3]  每张图的 [1, h, w]
        dim_indices:        list[int]  每个样本对应的 MIL 通道索引 (0=构图, 1=明暗, 2=质感, 3=结构)
                            None 或值为 -1 时对 4 通道取平均 (用于推理)
        tag_indices:        list[int] 每个样本对应的原子缺陷标签索引；与 dim_indices 同时传入时
                            生成 tag 条件化热图。
        lang_ids/lang_mask: [B, L] 标签文本 token；tag_query_mode=text 时用于生成 query，
                            此时 tag_indices 只用于挑选 pos_weight，未注册标签可传 -1。

        两者同时传入时跳过 vision encoder forward, 大幅加速训练。
        """
        if precomputed_embeds is not None and precomputed_grid is not None:
            image_embeds_list = precomputed_embeds
            image_grid_thw = precomputed_grid
        else:
            pixel_values = inputs['pixel_values']
            image_grid_thw = inputs['image_grid_thw']
            image_embeds_list = self._get_image_embeds(pixel_values, image_grid_thw)

        lang_query = self.encode_language_query(lang_ids, lang_mask)

        evidence_tokens_list = []
        heatmap_list = []
        feature_list = []
        scale_weight_list = []
        B = len(image_grid_thw)
        m = self._merge_size

        for i in range(B):
            _, h, w = image_grid_thw[i].tolist()
            h_m, w_m = h // m, w // m

            item_patches = image_embeds_list[i]
            if item_patches.size(0) != h_m * w_m:
                raise ValueError(
                    f"图像 {i}: merger 输出 {item_patches.size(0)} 个 patch, "
                    f"但 grid_thw={h}x{w} / merge_size={m} 推出 {h_m}x{w_m}={h_m * w_m} 个, 不一致"
                )

            item_2d = item_patches.transpose(0, 1).view(1, -1, h_m, w_m)
            feature_list.append(item_2d)

            dimension_channel = None
            tag_index = None
            if dim_indices is not None and i < len(dim_indices) and dim_indices[i] >= 0:
                dimension_channel = dim_indices[i]
                if tag_indices is not None and i < len(tag_indices) and tag_indices[i] >= 0:
                    tag_index = tag_indices[i]

            item_lang_query = (
                lang_query[i:i + 1] if lang_query is not None else None
            )

            pooled_hm, scale_weights = self.mil.multiscale_heatmap(
                item_2d,
                dimension_channel=dimension_channel,
                tag_index=tag_index,
                lang_query=item_lang_query,
            )

            heatmap_list.append(pooled_hm)
            scale_weight_list.append(scale_weights)
            weighted = item_2d * (1.0 + pooled_hm)
            weighted_flat = weighted.view(1, -1, h_m * w_m).transpose(1, 2)
            proj = self.evidence_projector(weighted_flat)
            evidence_tokens_list.append(proj.squeeze(0))

        return evidence_tokens_list, heatmap_list, feature_list, scale_weight_list, lang_query

    def _replace_image_placeholders(self, inputs, evidence_tokens_list):
        input_ids = inputs['input_ids']
        inputs_embeds = self.qwen.get_input_embeddings()(input_ids).clone()

        image_mask = (input_ids == self.IMAGE_PAD_TOKEN_ID)
        evidence_tensor = torch.cat(evidence_tokens_list, dim=0).to(inputs_embeds.dtype)

        n_slots = int(image_mask.sum().item())
        if n_slots != evidence_tensor.size(0):
            raise ValueError(
                f"<|image_pad|> 占位符数量 {n_slots} 与 evidence token 数量 "
                f"{evidence_tensor.size(0)} 不一致, 无法替换"
            )
        inputs_embeds[image_mask] = evidence_tensor
        return inputs_embeds

    def _score_mask_from_labels(self, labels):
        """Select the state that predicts, but does not consume, the first answer token."""
        valid = labels != -100
        has_valid = valid.any(dim=1)
        first_valid = valid.long().argmax(dim=1)
        last_idx = torch.full_like(first_valid, labels.size(1) - 1)
        score_idx = (first_valid - 1).clamp_min(0)
        return torch.where(has_valid, score_idx, last_idx)

    def _score_mask_from_input_ids(self, input_ids, attention_mask):
        B, L = input_ids.shape
        is_start = (input_ids == self.IM_START_TOKEN_ID)
        positions = torch.arange(L, device=input_ids.device).unsqueeze(0).expand(B, L)
        masked = torch.where(is_start, positions, torch.full_like(positions, -1))
        last_start = masked.max(dim=1).values

        idx = last_start + self.ASSISTANT_SCORE_OFFSET
        fallback = attention_mask.long().cumsum(dim=1).argmax(dim=1)
        invalid = (last_start < 0) | (idx >= L)
        return torch.where(invalid, fallback, idx)

    def _score_from_hidden(self, last_hidden, score_idx,
                           expert_evidence=None, teacher_total=None):
        pooled = self.score_selector(last_hidden, score_idx)
        attr_logits, pred_total, _ = self.score_head(
            pooled, expert_evidence=expert_evidence, expert_total=teacher_total,
        )
        return attr_logits, pred_total

    def _pad_heatmaps(self, heatmap_list, size=(32, 32)):
        padded = [
            F.interpolate(h, size=size, mode='bilinear', align_corners=False).detach()
            for h in heatmap_list
        ]
        return torch.cat(padded, dim=0)

    def _mil_pos_weights_for_batch(self, tag_indices, batch_size, device):
        if self._tag_pos_weights is not None:
            if tag_indices is None:
                raise ValueError(
                    "已配置按 tag 的 MIL pos_weight，但 forward 未传入 tag_indices"
                )
            batch_tag_indices = torch.as_tensor(
                tag_indices, dtype=torch.long, device=device
            ).reshape(-1)
            if batch_tag_indices.numel() != batch_size:
                raise ValueError(
                    f"tag_indices 数量 {batch_tag_indices.numel()} 与 batch 大小 {batch_size} 不一致"
                )
            if (batch_tag_indices >= len(self._tag_pos_weights)).any():
                raise ValueError(
                    f"tag_indices 包含超出 [0, {len(self._tag_pos_weights) - 1}] 的值: "
                    f"{batch_tag_indices.detach().cpu().tolist()}"
                )
            # -1 是"未注册标签"哨兵 (零样本推理)。这些样本没有对应的 fold 统计，
            # 且零样本评估只读 logits 不看 loss，用全局平均权重占位即可。
            all_weights = torch.as_tensor(
                self._tag_pos_weights, dtype=torch.float32, device=device
            )
            safe_indices = torch.where(
                batch_tag_indices < 0,
                torch.zeros_like(batch_tag_indices),
                batch_tag_indices,
            )
            selected = all_weights.index_select(0, safe_indices)
            if (batch_tag_indices < 0).any():
                selected = torch.where(
                    batch_tag_indices < 0, all_weights.mean(), selected
                )
            return selected

        if self._pos_weight is not None:
            return torch.full(
                (batch_size,), float(self._pos_weight),
                dtype=torch.float32, device=device,
            )
        return None

    def _mil_supervision(self, heatmap_list, feature_list, scores, tag_indices=None):
        """
        MIL 监督: 使用已按 dimension 和 tag 条件化的单通道热力图，
        加权池化 patch 特征后输出 1 个 logit，用 BCE 监督 has_defect。

        优先使用按 tag 预计算的 pos_weight；未配置时兼容历史全局 pos_weight。
        """
        if len(heatmap_list) != len(feature_list) or not heatmap_list:
            raise ValueError(
                f"MIL 输入热图数 {len(heatmap_list)} 与特征数 {len(feature_list)} 不一致或为空"
            )
        has_defect = scores[:, 2]
        per_sample_weights = self._mil_pos_weights_for_batch(
            tag_indices, len(heatmap_list), has_defect.device
        )
        mil_loss = 0.0
        pool_logits = []
        for i, (hm, feat) in enumerate(zip(heatmap_list, feature_list)):
            pool_logit = self.mil_head(feat, hm)
            pool_logits.append(pool_logit)
            pos_weight = (
                per_sample_weights[i:i + 1]
                if per_sample_weights is not None
                else None
            )
            mil_loss = mil_loss + F.binary_cross_entropy_with_logits(
                pool_logit, has_defect[i:i + 1], pos_weight=pos_weight,
            )

        return mil_loss / len(heatmap_list), torch.cat(pool_logits, dim=0)

    @torch.no_grad()
    def zeroshot_mil_logits(self, precomputed_embeds, precomputed_grid,
                            dim_indices, lang_ids, lang_mask):
        """
        零样本 MIL 打分: 用任意标签文本 (含训练集未注册的标签) 生成热图并池化。

        tag_query_mode="text" 时 query 来自文本，因此标签不需要出现在
        TAG_TO_INDEX 里；这是该模块相对 embedding 查表的核心能力。

        返回 [B] 的 has_defect logits。
        """
        if self.lang_encoder is None:
            raise RuntimeError(
                "零样本 MIL 打分要求 tag_query_mode=text; "
                "embedding 模式无法为未注册标签构造 query"
            )
        _, heatmap_list, feature_list, _, _ = self._build_evidence(
            inputs=None,
            precomputed_embeds=precomputed_embeds,
            precomputed_grid=precomputed_grid,
            dim_indices=dim_indices,
            tag_indices=None,
            lang_ids=lang_ids,
            lang_mask=lang_mask,
        )
        logits = [
            self.mil_head(feat, hm)
            for hm, feat in zip(heatmap_list, feature_list)
        ]
        return torch.cat(logits, dim=0)

    def forward(self, inputs, labels, scores, score_idx=None,
                precomputed_embeds=None, precomputed_grid=None,
                dim_indices=None, tag_indices=None,
                lang_ids=None, lang_mask=None,
                teacher_F4=None, teacher_attr_logits=None, teacher_total=None,
                kd_weight=0.0):
        attention_mask = inputs['attention_mask']

        (evidence_tokens_list, heatmap_list, feature_list,
         scale_weight_list, lang_query) = self._build_evidence(
            inputs, precomputed_embeds, precomputed_grid, dim_indices, tag_indices,
            lang_ids, lang_mask,
        )

        expert_evidence, router_weights = self._route_expert_evidence(
            teacher_F4, heatmap_list, lang_query, tag_indices=tag_indices,
        )

        teacher_total_norm = None
        if teacher_total is not None:
            teacher_total_norm = teacher_total

        inputs_embeds = self._replace_image_placeholders(inputs, evidence_tokens_list)

        decoder_outputs = self.qwen(
            input_ids=inputs['input_ids'],
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )

        pred_logits = decoder_outputs.logits
        last_hidden = decoder_outputs.hidden_states[-1]

        if score_idx is None:
            score_idx = self._score_mask_from_labels(labels)
        attr_logits, pred_total = self._score_from_hidden(
            last_hidden, score_idx,
            expert_evidence=expert_evidence,
            teacher_total=teacher_total_norm,
        )

        pred_scores = self.score_head.decode_scores_from_outputs(attr_logits, pred_total)

        shift_logits = pred_logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        mil_loss, mil_logits = self._mil_supervision(
            heatmap_list, feature_list, scores, tag_indices=tag_indices
        )

        loss, loss_dict = self.criterion(
            shift_logits, shift_labels,
            attr_logits, scores[:, 1:2],
            pred_total, scores[:, 0],
            mil_loss,
        )

        loss_kd = torch.tensor(0.0, device=loss.device, dtype=loss.dtype)
        if kd_weight > 0.0 and teacher_attr_logits is not None:
            if teacher_attr_logits.dim() == 3 and teacher_attr_logits.size(1) > attr_logits.size(1):
                if dim_indices is None:
                    raise ValueError(
                        "teacher_attr_logits 是多属性但未传入 dim_indices, 无法 KD"
                    )
                teacher_idx_table = torch.tensor(
                    self.STUDENT_CHANNEL_TO_TEACHER_INDEX,
                    dtype=torch.long, device=attr_logits.device,
                )
                dim_idx_t = teacher_idx_table.index_select(0, torch.as_tensor(
                    dim_indices, dtype=torch.long, device=attr_logits.device,
                ))
                t_logits = teacher_attr_logits.index_select(1, dim_idx_t).squeeze(1)
            else:
                t_logits = teacher_attr_logits
            s_logits = attr_logits.squeeze(1)
            student_log_prob = F.log_softmax(s_logits.float(), dim=-1)
            teacher_log_prob = F.log_softmax(t_logits.float(), dim=-1)
            kd_attr = F.kl_div(student_log_prob, teacher_log_prob, reduction='batchmean', log_target=True)
            loss_kd = kd_attr

        if teacher_total is not None and pred_total.size(0) == teacher_total.size(0):
            kd_total = F.mse_loss(pred_total.float(), teacher_total.float())
            loss_kd = loss_kd + kd_total

        if kd_weight > 0.0 and loss_kd.requires_grad:
            loss = loss + kd_weight * loss_kd

        loss_dict['pred_scores'] = pred_scores.detach()
        loss_dict['mil_heatmaps'] = self._pad_heatmaps(heatmap_list)
        loss_dict['mil_logits'] = mil_logits.detach()
        loss_dict['mil_scale_weights'] = torch.cat(scale_weight_list, dim=0).detach()
        loss_dict['loss_kd'] = loss_kd.detach()
        if expert_evidence is not None:
            loss_dict['expert_router_weights'] = router_weights.detach()
            gate = self.score_head.get_last_gate()
            if gate is not None:
                loss_dict['expert_gate'] = gate.detach()
        return loss, loss_dict

    @torch.no_grad()
    def generate(self, inputs, max_new_tokens=256, skip_score=False,
                 precomputed_embeds=None, precomputed_grid=None,
                 dim_indices=None, tag_indices=None,
                 lang_ids=None, lang_mask=None,
                 teacher_F4=None, teacher_total=None, **kwargs):
        was_training = self.training
        self.eval()

        input_ids = inputs['input_ids']
        attention_mask = inputs['attention_mask']

        evidence_tokens_list, heatmap_list, _, _, lang_query = self._build_evidence(
            inputs, precomputed_embeds, precomputed_grid,
            dim_indices, tag_indices, lang_ids, lang_mask,
        )

        expert_evidence, _ = self._route_expert_evidence(
            teacher_F4, heatmap_list, lang_query, tag_indices=tag_indices,
        )
        teacher_total_norm = None
        if teacher_total is not None:
            teacher_total_norm = teacher_total

        inputs_embeds = self._replace_image_placeholders(inputs, evidence_tokens_list)

        pred_scores = None
        if not skip_score:
            decoder_outputs = self.qwen(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
            )
            last_hidden = decoder_outputs.hidden_states[-1]

            score_idx = self._score_mask_from_input_ids(input_ids, attention_mask)
            attr_logits, pred_total = self._score_from_hidden(
                last_hidden, score_idx,
                expert_evidence=expert_evidence,
                teacher_total=teacher_total_norm,
            )
            pred_scores = self.score_head.decode_scores_from_outputs(attr_logits, pred_total)

        input_len = input_ids.size(1)

        eos_id = getattr(self.qwen.generation_config, "eos_token_id", None)
        if eos_id is None:
            eos_id = getattr(self.qwen.config, "eos_token_id", None)
        if isinstance(eos_id, (list, tuple)):
            pad_id = eos_id[0]
        else:
            pad_id = eos_id

        gen_kwargs = dict(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
        if pad_id is not None:
            gen_kwargs["pad_token_id"] = pad_id
        if eos_id is not None:
            gen_kwargs["eos_token_id"] = eos_id
        gen_kwargs.update(kwargs)

        generated_ids = self.qwen.generate(**gen_kwargs)

        if was_training:
            self.train()
        return generated_ids[:, input_len:], pred_scores