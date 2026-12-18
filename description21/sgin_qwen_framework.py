"""SGIN owns the final score heads; Qwen supplies descriptions and evidence.

The text path sees detached visual evidence from the live SGIN. Image scoring
uses the live graph, with bounded language feedback BEFORE the original heads.
This lets the image loss update SGIN once, while Qwen microbatch gradients are
replayed without retaining 25 language-model graphs or reusing SGIN's graph.
"""
from __future__ import annotations

import copy
from pathlib import Path

from PIL import Image
import torch
from torch import nn

from grounded_two_pass_framework import GroundedTwoPassCollaborativeFramework
from sgin_teacher import ATTR_ORDER, build_transform, build_training_transform, normalize_image_key
from query_bridges import QFormerGraphFeedback, QFormerVisualPrompt, original_sgin_objective


class LanguageGraphFeedback(nn.Module):
    """Six language slots -> bounded updates to six native SGIN graph nodes."""

    def __init__(self, d_vl, d_sgin, hidden_dim=256, strength=0.1):
        super().__init__()
        self.strength = float(strength)
        self.projection = nn.Sequential(nn.LayerNorm(d_vl), nn.Linear(d_vl, hidden_dim),
                                        nn.GELU(), nn.Linear(hidden_dim, d_sgin))
        nn.init.zeros_(self.projection[-1].weight)
        nn.init.zeros_(self.projection[-1].bias)

    def forward(self, language_slots, graph_nodes):
        if language_slots.ndim == 2:
            language_slots = language_slots.unsqueeze(1).expand(-1, 6, -1)
        if language_slots.ndim != 3 or language_slots.shape[1] != 6:
            raise ValueError("Expected five attribute slots and one total slot")
        # Set slots: [attr0..4,total]; native SGIN graph: [global,attr0..4].
        language_slots = language_slots[:, [5, 0, 1, 2, 3, 4]]
        scale = graph_nodes.detach().float().square().mean(-1, keepdim=True).add(1e-6).sqrt()
        delta = self.strength * scale * torch.tanh(self.projection(language_slots))
        return graph_nodes + delta.to(graph_nodes.dtype), delta


class SGINQwenCollaborativeFramework(GroundedTwoPassCollaborativeFramework):
    """Live SGIN scoring, Qwen diagnosis, and feature-level bidirectional exchange."""

    def __init__(self, *, sgin_model, image_dir, language_feedback=True,
                 feedback_strength=0.1, baseline_loss_weight=0.2,
                 interaction_mode='qformer', qformer_hidden_dim=256, qformer_layers=12,
                 qformer_heads=8, qformer_cross_attention_freq=2, qformer_dropout=.1,
                 visual_bridge=True, sgin_attr_weight=1., sgin_total_weight=.02,
                 sgin_label_smoothing=.05, sgin_train_augmentation='none', freeze_sgin=False,
                 sgin_frozen_eval=False, freeze_sgin_backbone=False,
                 attribute_gated_feedback=False, sgin_graph_only=False, variant_seed=42, **kwargs):
        super().__init__(**kwargs)
        # No independently fitted score head on Qwen hidden states.
        del self.score_head, self.total_score_head
        if interaction_mode not in ('qformer', 'residual'):
            raise ValueError('interaction_mode must be qformer or residual')
        self.interaction_mode = interaction_mode
        self.architecture = f"sgin_qwen_{interaction_mode}_v2"
        if self.semantic_defect_head is not None:
            from semantic_defect import ARCH_SUFFIX
            self.architecture += ARCH_SUFFIX
        self.attribute_gated_feedback = bool(attribute_gated_feedback)
        if self.attribute_gated_feedback:
            if self.semantic_defect_head is None or interaction_mode != 'qformer':
                raise ValueError('属性门控方案要求Q-Former与语义缺陷监督')
            from followup_variants import GATED_SUFFIX
            self.architecture += GATED_SUFFIX
        self.score_source = "sgin.attr_heads+sgin.total_head"
        if list(sgin_model.attr_names) != list(ATTR_ORDER):
            raise ValueError("SGIN attribute order differs from the training targets")
        self.sgin = sgin_model
        # Immutable initialization baseline, evaluated on EXACTLY the same images.
        self.initial_sgin = copy.deepcopy(sgin_model).requires_grad_(False).eval()
        self.freeze_sgin = bool(freeze_sgin)
        self.freeze_sgin_backbone = bool(freeze_sgin_backbone)
        self.sgin_graph_only = bool(sgin_graph_only)
        self.sgin_frozen_eval = bool(sgin_frozen_eval)
        if self.freeze_sgin and self.freeze_sgin_backbone:
            raise ValueError('冻结整个SGIN与只冻结ResNet互斥')
        if self.sgin_frozen_eval and not self.freeze_sgin:
            raise ValueError('SGIN固定eval模式要求冻结其全部参数')
        if self.sgin_graph_only and (self.freeze_sgin or self.freeze_sgin_backbone or self.sgin_frozen_eval):
            raise ValueError('SGIN图网络独立训练不能混用其他冻结范围')
        if self.freeze_sgin:
            self.sgin.requires_grad_(False)
        elif self.freeze_sgin_backbone:
            self.sgin.backbone.requires_grad_(False)
        elif self.sgin_graph_only:
            self.sgin.requires_grad_(False)
            self.sgin.aag.requires_grad_(True)
        # Keep the original training augmentation and dropout schedule. BN
        # statistics remain fixed below; eval predictions are deterministic.
        self.language_feedback = bool(language_feedback)
        self.baseline_loss_weight = float(baseline_loss_weight)
        self.sgin_attr_weight = float(sgin_attr_weight)
        self.sgin_total_weight = float(sgin_total_weight)
        self.sgin_label_smoothing = float(sgin_label_smoothing)
        if interaction_mode == 'qformer':
            settings = dict(hidden_dim=qformer_hidden_dim, layers=qformer_layers,
                            heads=qformer_heads, cross_attention_freq=qformer_cross_attention_freq,
                            dropout=qformer_dropout)
            # The feedback Q-Former reads ALL Tag tokens directly; no unused
            # SetTransformer decoder or independent Qwen score head is retained.
            del self.tag_set_aggregator
            self.feedback = QFormerGraphFeedback(self.d_sgin, self.d_vl,
                                                 strength=feedback_strength,
                                                 attribute_gated=self.attribute_gated_feedback,
                                                 gate_seed=variant_seed, **settings)
            self.soft_prompt_adapter = QFormerVisualPrompt(
                self.d_sgin, self.d_vl, self.num_prefix_tokens, enabled=visual_bridge, **settings)
        else:
            self.feedback = LanguageGraphFeedback(self.d_vl, self.d_sgin, strength=feedback_strength)
        self.image_dir = Path(image_dir)
        self.image_index = {normalize_image_key(p.name): p for p in self.image_dir.iterdir()
                            if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.webp')}
        self.image_transform = build_transform()
        if sgin_train_augmentation not in ('none', 'photometric', 'first_point'):
            raise ValueError('Unknown SGIN training augmentation')
        self.sgin_train_augmentation = sgin_train_augmentation
        self.training_image_transform = build_training_transform(
            horizontal_flip=sgin_train_augmentation == 'first_point')
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if hasattr(self, "initial_sgin"):
            self.initial_sgin.eval()
            # Image batch size one is supported; keep pretrained BN statistics.
            # BN affine weights and all other live SGIN parameters still train.
            for layer in self.sgin.modules():
                if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                    layer.eval()
            if getattr(self, 'sgin_frozen_eval', False):
                self.sgin.eval()
        return self

    @staticmethod
    def decode_scores(total, attrs):
        logits = torch.stack([attrs[name] for name in ATTR_ORDER], dim=1)
        return 1.0 + logits.float().sigmoid().sum(-1), total.float().reshape(-1), logits

    def prepare_sgin_evidence(self, image_names, device):
        images = []
        transform = (self.training_image_transform
                     if self.training and self.sgin_train_augmentation != 'none'
                     else self.image_transform)
        for name in image_names:
            path = self.image_index.get(normalize_image_key(name))
            if path is None:
                raise FileNotFoundError(f"SGIN image missing: {name}")
            with Image.open(path) as image:
                images.append(transform(image.convert('L')))
        images = torch.stack(images).to(device)
        f4, nodes = self.sgin.encode_image(images)
        base_attrs, base_total, base_logits = self.decode_scores(*self.sgin.score_nodes(nodes))
        evidence = {"f4": f4.detach(), "graph_nodes": nodes.detach(),
                    "sgin_scores": base_attrs.detach(), "score_nodes": nodes,
                    "base_attrs": base_attrs, "base_total": base_total,
                    "base_logits": base_logits}
        if not self.training:
            with torch.no_grad():
                ref_attrs, ref_total, _ = self.decode_scores(*self.initial_sgin(images))
            evidence.update(initial_attrs=ref_attrs, initial_total=ref_total)
        return evidence

    def aggregate_tag_features(self, tag_features, image_indices, num_images, score_evidence=None):
        if self.interaction_mode == 'residual':
            return super().aggregate_tag_features(tag_features, image_indices, num_images)
        if score_evidence is None or len(score_evidence['score_nodes']) != num_images:
            raise ValueError('Q-Former graph queries require matching live SGIN image nodes')
        nodes = score_evidence['score_nodes']
        if self.language_feedback:
            if self.attribute_gated_feedback:
                conditioned, _, weights = self.feedback(tag_features, image_indices, nodes,
                                                        score_evidence.get('tag_dimensions'))
            else:
                conditioned, _, weights = self.feedback(tag_features, image_indices, nodes)
        else:
            conditioned = nodes + tag_features.sum() * 0.
            weights = tag_features.new_zeros((len(tag_features), 6))
        return conditioned, weights

    def _score(self, image_features, score_evidence):
        if score_evidence is None or "score_nodes" not in score_evidence:
            raise ValueError("SGIN scoring requires the live image graph")
        nodes = score_evidence["score_nodes"]
        if self.interaction_mode == 'qformer':
            if image_features.shape != nodes.shape:
                raise ValueError('Q-Former must return six native SGIN graph features')
            delta = image_features - nodes
            nodes = image_features
        elif self.language_feedback:
            nodes, delta = self.feedback(image_features, nodes)
        else:
            # Preserve a zero language VJP for the replay/ablation interface.
            nodes = nodes + image_features.sum() * 0.0
            delta = torch.zeros_like(nodes)
        # BF16 has 0.5-point spacing around a total score of 80. Keep the native
        # score heads in FP32 even when the Qwen/aggregation path uses autocast.
        with torch.autocast(device_type=nodes.device.type, enabled=False):
            attrs, total, logits = self.decode_scores(*self.sgin.score_nodes(nodes.float()))
        return attrs, total, logits, delta

    def predict_image_scores(self, image_features, score_evidence=None):
        attrs, total, _, _ = self._score(image_features, score_evidence)
        return attrs, total

    def predict_image_outputs(self, image_features, score_evidence=None):
        attrs, total, logits, delta = self._score(image_features, score_evidence)
        hard = 1 + (logits.float().clamp(-12., 12.).sigmoid() > .5).sum(-1)
        output = {'attributes': attrs, 'total': total, 'ordinal_attributes': hard,
                  'feedback_norm': delta.float().square().mean((1, 2)).sqrt()}
        if self.attribute_gated_feedback:
            output['attribute_gates'] = (self.feedback.last_attribute_gates
                                         * self.feedback.last_attribute_active).squeeze(-1)
            output['attribute_feedback_active'] = self.feedback.last_attribute_active.squeeze(-1)
        return output

    def compute_image_score_loss(self, tag_features, image_indices, num_images,
                                 gt_scores, gt_total_scores, teacher_scores=None,
                                 score_evidence=None):
        features, attention = self.aggregate_tag_features(tag_features, image_indices, num_images,
                                                           score_evidence=score_evidence)
        attrs, total, logits, delta = self._score(features, score_evidence)
        objective = dict(attr_weight=self.sgin_attr_weight, total_weight=self.sgin_total_weight,
                         smoothing=self.sgin_label_smoothing)
        score_loss, attr_loss, total_loss = original_sgin_objective(
            logits, total, gt_scores, gt_total_scores, **objective)
        base_loss, _, _ = original_sgin_objective(score_evidence['base_logits'],
                                                 score_evidence['base_total'], gt_scores,
                                                 gt_total_scores, **objective)
        regularization = delta.float().square().mean()
        loss = score_loss + self.baseline_loss_weight * base_loss + 0.001 * regularization
        return loss, {"loss_sgin_attr_ordinal": attr_loss, "loss_sgin_total_mse": total_loss,
                      "loss_sgin_unconditioned": base_loss, "loss_feedback_reg": regularization}, attrs, total, attention
