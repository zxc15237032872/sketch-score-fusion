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
from torch.nn import functional as F

from grounded_two_pass_framework import GroundedTwoPassCollaborativeFramework
from sgin_teacher import ATTR_ORDER, build_transform, normalize_image_key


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
                 feedback_strength=0.1, baseline_loss_weight=0.2, **kwargs):
        super().__init__(**kwargs)
        # No independently fitted score head on Qwen hidden states.
        del self.score_head, self.total_score_head
        self.architecture = "sgin_qwen_interaction_v1"
        self.score_source = "sgin.attr_heads+sgin.total_head"
        if list(sgin_model.attr_names) != list(ATTR_ORDER):
            raise ValueError("SGIN attribute order differs from the training targets")
        self.sgin = sgin_model
        # Immutable initialization baseline, evaluated on EXACTLY the same images.
        self.initial_sgin = copy.deepcopy(sgin_model).requires_grad_(False).eval()
        self.language_feedback = bool(language_feedback)
        self.baseline_loss_weight = float(baseline_loss_weight)
        self.feedback = LanguageGraphFeedback(self.d_vl, self.d_sgin,
                                              strength=feedback_strength)
        self.image_dir = Path(image_dir)
        self.image_index = {normalize_image_key(p.name): p for p in self.image_dir.iterdir()
                            if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.webp')}
        self.image_transform = build_transform()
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
        return self

    @staticmethod
    def decode_scores(total, attrs):
        logits = torch.stack([attrs[name] for name in ATTR_ORDER], dim=1)
        return 1.0 + logits.float().sigmoid().sum(-1), total.float().reshape(-1), logits

    def prepare_sgin_evidence(self, image_names, device):
        images = []
        for name in image_names:
            path = self.image_index.get(normalize_image_key(name))
            if path is None:
                raise FileNotFoundError(f"SGIN image missing: {name}")
            with Image.open(path) as image:
                images.append(self.image_transform(image.convert('L')))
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

    def _score(self, image_features, score_evidence):
        if score_evidence is None or "score_nodes" not in score_evidence:
            raise ValueError("SGIN scoring requires the live image graph")
        nodes = score_evidence["score_nodes"]
        if self.language_feedback:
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

    def compute_image_score_loss(self, tag_features, image_indices, num_images,
                                 gt_scores, gt_total_scores, teacher_scores=None,
                                 score_evidence=None):
        features, attention = self.aggregate_tag_features(tag_features, image_indices, num_images)
        attrs, total, logits, delta = self._score(features, score_evidence)
        thresholds = torch.arange(4, device=logits.device).view(1, 1, 4)
        ordinal_targets = (thresholds < gt_scores.float().unsqueeze(-1) - 1).float()
        attr_loss = F.binary_cross_entropy_with_logits(logits.float(), ordinal_targets)
        total_loss = F.smooth_l1_loss(total, gt_total_scores.float().reshape(-1))
        base_loss = (F.binary_cross_entropy_with_logits(score_evidence['base_logits'].float(), ordinal_targets)
                     + F.smooth_l1_loss(score_evidence['base_total'], gt_total_scores.float().reshape(-1)))
        regularization = delta.float().square().mean()
        loss = (self.loss_module.lambda_score * attr_loss
                + self.loss_module.lambda_total * total_loss
                + self.baseline_loss_weight * base_loss + 0.001 * regularization)
        return loss, {"loss_sgin_attr_ordinal": attr_loss, "loss_sgin_total": total_loss,
                      "loss_sgin_unconditioned": base_loss, "loss_feedback_reg": regularization}, attrs, total, attention
