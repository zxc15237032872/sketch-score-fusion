"""Task adapters around Salesforce's complete BLIP-2 Q-Former implementation.

This is NOT a reimplementation of cross-attention. Both bridges execute the
vendored BertModel/BertEncoder/BertLayer, including self-attention, periodic
cross-attention and query-specific feed-forward blocks. See UPSTREAM.json.
The bridges are randomly initialized; BLIP-2 pretrained weights are not implied.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from third_party.lavis_qformer.Qformer import BertConfig, BertModel


def build_qformer(hidden_dim=256, layers=12, heads=8, cross_attention_freq=2, dropout=.1):
    if min(hidden_dim, layers, heads, cross_attention_freq) <= 0 or hidden_dim % heads:
        raise ValueError('Invalid Q-Former dimensions or attention schedule')
    config = BertConfig(vocab_size=2, hidden_size=hidden_dim,
                        num_hidden_layers=layers, num_attention_heads=heads,
                        intermediate_size=4 * hidden_dim,
                        hidden_dropout_prob=dropout, attention_probs_dropout_prob=dropout,
                        add_cross_attention=True)
    config.encoder_width = hidden_dim
    config.cross_attention_freq = cross_attention_freq
    config.query_length = 6
    model = BertModel(config, add_pooling_layer=False)
    # Query-only mode does not call the word/position or text FFN branches.
    # Retain them in the complete upstream model, but exclude unused weights
    # from the optimizer; query-specific FFNs and both attentions remain live.
    model.embeddings.word_embeddings.requires_grad_(False)
    model.embeddings.position_embeddings.requires_grad_(False)
    for layer in model.encoder.layer:
        layer.intermediate.requires_grad_(False)
        layer.output.requires_grad_(False)
    return model


class QFormerVisualPrompt(nn.Module):
    """Tag-conditioned learned queries read all SGIN patches and graph nodes."""

    def __init__(self, d_sgin, d_vl, num_prefix_tokens, *, hidden_dim=256,
                 layers=12, heads=8, cross_attention_freq=2, dropout=.1, enabled=True):
        super().__init__()
        self.qformer = build_qformer(hidden_dim, layers, heads, cross_attention_freq, dropout)
        self.queries = nn.Parameter(torch.empty(1, num_prefix_tokens, hidden_dim))
        nn.init.normal_(self.queries, std=.02)
        self.query_condition = nn.Sequential(nn.LayerNorm(d_sgin), nn.Linear(d_sgin, hidden_dim))
        self.visual_projection = nn.Sequential(nn.LayerNorm(d_sgin), nn.Linear(d_sgin, hidden_dim))
        self.score_projection = nn.Linear(5, hidden_dim)
        self.memory_types = nn.Parameter(torch.zeros(3, hidden_dim))
        self.output_projection = nn.Linear(hidden_dim, d_vl)
        self.enabled = bool(enabled)

    def forward(self, fused_evidence, sgin_scores, *, graph_nodes=None, patch_features=None):
        if not self.enabled:
            return fused_evidence.new_zeros((len(fused_evidence), self.queries.shape[1],
                                             self.output_projection.out_features))
        if graph_nodes is None or patch_features is None:
            raise ValueError('Q-Former visual prompt requires the full live SGIN evidence')
        graph = self.visual_projection(graph_nodes) + self.memory_types[0]
        patches = self.visual_projection(patch_features) + self.memory_types[1]
        scores = self.score_projection((sgin_scores.float() - 3.) / 2.)[:, None] + self.memory_types[2]
        memory = torch.cat([graph, patches, scores], dim=1)
        queries = self.queries.expand(len(memory), -1, -1) + self.query_condition(fused_evidence)[:, None]
        output = self.qformer(query_embeds=queries, encoder_hidden_states=memory,
                              encoder_attention_mask=torch.ones(memory.shape[:2], device=memory.device),
                              use_cache=False, return_dict=True)
        return self.output_projection(output.last_hidden_state)


class QFormerGraphFeedback(nn.Module):
    """Native SGIN graph queries read the complete, image-isolated Tag bag.

    Memory tokens have no sequence-position embedding, so changing Tag order
    preserves predictions in eval mode. The full query transformer models
    attribute interactions; its zero-initialized output projection preserves
    the pretrained SGIN score at initialization.
    """

    def __init__(self, d_sgin, d_vl, *, hidden_dim=256, layers=12, heads=8,
                 cross_attention_freq=2, dropout=.1, strength=.1,
                 attribute_gated=False, gate_seed=42):
        super().__init__()
        self.qformer = build_qformer(hidden_dim, layers, heads, cross_attention_freq, dropout)
        self.node_projection = nn.Sequential(nn.LayerNorm(d_sgin), nn.Linear(d_sgin, hidden_dim))
        self.language_projection = nn.Sequential(nn.LayerNorm(d_vl), nn.Linear(d_vl, hidden_dim))
        self.node_roles = nn.Parameter(torch.empty(1, 6, hidden_dim))
        nn.init.normal_(self.node_roles, std=.02)
        self.output_projection = nn.Linear(hidden_dim, d_sgin)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)
        self.strength = float(strength)
        self.last_cross_layer = max(i for i in range(layers) if i % cross_attention_freq == 0)
        self.attribute_gate = None
        if attribute_gated:
            from followup_variants import make_attribute_gate
            self.attribute_gate = make_attribute_gate(d_sgin, gate_seed)

    def forward(self, tag_features, image_indices, graph_nodes, tag_dimensions=None):
        count = len(graph_nodes)
        if tag_features.ndim != 2 or image_indices.ndim != 1 or len(image_indices) != len(tag_features):
            raise ValueError('Expected Tag features [T,D] and image indices [T]')
        indices = image_indices.to(device=tag_features.device, dtype=torch.long)
        if count <= 0 or ((indices < 0) | (indices >= count)).any():
            raise ValueError('Invalid image indices for Q-Former feedback')
        positions = [(indices == i).nonzero(as_tuple=False).flatten() for i in range(count)]
        if any(not len(p) for p in positions):
            raise ValueError('Each image requires at least one Tag evidence token')
        bags = [tag_features.index_select(0, p) for p in positions]
        padded = pad_sequence(bags, batch_first=True)
        lengths = torch.tensor([len(p) for p in positions], device=tag_features.device)
        mask = torch.arange(padded.shape[1], device=padded.device)[None] < lengths[:, None]
        active = None
        if self.attribute_gate is not None:
            if tag_dimensions is None:
                raise ValueError('属性门控要求与Tag表征对齐的维度元数据')
            from followup_variants import attribute_memory_mask
            mask, active = attribute_memory_mask(positions, tag_dimensions, mask)
        memory = self.language_projection(padded)
        queries = self.node_projection(graph_nodes) + self.node_roles
        output = self.qformer(query_embeds=queries, encoder_hidden_states=memory,
                              encoder_attention_mask=mask.long(), output_attentions=True,
                              use_cache=False, return_dict=True)
        scale = graph_nodes.detach().float().square().mean(-1, keepdim=True).add(1e-6).sqrt()
        projected = self.output_projection(output.last_hidden_state)
        delta = self.strength * scale * projected.tanh()
        if self.attribute_gate is not None:
            gate = self.attribute_gate(torch.cat([graph_nodes, projected], dim=-1)).sigmoid()
            delta = delta * gate * active
            self.last_attribute_gates = gate.detach()
            self.last_attribute_active = active.detach()
        # Original implementation returns cache tuples for non-cross layers;
        # select an actual cross-attention layer, rather than the final tuple.
        attention = output.cross_attentions[self.last_cross_layer].mean(1)
        weights = tag_features.new_zeros((len(tag_features), 6))
        for i, p in enumerate(positions):
            weights = weights.index_copy(0, p, attention[i, :, :len(p)].transpose(0, 1).to(weights.dtype))
        return graph_nodes + delta.to(graph_nodes.dtype), delta, weights


def original_sgin_objective(logits, total, gt_scores, gt_totals, *,
                            attr_weight=1., total_weight=.02, smoothing=.05):
    """Match SGIN/train_eval.py: smoothed ordinal SUM + 0.02 * total MSE."""
    thresholds = torch.arange(4, device=logits.device).view(1, 1, 4)
    target = (thresholds < (gt_scores.long().unsqueeze(-1) - 1)).float()
    target = target * (1. - smoothing) + (1. - target) * smoothing
    ordinal = torch.nn.functional.binary_cross_entropy_with_logits(
        logits.float(), target, reduction='none').sum((1, 2)).mean()
    mse = torch.nn.functional.mse_loss(total.float().reshape(-1), gt_totals.float().reshape(-1))
    return attr_weight * ordinal + total_weight * mse, ordinal, mse
