"""Set Transformer adapters for ragged sketch evidence bags.

The complete author implementation is in third_party/set_transformer. These
adapters add image grouping and diagnostics; they do not replace ISAB/PMA/SAB
with an attention-pooling approximation. See RESEARCH_NOTES.md for provenance.
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
from torch import Tensor, nn

try:
    from .third_party.set_transformer import SetTransformer
except ImportError:
    from third_party.set_transformer import SetTransformer


class SetTransformerTagAggregator(nn.Module):
    """Ragged tag bags -> six score slots (five attributes, then total).

    Each image is encoded independently so no padding can enter the author's
    unmasked attention implementation. Tags have no sequence-position embedding:
    reordering a bag leaves its six outputs unchanged. The appeal slot reads the
    complete evidence set; it does not introduce an appeal defect label.
    """

    def __init__(self, d_vl: int, hidden_dim: int = 256,
                 num_heads: int = 4, num_inds: int = 16) -> None:
        super().__init__()
        if min(d_vl, hidden_dim, num_heads, num_inds) <= 0:
            raise ValueError("Set Transformer dimensions must be positive")
        if hidden_dim % num_heads:
            raise ValueError("set_hidden_dim must be divisible by set_num_heads")
        self.input_norm = nn.LayerNorm(d_vl)
        self.network = SetTransformer(
            dim_input=d_vl, num_outputs=6, dim_output=d_vl,
            num_inds=num_inds, dim_hidden=hidden_dim, num_heads=num_heads, ln=True,
        )
        self.output_norm = nn.LayerNorm(d_vl)

    def forward(self, tag_features: Tensor, image_indices: Tensor,
                num_images: int) -> Tuple[Tensor, Tensor]:
        if tag_features.ndim != 2 or image_indices.ndim != 1:
            raise ValueError("Expected tag_features [T,D] and image_indices [T]")
        if len(image_indices) != len(tag_features) or num_images <= 0:
            raise ValueError("Invalid tag grouping")
        indices = image_indices.to(device=tag_features.device, dtype=torch.long)
        if ((indices < 0) | (indices >= num_images)).any():
            raise ValueError("image_indices contains an out-of-range image")
        outputs = []
        weights = tag_features.new_zeros((len(tag_features), 6))
        for image_index in range(num_images):
            positions = (indices == image_index).nonzero(as_tuple=False).flatten()
            if not len(positions):
                raise ValueError(f"Image {image_index} has no tags")
            bag = self.input_norm(tag_features.index_select(0, positions)).unsqueeze(0)
            encoded = self.network.enc(bag)
            outputs.append(self.network.dec(encoded).squeeze(0))
            # PMA weights before the two decoder SABs: diagnostic evidence
            # weights, not a causal attribution of the final regressed score.
            pma = self.network.dec[0]
            mab = pma.mab
            q, k = mab.fc_q(pma.S), mab.fc_k(encoded)
            head_dim = mab.dim_V // mab.num_heads
            q_heads = torch.cat(q.split(head_dim, dim=2), dim=0)
            k_heads = torch.cat(k.split(head_dim, dim=2), dim=0)
            attention = torch.softmax(
                q_heads.bmm(k_heads.transpose(1, 2)) / math.sqrt(mab.dim_V), dim=-1
            ).mean(dim=0).transpose(0, 1)
            weights.index_copy_(0, positions, attention)
        return self.output_norm(torch.stack(outputs)), weights
