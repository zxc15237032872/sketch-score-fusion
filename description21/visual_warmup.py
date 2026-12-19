"""Visual-only SGIN/Tag warmup. No language model, A/B bridge or text objective."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from grounded_two_pass_framework import DensePatchGraphEvidenceRouter
from third_party.set_transformer import SAB

ARCHITECTURE = 'sgin_tag_visual_warmup_v1'
TRANSFER_PARTS = ('sgin', 'patch_projector', 'patch_position_embeddings',
                  'patch_context', 'evidence_router', 'tag_defect_head')


def tag_query(dimension, tag):
    # Exact existing prepare_tag_microbatch wording; no image labels or captions.
    return (f'当前 Tag 查询：维度={dimension}；标签={tag}。'
            '请直接从完整空间 Patch 网格与 SGIN 语义图证据中选择相关证据进行核验。')


def tensor_digest(tensor):
    value = tensor.detach().cpu().contiguous()
    return hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def build_query_cache(model_dir, catalog):
    """Read only selected token rows from a safetensors embedding table.

    No from_pretrained language model, Transformer forward, LoRA, image caption,
    or full embedding matrix is instantiated. Static Qwen word vectors preserve
    the existing Tag-query interface for later transfer.
    """
    from safetensors import safe_open
    from transformers import AutoTokenizer
    directory = Path(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    tokenizer.padding_side = 'left'
    queries = [tag_query(dim, tag) for dim, tag in catalog]
    encoded = tokenizer(queries, padding=True, return_tensors='pt')
    index = json.loads((directory / 'model.safetensors.index.json').read_text())
    keys = [k for k in index['weight_map'] if k.endswith('embed_tokens.weight')]
    if len(keys) != 1:
        raise ValueError('Cannot uniquely identify the frozen token embedding table')
    key = keys[0]
    shard = directory / index['weight_map'][key]
    ids = encoded['input_ids']
    unique, inverse = ids.unique(sorted=True, return_inverse=True)
    with safe_open(shard, framework='pt', device='cpu') as source:
        table = source.get_slice(key)
        rows = torch.cat([table[int(i):int(i) + 1] for i in unique.tolist()])
    # Existing Qwen training uses BF16 embeddings; FP32 retains their exact values.
    embeddings = rows.to(torch.bfloat16)[inverse].reshape(*ids.shape, -1).float()
    hashes = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
              for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json',
                           'model.safetensors.index.json') if (directory / name).is_file()}
    return {'architecture': ARCHITECTURE, 'catalog': list(catalog), 'queries': queries,
            'input_ids': ids, 'attention_mask': encoded['attention_mask'],
            'embeddings': embeddings, 'embedding_tensor_key': key,
            'embedding_shard': str(shard), 'embedding_rows_sha256': tensor_digest(rows),
            'query_embeddings_sha256': tensor_digest(embeddings), 'tokenizer_sha256': hashes,
            'qwen_transformer_loaded': False, 'qwen_transformer_forward_calls': 0}


class SGINTagWarmup(nn.Module):
    architecture = ARCHITECTURE

    def __init__(self, sgin, query_cache, d_sgin=512, d_f4=2048, heads=4, attention_dim=256):
        super().__init__()
        self.sgin = sgin.requires_grad_(False)
        self.sgin.aag.requires_grad_(True)
        self.catalog = [tuple(x) for x in query_cache['catalog']]
        self.register_buffer('query_embeddings', query_cache['embeddings'].float())
        self.register_buffer('query_attention_mask', query_cache['attention_mask'])
        self.patch_projector = nn.Sequential(nn.LayerNorm(d_f4), nn.Linear(d_f4, d_sgin),
                                             nn.GELU(), nn.LayerNorm(d_sgin))
        self.patch_position_embeddings = nn.Parameter(torch.empty(1, 49, d_sgin))
        nn.init.normal_(self.patch_position_embeddings, std=.02)
        self.patch_context = nn.Sequential(SAB(d_sgin, d_sgin, heads, ln=True),
                                            SAB(d_sgin, d_sgin, heads, ln=True))
        self.evidence_router = DensePatchGraphEvidenceRouter(
            d_sgin, self.query_embeddings.shape[-1], attention_dim)
        self.tag_defect_head = nn.Sequential(nn.LayerNorm(d_sgin), nn.Linear(d_sgin, 1))
        self.train()

    def train(self, mode=True):
        super().train(mode)
        if hasattr(self, 'sgin'):
            for layer in self.sgin.modules():
                if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                    layer.eval()
        return self

    def forward(self, images):
        if images.shape[0] != 1:
            raise ValueError('Authorized physical image batch size is one')
        f4, graph = self.sgin.encode_image(images)
        # No detach on graph: real has_defect BCE must reach sgin.aag.
        total, attributes = self.sgin.score_nodes(graph)
        logits = torch.stack([attributes[name] for name in self.sgin.attr_names], dim=1)
        scores = 1 + logits.sigmoid().sum(-1)
        patches = self.patch_projector(f4.flatten(2).transpose(1, 2))
        patches = self.patch_context(patches + self.patch_position_embeddings)
        count = len(self.catalog)
        routed = self.evidence_router(
            graph_nodes=graph.expand(count, -1, -1),
            patch_features=patches.expand(count, -1, -1),
            query_embeds=self.query_embeddings,
            sgin_scores=scores.detach().expand(count, -1),
            query_attention_mask=self.query_attention_mask)
        tag_logits = self.tag_defect_head(routed.fused_evidence).squeeze(-1)
        hard = 1 + (logits.clamp(-12, 12).sigmoid() > .5).sum(-1)
        return {'attributes': scores, 'attribute_logits': logits, 'ordinal_attributes': hard,
                'total': total.reshape(-1), 'tag_logits': tag_logits}


def tag_to_graph_gradient_audit(model, loss):
    gradients = torch.autograd.grad(loss, list(model.sgin.aag.parameters()),
                                    retain_graph=True, allow_unused=True)
    count = sum(g is not None for g in gradients)
    norm = sum(g.detach().float().square().sum() for g in gradients if g is not None).sqrt()
    if count != len(gradients) or not torch.isfinite(norm) or norm <= 0:
        raise RuntimeError('Tag BCE did not produce finite nonzero gradients in the SGIN graph')
    return {'tag_only_sgin_graph_gradient_tensors': count,
            'tag_only_sgin_graph_gradient_norm': float(norm)}
