import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights
import math


class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(GraphConvolution, self).__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, input, adj):
        support = torch.matmul(input, self.weight)
        output = torch.matmul(adj, support)
        if self.bias is not None:
            return output + self.bias
        return output


class DynamicAttributeGraph(nn.Module):
    def __init__(self, feature_dim, num_nodes):
        super(DynamicAttributeGraph, self).__init__()
        self.num_nodes = num_nodes
        self.query = nn.Linear(feature_dim, feature_dim // 4)
        self.key = nn.Linear(feature_dim, feature_dim // 4)

        mask = torch.eye(num_nodes)
        mask[0, :] = 1.0
        mask[:, 0] = 1.0

        self.register_buffer('star_mask', mask)

    def forward(self, x):
        B, N, C = x.size()
        q = self.query(x)
        k = self.key(x)

        attn = torch.matmul(q, k.transpose(-2, -1))
        attn = attn / math.sqrt(C // 4)

        attn = attn.masked_fill(self.star_mask == 0, -1e9)
        adj = F.softmax(attn, dim=-1)

        identity = torch.eye(N, device=x.device).unsqueeze(0)
        adj = (adj + identity) / 2

        return adj


class AttributeAestheticsGraphGCN(nn.Module):
    def __init__(self, feature_dim, num_nodes):
        super(AttributeAestheticsGraphGCN, self).__init__()
        self.adj_learner = DynamicAttributeGraph(feature_dim, num_nodes)
        self.gc1 = GraphConvolution(feature_dim, feature_dim)
        self.gc2 = GraphConvolution(feature_dim, feature_dim)
        self.relu = nn.ReLU()

    def forward(self, global_feat, attr_feats):
        x = torch.stack([global_feat] + attr_feats, dim=1)
        dynamic_adj = self.adj_learner(x)
        identity = x
        x = self.relu(self.gc1(x, dynamic_adj))
        x = self.relu(self.gc2(x, dynamic_adj))
        return x + identity


class SGINet(nn.Module):
    """
    Star-shaped Graph Interaction Network (SGINet) with Parallel Fusion
    """

    def __init__(self, pretrained=True):
        super(SGINet, self).__init__()

        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = resnet50(weights=weights)

        old_w = self.backbone.conv1.weight
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            self.backbone.conv1.weight.copy_(old_w.mean(dim=1, keepdim=True))

        for param in self.backbone.parameters():
            param.requires_grad = True

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.fusion_fc = nn.Sequential(
            nn.Linear(1024 + 2048, 2048),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.backbone_dim = 2048
        self.reasoning_dim = 512
        self.attr_names = ['artistic_infectivity', 'composition', 'details_and_texture', 'light', 'structure']

        self.vaan_layers = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(self.backbone_dim, self.reasoning_dim),
                nn.BatchNorm1d(self.reasoning_dim),
                nn.ReLU(),
                nn.Dropout(0.3)
            ) for name in self.attr_names
        })

        self.global_proj = nn.Sequential(
            nn.Linear(self.backbone_dim, self.reasoning_dim),
            nn.ReLU()
        )

        self.aag = AttributeAestheticsGraphGCN(feature_dim=self.reasoning_dim, num_nodes=6)

        self.attr_heads = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(self.reasoning_dim, 256),
                nn.ReLU(),
                nn.Linear(256, 4)
            ) for name in self.attr_names
        })

        self.total_head = nn.Sequential(
            nn.Linear(self.reasoning_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def encode_image(self, x):
        """Return the native F4 map and refined graph nodes before scoring."""
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)

        l3 = self.backbone.layer3(x)
        l4 = self.backbone.layer4(l3)

        feat_l3 = torch.flatten(self.avgpool(l3), 1)
        feat_l4 = torch.flatten(self.avgpool(l4), 1)

        feat_cat = torch.cat([feat_l3, feat_l4], dim=1)

        feat_fused = self.fusion_fc(feat_cat)

        feat_global = self.global_proj(feat_fused)
        feat_attrs_list = [self.vaan_layers[name](feat_fused) for name in self.attr_names]

        refined_nodes = self.aag(feat_global, feat_attrs_list)

        return l4, refined_nodes

    def score_nodes(self, refined_nodes):
        """Score graph features with the original, checkpoint-compatible heads."""
        if refined_nodes.ndim != 3 or refined_nodes.shape[1:] != (6, self.reasoning_dim):
            raise ValueError("SGIN score_nodes expects [B,6,reasoning_dim]")

        refined_global = refined_nodes[:, 0, :]
        refined_attrs = refined_nodes[:, 1:, :]

        attrs_output = {}
        for i, name in enumerate(self.attr_names):
            attrs_output[name] = self.attr_heads[name](refined_attrs[:, i, :])

        total_score = self.total_head(refined_global)

        return total_score, attrs_output

    def forward(self, x):
        _, refined_nodes = self.encode_image(x)
        return self.score_nodes(refined_nodes)
