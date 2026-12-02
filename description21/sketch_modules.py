import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LanguageQueryEncoder(nn.Module):
    """
    把缺陷标签的语言文本编码成 tag query。

    旧实现用 nn.Embedding(25, 256) 把标签当作独立整数下标，25 个向量互不相关，
    且对未注册标签直接无法运行。这里改为对标签文本做 mask 加权平均池化后投影：

        text_embeds [B, L, text_dim] → masked mean → [B, text_dim]
                                     → proj → [B, tag_hidden_dim]

    query 因此是"文本的函数"而非"参数的函数"：语义相近的标签（同一部位、
    不同缺陷类型）在 query 空间里天然接近，未见过标签也能得到 query。

    池化用的文本 embedding 由调用方提供（来自冻结的 VLM 文本词表），
    本模块只训练 3584→256 这一层投影，保持语言语义来自预训练知识。
    """

    def __init__(self, text_dim, tag_hidden_dim=256, num_dimensions=0):
        super().__init__()
        self.proj_in = nn.Linear(text_dim, tag_hidden_dim)
        self.proj_out = nn.Linear(tag_hidden_dim, tag_hidden_dim)
        self.act = nn.GELU()
        self.tag_hidden_dim = tag_hidden_dim
        self.dim_embedding = (
            nn.Embedding(num_dimensions, tag_hidden_dim) if num_dimensions > 0 else None
        )

    def forward(self, text_embeds, text_mask=None, dim_index=None):
        """
        text_embeds: [B, L, text_dim] 标签文本的 token embedding
        text_mask:   [B, L]  1 = 有效 token, 0 = padding; None 时全 1
        dim_index:   [B] long, 可选; 传入时叠加维度先验向量
        """
        if text_mask is None:
            pooled = text_embeds.mean(dim=1)
        else:
            mask = text_mask.to(text_embeds.dtype).unsqueeze(-1)
            denom = mask.sum(dim=1).clamp_min(1.0)
            pooled = (text_embeds * mask).sum(dim=1) / denom

        query = self.proj_out(self.act(self.proj_in(pooled)))

        if self.dim_embedding is not None and dim_index is not None:
            dim_ids = torch.as_tensor(
                dim_index, device=query.device, dtype=torch.long
            ).reshape(-1)
            if dim_ids.numel() == 1 and query.size(0) > 1:
                dim_ids = dim_ids.expand(query.size(0))
            # 负值是"未提供维度"的哨兵, 用 0 号向量占位避免索引越界
            valid = dim_ids >= 0
            safe_ids = torch.where(valid, dim_ids, torch.zeros_like(dim_ids))
            dim_vec = self.dim_embedding(safe_ids) * valid.unsqueeze(-1).to(query.dtype)
            query = query + dim_vec

        return query


class MILModule(nn.Module):
    """
    多实例学习(MIL)模块包含 4 个物理维度基础通道
    (构图、明暗、质感、结构)，并以 tag query 生成条件化热图。

    消融实验(Desc2 vs Desc12)证明 3-level 多尺度金字塔在 1339 张素描数据集上
    引入噪声 > 收益，故采用 Desc14 简化架构：单尺度 native patch grid，
    tag query 与 patch key 点积调制各维度 logit，sigmoid 得热图。

    tag query 有两种来源 (tag_query_mode):
      - "embedding": 旧路径, nn.Embedding(num_tags, tag_hidden_dim) 查表
      - "text":      新路径, 由 LanguageQueryEncoder 从标签文本编码得到，
                     forward 时通过 lang_query 参数传入
    """

    QUERY_MODES = ("embedding", "text")

    def __init__(self, in_channels, num_tags=25, tag_hidden_dim=256,
                 tag_query_mode="embedding"):
        super().__init__()
        if tag_query_mode not in self.QUERY_MODES:
            raise ValueError(
                f"tag_query_mode 必须是 {self.QUERY_MODES} 之一, 实际为 {tag_query_mode!r}"
            )
        self.tag_query_mode = tag_query_mode
        self.conv = nn.Conv2d(in_channels, 4, kernel_size=1)
        self.tag_key = nn.Conv2d(in_channels, tag_hidden_dim, kernel_size=1, bias=False)
        self.tag_query = nn.Embedding(num_tags, tag_hidden_dim)
        self.tag_hidden_dim = tag_hidden_dim
        self.activation = nn.Sigmoid()
        nn.init.zeros_(self.conv.weight)
        with torch.no_grad():
            self.conv.bias.copy_(self.conv.bias.new_tensor([1.5, 2.0, 2.5, 2.2]))

    def forward(self, patch_features):
        _d = self.conv.weight.dtype
        if patch_features.dtype != _d:
            patch_features = patch_features.to(_d)
        heatmaps = self.conv(patch_features)
        return self.activation(heatmaps)

    def conditioned_heatmap(self, patch_features, dimension_channel, tag_index,
                            lang_query=None):
        """Build a tag-specific heatmap (单尺度 native grid)."""
        heatmap, _ = self.single_scale_heatmap(
            patch_features,
            dimension_channel=dimension_channel,
            tag_index=tag_index,
            lang_query=lang_query,
        )
        return heatmap

    def single_scale_heatmap(self, patch_features, dimension_channel=None, tag_index=None,
                             lang_query=None):
        """Return native-grid heatmap. Desc14 简化架构: 单尺度, 无多尺度路由."""
        _d = self.conv.weight.dtype
        if patch_features.dtype != _d:
            patch_features = patch_features.to(_d)

        batch_size, _, height, width = patch_features.shape
        if dimension_channel is not None and not 0 <= int(dimension_channel) < 4:
            raise ValueError(f"dimension_channel must be in [0, 3], got {dimension_channel}")

        if lang_query is not None:
            if lang_query.dim() != 2 or lang_query.size(0) != batch_size:
                raise ValueError(
                    f"lang_query 形状应为 [{batch_size}, {self.tag_hidden_dim}], "
                    f"实际为 {tuple(lang_query.shape)}"
                )
            tag_queries = lang_query.to(patch_features.dtype)
        elif tag_index is None:
            tag_queries = patch_features.new_zeros(batch_size, self.tag_hidden_dim)
        else:
            tag_indices = torch.as_tensor(
                tag_index, device=patch_features.device, dtype=torch.long
            ).reshape(-1)
            if tag_indices.numel() == 1 and batch_size > 1:
                tag_indices = tag_indices.expand(batch_size)
            if tag_indices.numel() != batch_size:
                raise ValueError(
                    f"tag_index batch size {tag_indices.numel()} does not match "
                    f"patch batch size {batch_size}"
                )
            tag_queries = self.tag_query(tag_indices).to(patch_features.dtype)

        has_tag_query = lang_query is not None or tag_index is not None

        scale_logits = self.conv(patch_features)
        if dimension_channel is None:
            scale_logits = scale_logits.mean(dim=1, keepdim=True)
        else:
            scale_logits = scale_logits[:, int(dimension_channel):int(dimension_channel) + 1]

        if has_tag_query:
            patch_keys = self.tag_key(patch_features)
            query = tag_queries.view(batch_size, self.tag_hidden_dim, 1, 1)
            tag_logits = (patch_keys * query).sum(dim=1, keepdim=True)
            scale_logits = scale_logits + tag_logits / (self.tag_hidden_dim ** 0.5)

        fused_logits = scale_logits
        scale_weights = fused_logits.new_ones(batch_size, 1)

        return self.activation(fused_logits), scale_weights

    def multiscale_heatmap(self, patch_features, dimension_channel=None, tag_index=None,
                           lang_query=None):
        """Backward-compat alias for single_scale_heatmap (Desc14 无多尺度)."""
        return self.single_scale_heatmap(
            patch_features, dimension_channel=dimension_channel,
            tag_index=tag_index, lang_query=lang_query,
        )


class MILPoolingHead(nn.Module):
    """
    MIL 监督头 (A 方案: 单标签二分类)。

    每个训练样本只问一个原子缺陷标签是否存在 (has_defect ∈ {0,1})。
    热力图加权池化出一个向量, 接一个 logit 用 BCE 监督。

    这样梯度路径是:
        BCE loss → pool logit linear → 加权 patch 均值 → heatmap weights
        → MILModule.conv / tag_key (最终靶区)

    热力图必须真正聚焦于目标标签所对应的局部区域才能降低 loss，
    退化成常数的策略在这里不再奏效。
    """

    def __init__(self, in_channels):
        super().__init__()
        self.pool_dim = 256
        self.pool_proj = nn.Linear(in_channels, self.pool_dim)
        # 输出单个 logit, 用 BCEWithLogitsLoss 监督 has_defect
        self.pool_logit = nn.Linear(self.pool_dim, 1)

    def forward(self, patch_2d, heatmaps):
        _d = self.pool_proj.weight.dtype
        if patch_2d.dtype != _d:
            patch_2d = patch_2d.to(_d)
        if heatmaps.dtype != _d:
            heatmaps = heatmaps.to(_d)

        B, C, H, W = patch_2d.shape
        patches = patch_2d.view(B, C, H * W).transpose(1, 2)  # [B, N, C]

        # 训练路径传入 tag 条件化的单通道热图；mean 保持外部回退热图的兼容性。
        hm_flat = heatmaps.view(B, -1, H * W).mean(dim=1, keepdim=True).transpose(1, 2)

        # 归一化加平滑项, 防止负样本 (has_defect=0) 的热力图全压到 0 附近时
        # 被 Softmax-like 分母塌缩强行放大成总和 1 的分布, 把"整体无响应"
        # 变成"挑了一个最强噪声点"。加 1.0 平滑:
        #   - sum ≈ 0 时分母 ≈ 1, hm_flat ≈ 0, 负样本保持低 pooled 值
        #   - sum >> 1 时退化回原来的归一化
        hm_flat = hm_flat / (hm_flat.sum(dim=1, keepdim=True) + 1.0)

        pooled = (patches * hm_flat).sum(dim=1)  # [B, C]
        return self.pool_logit(torch.tanh(self.pool_proj(pooled))).squeeze(-1)  # [B]


class EvidenceProjector(nn.Module):
    def __init__(self, in_channels, out_channels=3584):
        """
        将 MIL 过滤后的 Patch 特征映射到 Qwen Decoder 接受的维度
        """
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_channels, 2048),
            nn.GELU(),
            nn.Linear(2048, out_channels)
        )

    def forward(self, pooled_features):
        _d = self.proj[0].weight.dtype
        if pooled_features.dtype != _d:
            pooled_features = pooled_features.to(_d)
        return self.proj(pooled_features)


class ScorePositionSelector(nn.Module):
    """
    评分位置选择器: 按索引取每个样本的单个位置隐状态, 不做任何池化。

    原实现取 decoder 最后一个位置的 hidden state ([B, -1, :])。训练时"最后一位"是
    target_text 的最后一个字 —— 评分头能看到答案原文; 推理时只喂了 prompt,
    同一行代码取到的是 prompt 末尾。两者既是完全不同的分布, 又构成信息泄漏,
    验证集评分被系统性高估。

    现在改为固定取"assistant 头之后第一个 token"那一个位置。在因果注意力下,
    该位置只能看到 system/user 与图像, 看不到答案, 因此训练 forward 和
    推理 generate 拿到的是同一个量, 指标不再虚高。

    额外好处: 该位置不参与任何跨样本的 softmax 或集合运算, batch_size 变化
    (含 batch=1) 不会改变它的取值。

    score_idx: [B] long, 每个样本用于评分的 token 位置 (已保证在 [0, L) 内)
    """

    def forward(self, hidden_states, score_idx):
        _d = hidden_states.dtype
        B = hidden_states.size(0)
        idx = score_idx.to(hidden_states.device)
        gather_idx = idx.view(B, 1, 1).expand(B, 1, hidden_states.size(-1))
        return hidden_states.gather(1, gather_idx).squeeze(1).to(_d)


class ExpertEvidenceRouter(nn.Module):
    """
    把 SGIN 教师的空间特征图按"学生自己认为该看哪里"读成一个 2048 维向量。

    为什么需要路由而不是直接拼接:
        SGIN 只被监督到 4 个属性分, 从未见过 25 个原子缺陷标签, 也从未做过定位。
        它的 F4 [2048,7,7] 是一张"属性美学"的地图, 不含缺陷语义。直接把全局池化
        后的特征拼到评分头上, 学生拿不到任何"这个缺陷在画面哪里"的信息; 而正是
        这个信息构成了本设计与普通特征拼接的区别。所以读出位置必须由学生给出。

    两路定位, 在对数空间相加后做一次 softmax:
        A. 热图路: 学生的 tag 条件化热图 [1,16,16] → 自适应池化到 7×7 → log
           这一路有直接自监督 (MIL 的 BCE 只回传到热图), 是可靠的那一路。
        B. query 路: 标签文本 query [256] 与 F4 的 key [49,256] 做点积
           这一路没有任何直接监督, 但它是可微的、且与热图互补: 热图依赖
           dimension 通道先验, query 依赖标签语义, 两者失效模式不同。
        两路取 log 后相加再 softmax 等价于"按交集加权", 任一路整体失效时
        另一路仍能主导, 不会像直接相加那样被其中一路的尺度吞掉。

    返回值:
        evidence [B, 2048]  路由后的教师证据
        weights  [B, 49]    路由分布, 用于可视化与消融
    """

    def __init__(self, teacher_dim=2048, out_dim=1024, query_dim=256,
                 teacher_grid=7, heatmap_eps=1e-6):
        super().__init__()
        self.teacher_dim = teacher_dim
        self.teacher_grid = teacher_grid
        self.heatmap_eps = heatmap_eps

        self.key_proj = nn.Linear(teacher_dim, query_dim, bias=False)
        self.value_proj = nn.Linear(teacher_dim, out_dim)
        # 可学习的温度, 初值让 query 路的 logit 与 log 热图量级接近
        self.tau = nn.Parameter(torch.tensor(1.0))
        self.out_norm = nn.LayerNorm(out_dim)

    def forward(self, teacher_F4, tag_query=None, student_heatmap=None):
        """
        teacher_F4:     [B, 2048, 7, 7]  或 [B, 49, 2048]
        tag_query:      [B, 256] 来自 LanguageQueryEncoder, 可为 None (纯热图路)
        student_heatmap:[B, 1, H, W] 或 [B, H, W], 可为 None (纯 query 路)
        """
        B = teacher_F4.size(0)
        if teacher_F4.dim() == 4:
            _, C, H, W = teacher_F4.shape
            tokens = teacher_F4.flatten(2).transpose(1, 2)  # [B, N, 2048]
        else:
            tokens = teacher_F4
            C = tokens.size(-1)
            H = W = self.teacher_grid

        if C != self.teacher_dim:
            raise ValueError(
                f'教师特征维度 {C} 与 ExpertEvidenceRouter 期望的 {self.teacher_dim} 不一致'
            )

        route_terms = []

        if student_heatmap is not None:
            hm = student_heatmap
            if hm.dim() == 4:
                hm = hm[:, 0]  # [B, H, W]
            hm = hm.unsqueeze(1).to(tokens.dtype)          # [B, 1, H, W]
            hm = F.adaptive_avg_pool2d(hm, (H, W))         # [B, 1, 7, 7]
            hm = hm.flatten(1).clamp_min(self.heatmap_eps)  # [B, N]
            route_terms.append(hm.log())

        if tag_query is not None:
            keys = self.key_proj(tokens.to(self.key_proj.weight.dtype))  # [B, N, 256]
            q = tag_query.to(keys.dtype).view(B, 1, -1)                   # [B, 1, 256]
            sim = (keys * q).sum(dim=-1) / math.sqrt(keys.size(-1))       # [B, N]
            route_terms.append(sim * self.tau)

        if not route_terms:
            raise ValueError('tag_query 与 student_heatmap 不能同时为 None')

        logits = route_terms[0]
        for term in route_terms[1:]:
            logits = logits + term
        weights = torch.softmax(logits, dim=-1)

        target_dtype = self.value_proj.weight.dtype
        evidence = torch.einsum('bn,bnd->bd', weights.to(target_dtype), tokens.to(target_dtype))
        evidence = self.out_norm(self.value_proj(evidence))
        return evidence, weights