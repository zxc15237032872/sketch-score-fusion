---
name: "model-debugger"
description: "Debugger for ML training issues in this sketch scoring project. Provides systematic troubleshooting for loss, metrics, MIL, and training pipeline problems. Invoke when training fails, loss doesn't decrease, metrics are abnormal, or errors occur."
---

# 模型调试规范 Skill

训练出现异常时，按以下流程逐一排查。

## 一、快速检查表（按优先级）

### 第一步：冒烟测试通过了吗？

```bash
python smoke_test.py --vision-cache "$CACHE_PATH" --steps 3 --eval-batches 4
```

如果冒烟都没通过，不要碰正式训练——先修链路问题。

### 第二步：Loss 正常下降吗？

| 现象 | 可能原因 | 排查 |
|------|---------|------|
| loss_gen 不降 | lr 太高/太低、LoRA rank 不够 | 改 lr 到 3e-5 或 8e-5，lora_rank 升到 128 |
| loss_attr / loss_total 不降 | 评分头在多任务中梯度太弱 | 检查 lambda 权重，当前 lambda_attr=1.5、lambda_total=0.5 |
| loss_mil 不降 | tag query 初始化不好、pos_weight 失衡 | 检查 mil_tag_pos_weights.json，极稀有 tag 的 weight 可能需调整 |
| loss 震荡剧烈 | lr 太高、batch_size 太小 | 确认 lr=5e-5，batch_size=8 |
| loss 直接 NaN | gradient 爆炸、数值溢出 | 加 gradient clipping，检查 lr 是否写错 |

### 第三步：MIL 热图正常吗？

| 现象 | 可能原因 | 排查 |
|------|---------|------|
| 热图全零/常数图 | MIL 无监督信号、+1.0 平滑项被误删 | 确认归一化公式：`hm_flat / (sum + 1.0)` |
| 热图熵趋近 0 | MILPoolingHead 只盯一个噪声点 | 检查 pos_weight 是否合理，负样本比例 |
| 所有 tag 热图一样 | tag query 学塌了 | 检查 LanguageQueryEncoder 梯度是否流通 |
| 热图形状不对 [B,H,W] 而非 [B,1,H,W] | 维度聚合错误 | 检查 squeeze/unsqueeze 操作 |

### 第四步：Vision Cache 对吗？

| 现象 | 可能原因 | 排查 |
|------|---------|------|
| cache 加载报 shape mismatch | 用了旧 cache、模型换了 | 重新跑 extract_vision_features.py |
| cache 里图片不全 | CSV 有新图未包含 | 检查 cache 的图片名集合 vs CSV |
| `<|image_pad|>` 展开数量错 | merger patch token 数变了 | 检查 vision_grid_thw，应该是 [1, 16, 16] |

## 二、常见错误与修复

### 2.1 "tags_to_indices" 报错

```
KeyError: '耳朵结构把控不准'
```

**原因**: `tag_query_mode=embedding` 模式下用了未见过的标签。

**修复**: 切换到 `--tag-query-mode text`，或确保训练集包含所有 25 个 tag。

### 2.2 Checkpoint 加载报形状不匹配

```
RuntimeError: size mismatch for xxx
```

**原因**: 不同 `tag_query_mode`、不同 LoRA rank、不同 lambda 权重的 checkpoint 混用。

**修复**: 不要混。每次换了 `tag_query_mode` 或 `lora_rank`，重新训练，不要加载旧 custom_heads.pt。

### 2.3 Val 指标 NaN

**原因**: 同图 `target_total` 在 CSV 中值冲突。

**修复**: 检查 CSV 是否同图多 tag 的总分不一致，数据清洗。

### 2.4 训练启动即爆显存

**原因**: batch_size 太大、LoRA rank 太高、开了 gradient checkpointing 之外的东西。

**修复**: batch_size 降到 4 或 2，lora_rank 保持 64，确保 gradient_checkpointing 开启。

### 2.5 梯度全 None

**原因**: 冻结了不该冻结的层、loss 没有连到可训练参数。

**修复**: 检查 LoRA 层是否正确注入、LanguageQueryEncoder 两层投影是否 requires_grad=True。

## 三、性能优化清单（有显存才用）

| 优化 | 开关/参数 | 前置验证 |
|------|----------|---------|
| Flash Attention 2 | `attn_implementation="flash_attention_2"` | 检查 flash-attn 是否装了 |
| 关闭 gradient checkpointing | 确保 GPU 显存 ≥ 需要 | 短 smoke 后再全训练 |
| logits_to_keep | 只计算答案 token 的 logits | Transformers 版本是否支持 |
| 增大 batch_size | 从 8 提到 16 | 显存是否够 |
| 增大 lr | 从 5e-5 提到 8e-5 或 1e-4 | loss 是否震荡 |

## 四、调试日志开关

```bash
# 快速调参，跳过耗时评估
python train_stage1.py \
    --vision-cache "$CACHE_PATH" \
    --skip-train-eval \
    --gen-eval-batches 0 \
    --dump-gen-batches 0
```

只看 Val 前向评分，省去 Train eval、文本生成、预测导出，完整 epoch 从 ~5 小时降到 ~20 分钟。