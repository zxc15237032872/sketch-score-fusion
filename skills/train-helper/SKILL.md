---
name: "train-helper"
description: "Helper for ML training scripts in this sketch scoring project. Enforces training conventions, loss weights, and parameter defaults. Invoke when writing/modifying training code, config, or data pipeline."
---

# 训练脚本规范 Skill

本项目是素描多维度缺陷评估系统，采用 **双模型协作架构**：SGIN（ResNet50）负责精准评分，Qwen2.5-VL-7B 负责缺陷描述生成，两模型间通过融合交互模块交换信息。编写或修改训练相关代码时必须遵守以下规范。

## 一、架构设计（老师讨论确定，不可偏离）

### 1.1 双模型分工

| 模型 | 基座 | 职责 | 训练方式 |
|------|------|------|---------|
| **SGIN** | ResNet50（~25M） | 输出精准评分 | 全参数训练 + SketchSiam 100 epoch 自监督预训练 |
| **Qwen** | Qwen2.5-VL-7B | 生成缺陷描述文本 | LoRA 微调，Vision Encoder 冻结 |
| **融合模块** | 交互桥 | SGIN ↔ Qwen 双向信息交换 | 可训练，依赖两模型的中间特征 |

### 1.2 评分维度 vs 描述维度对齐规则

这是数据标注层面的**硬约束**，代码实现必须遵守：

```
评分端（SGIN 输出）              描述端（Qwen 输出）
──────────────────              ─────────────────
总分 total_score                 ❌ 无描述（分数不需要文字描述）
属性分（5 个，CSV 列名）：          缺陷描述（4 个 dimension）：
├── composition_score 构图     ├── 构图 tag 描述 ✅ 对应
├── light_score 明暗            ├── 明暗 tag 描述 ✅ 对应
├── texture_score 质感          ├── 质感 tag 描述 ✅ 对应
├── structure_score 结构        └── 结构 tag 描述 ✅ 对应
└── appeal_score 艺术感染力     ← ⚠️ 太主观，无 dimension 行、无 tag 描述
```

**关键约束**：
- 属性头必须覆盖完整 5 个评分维度（含 `appeal_score` 艺术感染力）
- 缺陷生成头只处理 4 个描述维度（**不生成艺术感染力的缺陷描述**）
- 艺术感染力维度**不参与** MIL 监督、**不参与**缺陷生成 loss
- Dataset 当前是按 dimension 只取 1 个 attr_score，新架构下 SGIN 属性头需要**同时读完整 5 个属性分列**
- 融合模块设计时要考虑这个 5 评分 vs 4 描述的维度不对齐

### 1.3 SGIN 预训练权重选择（已确定，**不可改**）

**结论：用 SketchSiam 100 epoch 素描域自监督预训练，不用 ImageNet。**

| 选项 | 数据源 | 素描域适配 | 效果（已知） | 决策 |
|------|--------|-----------|-------------|:----:|
| SketchSiam 100 epoch | 1 万+ 素描图对比学习 | ✅ 完美适配 | Total SROCC **0.8841** | ✅ **选这个** |
| ImageNet 预训练 | 120 万自然图 | ❌ 零适配 | 会明显下降 | ❌ 淘汰 |
| SketchSiam 预训练 + 40 step 微调 | 部分适配 | ⚠️ 中间态 | 不如完整训好的 | ❌ 淘汰 |

**两种 SGIN 使用模式对应的权重加载方式**：

```
模式 A：冻结 Teacher（sgin_teacher.py 离线缓存）
  → 直接加载【训练完成的完整 SGIN checkpoint】（每个 Fold 一个）
  → sgin_teacher.py --checkpoint 指向 SGINet_Fold{N}_best_expert.pth
  → 离线导出 F4 / graph_nodes / attr_logits → 训练时零额外耗时

模式 B：可训练微调（融合模块需要 SGIN 可训练）
  → 用【SketchSiam 预训练 backbone】初始化 ResNet50
  → checkpoint 路径: ./SGIN/checkpoints/ssl_pretrain/resnet50_sketch_epoch100.pth
  → 不要用 ImageNet 预训练启动微调
```

**为什么不能用 ImageNet：**
- 素描是灰度图、线条为主，和 ImageNet 的彩色自然图特征空间差异很大
- README 已证实：Qwen（通用预训练）在评分任务上显著落后于 SGIN（素描域预训练 + 全参数训练）
- 新架构 SGIN 如果用 ImageNet 初始化，等于"从自然图特征开始学素描评分"，收敛慢且效果上限低

### 1.4 前沿文献借鉴（创新点依据，写进论文 Related Work）

以下文献是 2025—2026 年 IQA/IAA 领域**"小模型打分 + 大模型描述/推理 + 跨模型融合"**方向的代表工作，与你的架构高度契合。

#### 🔥 第一梯队：架构直接参考（核心创新点）

**1. RALI & Q-Insight（NeurIPS 2025 Spotlight / ICLR 2026 Oral）**
- arXiv:2510.11369 | GitHub: bytedance/Q-Insight
- **为什么最值得借鉴：**
  - Q-Insight 用大模型生成 `<think>` 推理文本 → RALI 发现**这些描述文本本质是"跨域对齐的紧凑语义表示"**
  - RALI 用**对比学习 + 特征空间投影对齐**让极轻量小模型（< 大模型 4% 参数）超越大模型评分
  - **和你的完美适配：** 你的 Qwen 已经在生成 defect description 了！这些 defect tag 描述的 text embedding 可以天然作为**语义桥梁**，通过对比学习引导 SGIN 的特征空间对齐到 Qwen 的语义空间
- **你可以加的创新：** 让 Qwen 生成的 defect 描述 embedding 作为 anchor，拉近距离描述相同 tag 的素描图（SGIN 特征）

**2. LEAF（2026 年 1 月）**
- arXiv:2601.20689
- **为什么适配：**
  - 提出**感知（MLLM）与标定（小模型）解耦框架**——完全就是你的架构分工！
  - 核心：MLLM 输出软评分/成对偏好信号 → **蒸馏 + 排序对齐** → 小模型精校准
  - **你可以直接用：** Qwen 生成 defect description 时，同时输出软属性分分布（ordinal logits），蒸馏给 SGIN 的属性头，帮助它校准 5 个属性分的相对顺序

#### 🔍 第二梯队：融合模块设计参考

**3. Q-Scorer（2025 年底）**
- arXiv:2511.07812
- **核心洞察：** MLLM 靠离散 token 输出分数有**理论转换误差**（文本 "3分" 和 MOS=3.14 之间的 gap）
- **对你的借鉴：** 反过来用——不让 Qwen 直接输出分数，而是让它的隐层表征（特别是 description 生成阶段的 hidden states）作为**语义条件**注入 SGIN 的回归头，帮助 SGIN 的 MLP 理解"为什么这个维度分数低"

**4. PortraitAes（2026 年 10 月）**
- arXiv:2610.05010
- **核心机制：Router–Specialist–Fusion**
- **对你的借鉴：** SGIN 已经有 5 个独立属性头（README attr_heads 各自独立），可以加一个**路由层（Router）**——根据当前样本的 defect description（Qwen 生成）动态调节 5 个属性头的权重，而不是平均分

#### 📄 第三梯队：论文 Related Work 引用

**5. ArtiMuse（CVPR 2026）** — 联合打分 + 专家级多属性描述生成，你的 defect description 生成部分可以参考它的 prompt 设计
**6. MA3C（Expert Systems with Applications 2026）** — 多属性评分与评语跨模态联合建模

#### ⚠️ 重要：借鉴 vs 照搬的边界

| 借鉴方式 | ✅ 可以做 | ❌ 不要做 |
|----------|:---:|:---:|
| 思路借鉴 | 用对比对齐（RALI）让 SGIN 特征靠近 Qwen 语义 | 直接抄 RALI 代码 |
| 框架参考 | 感知-标定解耦（LEAF）指导分工 | 把 SketchAes 领域换成通用 IQA |
| 方法组合 | 融合 Q-Scorer 的表征辅助回归到 SGIN | 声称自己"首次提出"已被别人发过的融合范式 |

**你的独特性（论文故事线）：** SGIN 是素描域自监督预训练的小模型（不是普通 ResNet50），Qwen 是冻结 Vision Encoder 只 LoRA 微调的大模型（不是全参数训练），融合模块解决的是"素描特定领域 + 25 个原子 defect tag"的场景——这些组合起来就是别人没做过的。

## 二、项目约束（不可违反）

- **修改范围**: 只能改 `description21/` 目录下的文件，其他目录只读
- **运行环境**: 本地无 GPU，代码在远程服务器执行（通过 `PROJECT_DIR` 指定）
- **数据格式**: 单缺陷格式 CSV（`_002.csv`），一张图 × 一个 tag = 一条样本
- **切分方式**: StratifiedKFold(n_splits=5)，按 `overall_score // 5` 分桶分层，同图严格隔离
- **随机性**: 固定 `seed=42`，Python random / numpy / torch / cudnn.deterministic 全部锁定

## 三、标注文件规范（已确认，**不需要改标注**）

### 3.1 两个 CSV 的列结构

**`all.csv`**（用于 StratifiedKFold 按 `overall_score` 分桶分层切分）：
```
image_name | overall_score | artistic_infectivity | composition | details_and_texture | light | structure
```

**`_002.csv`**（训练用，单缺陷格式，一张图 × 一个 tag = 一行）：
```
图像名称 | total_score | composition_score | structure_score | light_score | texture_score | appeal_score | dimension | tag | has_defect | prompt_text | target_text
```

### 3.2 维度映射

| dimension 值 | 对应属性分列 | 说明 |
|-------------|-------------|------|
| 构图 | `composition_score` | 参与评分 + 描述 |
| 结构 | `structure_score` | 参与评分 + 描述 |
| 明暗 | `light_score` | 参与评分 + 描述 |
| 质感 | `texture_score` | 参与评分 + 描述 |
| — | `appeal_score` | **只参与评分**，无 dimension 行、无 tag |

### 3.3 数据不变量（代码不能违反）

- `_002.csv` 里 dimension 列**只有 4 个值**（构图/结构/明暗/质感），没有"艺术感染力"维度的行
- 5 个属性分列在 `_002.csv` 里**每张图的每行都有完整值**，不是按 dimension 只填一个
- 标注文件**已经完备**，**不需要**新增任何列或行；问题在代码读取逻辑

### 3.4 Dataset 接口变更需求

当前 `sketch_per_defect_dataset.py` 的 `__getitem__` 返回：
```python
scores = [total_score, 当前dimension对应的1个attr_score, has_defect]  # 旧
```

新架构下需要返回：
```python
scores = [total_score, composition, light, texture, structure, appeal, has_defect]  # 新：完整 6 值
```

**这是代码层面的改造，不涉及标注文件变更。**

## 四、训练参数默认值

```
batch_size              = 8
gradient_accumulation   = 1
epochs                  = 1
lr                      = 5e-5
lora_rank               = 64
scheduler_type          = constant   # 1% warmup 后恒定 lr
warmup_ratio            = 0.01

lambda_attr             = 1.5        # 属性分回归权重
lambda_total            = 0.5        # 总分回归权重
lambda_mil              = 0.3        # MIL BCE 权重
kd_weight               = 0.3        # 知识蒸馏（attr KL + total MSE）
```

**Loss 汇总公式**:
```
total_loss =
    loss_gen                           # Qwen Decoder cross entropy（隐式系数 1.0）
  + lambda_attr  * attr_loss           # 有序属性分累计阈值 BCE
  + lambda_total * total_loss          # 总分 smooth_l1 (beta=1)
  + lambda_mil   * mil_loss            # MIL BCE with tag-level pos_weight
  + kd_weight    * loss_kd             # 蒸馏（需 teacher_cache）
```

## 五、MIL 相关约束

- **Tag query 来源**: 默认 `text`（标签文本经 LanguageQueryEncoder），消融对比用 `embedding`
- **语言源**: 默认 `tag`，可选 `tag_dim` 或 `prompt`
- **Pos weight**: 默认按当前 train fold 逐 tag 统计（Laplace 平滑 +1，上限 10.0）
- **热图归一化**: `hm_flat / (sum + 1.0)`，+1.0 平滑项防止负样本塌缩
- **空间网格**: 原生 merger patch（16×16），不改变 vision token 数量

## 六、训练输出要求

- 每个 epoch 保存 checkpoint：LoRA adapter + `custom_heads.pt` + optimizer/scheduler 状态
- 记录 SwanLab 日志：loss 分项、属性分指标、总分指标、MIL tag 级指标
- Best checkpoint 选择：默认 `image_mean`（图片级 mean total RMSE），可选 `image_median` 或 `row`
- 最后 epoch 可选：`gen_eval_batches` 生成文本评估、`dump_gen_batches` 预测明细导出

## 七、禁止事项

- 不要修改冻结的 Vision Encoder
- 不要在 CSV 里手动添加或删除图片名
- 不要跳过 smoke test 直接启动正式训练
- 不要混用不同 `tag_query_mode` 的 checkpoint 做对比