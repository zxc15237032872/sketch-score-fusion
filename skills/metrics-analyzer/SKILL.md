---
name: "metrics-analyzer"
description: "Analyzer for training metrics in this sketch scoring project. Defines all metric names, aggregation rules, and comparison standards. Invoke when analyzing training results, comparing experiments, or reporting numbers."
---

# 指标分析规范 Skill

本项目有完善的指标体系，分析实验结果时必须按以下规范解读和报告。

## 当前用户确认的主选模规则（优先于下方历史指标名）

最佳 epoch 必须最大化 **五属性平均 QWK + 总分 SROCC**，两项等权相加。当前入口的字段为 `Val_Avg_Attr_QWK + Val_Image_Total_SROCC`，合计记录为 `Val_Selection_Score`；原 SGIN 日志使用 `Val_Avg_Attr_QWK + Val_Total_SROCC`。第二项是总分 SROCC，不能替换为属性 SROCC。总分 SROCC 单独最高、总分 RMSE 最低都不是用户的主选模规则。

QWK 按第一点原生累计阈值解码得到的 1..5 离散预测计算，覆盖艺术感染力、构图、质感、明暗、结构全部五属性；不能只平均四个有描述标签的维度，也不能把 soft 属性预测的四舍五入 QWK 混作原 SGIN 阈值解码 QWK。缺失任一项时显示指标未计算，不回退到其他选模标准。

比较第一点与第二点时先列平均属性 QWK、总分 SROCC及其和，再补充 RMSE/MAE、逐属性与文本指标；按同一折和同一选模规则比较，不能把五折均值直接当单折对照。最新基线核查和用户约束见项目根目录 AGENTS.md 与 description21/REVIEW_REPORT.md。

## 一、指标分类

### 1.1 总分指标（核心论文指标）

| 指标 | 范围 | 说明 |
|------|------|------|
| **SROCC** | [-1, 1] | Spearman 秩相关系数，越高越好 |
| **PLCC** | [-1, 1] | Pearson 线性相关系数，越高越好 |
| **MAE** | [0, ∞) | 平均绝对误差，越低越好 |
| **RMSE** | [0, ∞) | 均方根误差，越低越好 |

旧版逐 Tag 评分有三种历史聚合方式；当前 SGIN 每张图只输出一组评分，主选模使用顶部联合指标：
- `row`：逐行（每张图每个 tag 单独算）
- `image_mean`：旧版同图多 tag 取均值后计算
- `image_median`：同图多 tag 取中位数后计算

### 1.2 属性分指标（5 个维度）

每个评分维度独立报告：`艺术感染力`、`构图`、`明暗`、`质感`、`结构`。文字描述和缺陷标签仅有后四个维度。

| 指标 | 说明 |
|------|------|
| **QWK** | 加权 Kappa，等级一致性，越高越好 |
| **SROCC** | 秩相关 |
| **PLCC** | 线性相关 |
| **ACC** | 准确率（±0.5 范围内算对） |
| **MSE** | 均方误差 |

### 1.3 MIL Tag 级指标

25 个缺陷标签各自报告：

| 指标 | 说明 |
|------|------|
| **BCE** | 二分类交叉熵 |
| **F1** | 精确率和召回率的调和平均 |
| **AP** | Average Precision（PR 曲线下面积） |
| **AUROC** | ROC 曲线下面积 |
| **support** | 该 tag 在当前 fold 的样本数 |
| **positive_count** | 其中正样本数 |
| **negative_count** | 负样本数 |

聚合：`macro F1`、`macro AP`、`macro AUROC`（25 个 tag 简单平均）

### 1.4 文本生成指标（最后 epoch）

| 指标 | 说明 |
|------|------|
| **ROUGE_L** | 最长公共子序列 F1 |
| **BERTScore** | 语义相似度（可选依赖） |

分 adv 组：有缺陷样本 vs 无缺陷样本的生成长度、词汇多样性。

## 二、指标命名规则

SwanLab 日志中的完整命名格式：

```
Val_Avg_Attr_QWK                                  # 当前：五个原 SGIN 属性头离散 QWK 平均
Val_Image_Total_SROCC                              # 当前：图片级总分 SROCC
Val_Selection_Score                               # 当前：前两项相加，越高越好
Val_ImageMean_Total_{SROCC, PLCC, MAE, RMSE, MSE}    # 默认
Val_Total_{SROCC, PLCC, MAE, RMSE, MSE}               # 逐行
Val_Attr_{构图,明暗,质感,结构}_{QWK, SROCC, PLCC, ACC, MSE}
Val_mil/tag/{tag_name}/{bce, f1, ap, auroc}
Val_mil/tag_macro/{f1, ap, auroc}
Val_Text_ROUGE_L_{precision, recall, f1}
Val_adv/{pos, neg}_len, Val_adv/{pos, neg}_bert
```

## 三、对比规范

### 3.1 与 SGIN 基线对比

| 指标 | SGIN (ResNet50, 100 epochs) | 目标 |
|------|----------------------------|------|
| Total SROCC | 0.8841 | ≥ 0.8545 |
| Total PLCC | 0.8817 | ≥ 0.8619 |
| Total RMSE | 4.1337 | ≤ 4.3433 |
| Total MAE | 3.2039 | ≤ 3.3436 |

以下差异描述对应旧版 Qwen 独立评分路线；当前 SGIN+Q-Former 的差距必须通过同配置对照判断：
- 可训练参数不同：SGIN 25M 全训 vs 本项目 < 2M LoRA + 冻结 7B
- 预训练不同：SGIN 素描域自监督 100 epoch vs Qwen2.5-VL 通用权重
- Epoch 数：SGIN 100 vs 本项目 1（每个 epoch ~3.7 小时）
- Loss 任务数：SGIN 2 个 vs 本项目 4 个

### 3.2 实验对比三原则

1. **固定所有无关变量**：fold、seed、epochs、checkpoint 选择规则全部固定
2. **每次只改一个开关**：如消融 A 只改 `tag_query_mode`，消融 B 只改 `lang_source`
3. **报告 mean ± std**：必须完成 5 folds 后才报告

### 3.3 消融实验清单

| 消融 | 变量 | 命令行切换 | 核心对比指标 |
|------|------|-----------|-------------|
| A: text vs embedding | tag_query_mode | `--tag-query-mode text / embedding` | Val_ImageMean_Total_RMSE, macro F1/AP/AUROC |
| B: 语言源三档 | lang_source | `--lang-source tag / tag_dim / prompt` | 同上 |
| C: Loss 权重 | lambda 系列 | 修改默认值 | Val_ImageMean_Total_RMSE |
| D: 零样本 held-out | zeroshot_tags | `--zeroshot-tags "..."` | Val_zeroshot/{tag}/{f1, ap, auroc} |

## 四、MIL 热图诊断

除了数值指标，还应检查：
- **正激活差**：正样本的热图平均激活 vs 负样本，差距应 > 0
- **空间熵**：热图的信息熵，过低说明塌缩成常数图
- **每 tag 可视化**：挑选典型 tag 检查热图是否定位到合理区域
