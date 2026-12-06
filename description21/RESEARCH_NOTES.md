# 历史记录：2026-12-05 v3 实现依据与实验协议

本文记录旧版冻结 SGIN 教师、Qwen 表征评分路线，不能代表当前正式架构。当前 SGIN 最终评分、完整作者 Q-Former 双向交互、原评分目标对齐及论文实验协议，请读取 [RESEARCH_DESIGN.md](RESEARCH_DESIGN.md) 和 [README.md](README.md)。保留本文用于追溯历史修复，不以其中旧入口说明覆盖当前实现。

更新：2026-12-05。本文记录代码改动和可验证依据，不预设性能提升或宣称首次提出。

## 1. 方法定位

沿用素描域评分专家 SGIN 与 Qwen 缺陷文字生成的任务分工。当前正式主线为
`train_two_pass.py` → `train_two_pass_grounded.py`：SGIN 是冻结的离线专家，
Qwen 视觉编码器冻结，文本部分使用 LoRA；跨模型桥、空间关系模块和评分聚合头可训练。
`train_fusion.py` 是另一条在线训练 SGIN 的 Tag 行级实验路线，两者不能混写为同一种训练方式。

需要验证的研究假设：

1. 留白、构图比例、五官相对位置等缺陷依赖空间实例之间的关系。只对一个 Tag 做单次点积池化可能不足，先在带位置编码的 49 个 Patch 上做两层多头关系建模，再选择证据。
2. 一图的 25 个原子缺陷并非独立，单一加权平均可能把不同属性压到同一个表征。用完整集合编码器学习 Tag 关系，再以六个可学习种子分别形成五属性与总分表征。
3. 评分只能使用推理时存在的信息。训练答案只进入语言损失，评分特征取答案之前的上下文；全局评分每图计算一次，避免 25 次复制同一标签。

六个种子不是额外人工标注或六种缺陷。艺术感染力没有对应缺陷行，使用完整证据集参与评分。
PMA 权重可用于检查聚合行为，但经过后续 SAB 后，不能解释为最终分数的严格因果归因。

## 2. 实际采用的官方实现

### Set Transformer（ICML 2019）

- 论文：[Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks](https://proceedings.mlr.press/v97/lee19d.html)。
- 官方仓库：[juho-lee/set_transformer](https://github.com/juho-lee/set_transformer)。
- 固定版本：`73432c640ac78140496d6738416c54d32c686d65`。
- 官方基础模块：[modules.py](https://github.com/juho-lee/set_transformer/blob/73432c640ac78140496d6738416c54d32c686d65/modules.py)。
- 官方完整模型：[models.py](https://github.com/juho-lee/set_transformer/blob/73432c640ac78140496d6738416c54d32c686d65/models.py)。

`third_party/set_transformer/modules.py` 保留作者完整 MAB、SAB、ISAB、PMA，逐字节未修改。
`models.py` 保留完整 DeepSet 和 SetTransformer；只将 `from modules import *`
改为包内相对导入。MIT 许可证随代码保存，`UPSTREAM.json` 同时记录上游与本地 SHA256。
没有把官方注意力温度缩放或激活悄悄替换成另一种实现。

`research_modules.py` 是项目适配层：按图片处理可变数量的 Tag，避免无 mask 的官方实现读取 padding；
完整运行 `ISAB → ISAB → PMA → SAB → SAB → Linear`，六个输出分别用于五属性与总分。
空间分支直接使用官方两层 SAB，处理已添加位置编码的 49 个 Patch，不改变 SGIN 缓存格式。

集合聚合保留 Tag 排列不变性；空间 Patch 因携带位置向量而能表达位置差异。
缺陷文本、语言查询与 SGIN 图证据仍沿用原项目接口，并非将素描任务替换成作者的点集任务。
Set Transformer 自身是已有方法，论文贡献应通过素描证据路由、跨模型协作和任务协议来论证。

### RALI：核实后限定引用范围

- 论文：[Reasoning as Representation: Rethinking Visual Reinforcement Learning in Image Quality Assessment](https://arxiv.org/abs/2510.11369)。
- 官方代码：[xuanyuzhang21/RALI](https://github.com/xuanyuzhang21/RALI)，由 [Q-Insight 官方仓库](https://github.com/bytedance/Q-Insight) 链接。
- 本轮读取的仓库版本：`7d89a378ed72a8692eab0a69f5801aa86a223b84`。

论文包含图文对比对齐、PCA 压缩、分桶 K-means 与评分空间定义，使用冻结文本编码器。
旧融合代码仅加入一个在线对比损失，不能称为完整 RALI 复现。
本次保留其“描述语义可帮助评分”的相关工作定位，将代码注释改为实际实现的“多正例对比对齐”。
同图不同 Tag 是多正例，避免用同一视觉表征强行区分同图描述。

### LEAF：论文参考，不作为已复现代码

论文：[Decoupling Perception and Calibration: Label-Efficient Image Quality Assessment Framework](https://arxiv.org/abs/2601.20689)。
论文的教师点式评分、带可靠性的成对偏好、分阶段标定，不等于一个从头训练的 Qwen 辅助评分头。
本轮未确认可作为复现依据的官方训练仓库，不将它写成已复现模块。
融合实验中的在线蒸馏已改为按训练标签比较教师与学生误差，只在辅助头更可靠的位置蒸馏；
总分蒸馏按 40 分范围归一化，避免原始 MSE 的量级压过其它任务。
这是本项目适配，不是 LEAF 原方法。

## 3. 修复的问题

| 问题 | 当前处理 |
|---|---|
| 融合版训练读答案隐状态，验证读问题，生成后读静态词嵌入 | 三条评分路径统一用不含答案的上下文表征，拒绝旧 `desc_text_ids` 评分接口 |
| 融合版假设总分等于属性分的固定线性换算 | 改为独立、有界、零初始化的总分残差，初始输出严格保持 SGIN |
| 融合版按固定 assistant header 偏移构造 labels | 从实际 chat template 的生成前缀推导边界，并核对 token 前缀一致性 |
| 融合版缓存视觉特征丢失网格位置参数 | 前向和生成均传递 `image_grid_thw`，保留 Qwen 多模态 RoPE 的网格依据 |
| 融合版 MIL 没有选择对应描述维度 | 传入四个维度对应的 channel，而非无条件平均 |
| 梯度重放删除答案后改变序列与 dropout | 使用相同训练序列、padding、labels 和 RNG；只对特征梯度做第二次反传，并可核对特征一致性 |
| 先筛选 Tag 图片再做分层切分可能改变教师 Fold | 先在完整 all.csv 分层，再与实际 Tag 图集取交集 |
| Fold1 能误匹配 Fold10 | 精确解析 Fold 编号，兼容历史 Fold0 后紧接日期的名称 |
| 教师缓存图像键归一化可能覆盖重名条目 | 检测冲突并报错，统一 Windows/Linux basename 处理 |
| 常数教师属性 profile 产生恒定无效损失 | 只在教师 profile 有方差时计算对应余弦约束 |
| 融合版不完整梯度累积窗口被除以固定累积数 | 用该窗口的实际微批次数归一化 |
| `--skip-train-eval` 意外跳过验证 | 融合入口保留兼容参数，显式跳过验证改用 `--skip-validation` |
| 只有权重保存，没有完整恢复验证入口 | v3 增加 `--eval-checkpoint`，同时恢复 LoRA 和所有自定义模块，检查架构/Fold/关键参数 |

## 4. 数据与评估

实际检查 `005sketch_stage1_per_defect_train_002.csv` 与 `all.csv`：
1,339 张图、33,475 行、25 个 Tag；每图 25 行，无缺失和重复图像/Tag；总分范围 60–98，五属性范围 1–5。
Fold 0 为 1,071 张训练图与 268 张验证图。这里没有改写任何 CSV。

训练采用 `StratifiedKFold(5, shuffle=True, random_state=42)`，按 `overall_score // 5` 分桶。
每次输出 `split_manifest.json`，保存 train/val 图片键，以及两个 CSV、教师缓存、Pass 1 缓存和主要源码的 SHA256。
教师 manifest 的文件名匹配只是来源线索；无法从权重名称证明训练过程无泄露。
如果教师曾使用验证图训练，必须更换对应 Fold 教师后才能报告本方法结果。

报告指标：

- 总分与五属性：图片级 MAE、RMSE、SROCC、PLCC；属性额外报告 QWK 和误差不超过 0.5 的 ACC。
- 缺陷：行级 BCE/F1，逐 Tag F1/AP/AUROC/support，及宏平均。单一类别的 AP/AUROC 按可定义性处理；不可定义项记 NaN，不冒充零分。
- 文本：有限生成样本的字符级 ROUGE-L F1，去除空白、以 Unicode 字符为单位；同时保存生成文本与参考文本。该指标不能证明定位正确，也不能替代人工核查。

完整 v3、去除 Patch SAB、去除 Set Transformer 聚合、同时去除两者、切断评分梯度等实验，
均应固定同一 Fold、seed、训练轮数、教师权重和 checkpoint 选择规则。
跑完五折再报告均值与标准差；不能把同图 25 个 Tag 当作 25 个独立样本计算评分置信区间。

## 5. 验证范围

`test_research_pipeline.py` 使用 CPU、合成张量和小型随机 Qwen2.5-VL，检查官方源代码完整性、
集合排列不变性、图片之间的隔离、各消融路径、答案隔离、梯度重放与完整图更新一致性、
Fold 切分、教师 Fold 校验、路由初始等价性、指标和真实 Qwen/LoRA 接口。
真实 Qwen 检查还覆盖梯度检查点、确定性生成以及 LoRA/自定义头保存和重新加载。

本地验证环境：PyTorch `2.4.1+cpu`、Transformers `4.57.3`、PEFT `0.17.1`。
验证环境位于临时虚拟环境，未替换用户原有 Python 环境。
尚未验证服务器 CUDA、实际 7B 权重、真实缓存内容、完整训练显存和性能提升。
先按 README 执行服务器冒烟，再进行正式实验。

旧 Stage1、旧 Two-Pass baseline 和用户已有的 smoke_test.py 改动予以保留。
`smoke_test.py` 测的是在线融合路线，正式 Two-Pass 主线应使用 README 的 `train_two_pass.py` 冒烟命令。
