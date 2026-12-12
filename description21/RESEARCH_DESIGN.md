# 第二研究点：SGIN 评分与缺陷语义的双向查询交互

更新：2026-12-06。本文描述当前实现、代码来源和待验证假设；不预设评分提升，也不把公开模块的组合直接等同于论文创新。

2026-12-12 对照更新：先保留当前架构，用现有冻结best做正确/跨图错配/逐Tag平均/关闭语言反馈的验证诊断；再从同一原epoch1分别进行冻结SGIN固定eval和仅修正负例文本范围的独立一轮epoch2。前者相对已有冻结实验只改SGIN运行模式，后者相对原配方epoch2只改经审计的负例target_text。完整恢复优化器与随机状态，保持其余协议。诊断交换答案前上下文整体而非单独生成文字，验证均值只作诊断，不参与选择模型。修正文本为规则生成，新增描述质量仍需真实图片的正确性评估，不能由模板CE或Tag F1代替。学位论文定位及最新授权以AGENTS.md为准。

## 1. 任务与职责

第一研究点是素描域 SGIN 多属性评分。第二点保留 SGIN 的最终评分头，并引入 Qwen 缺陷描述及两者的双向信息交换。五属性包括艺术感染力、构图、细节与质感、明暗、结构；缺陷标注只覆盖后四类，不创造艺术感染力 Tag。

正式入口 `train_two_pass.py` 调用 `train_two_pass_grounded.py`，默认构建 `SGINQwenCollaborativeFramework`，架构标识为 `sgin_qwen_qformer_v2`。每张图只计算一次全局评分损失，每个 Tag 分别计算文字生成和证据分类损失。

```mermaid
flowchart TD
    I[素描原图] --> S[实时 SGIN 骨干与属性图]
    S --> P[49 个空间 Patch 与 6 个图节点]
    P --> R[Tag 条件化空间证据]
    R --> V[完整作者 Q-Former：视觉到语言]
    P --> V
    V --> Q[Qwen LoRA + Pass 1 摘要 + Tag 问题]
    Q --> D[缺陷描述]
    Q --> T[同图所有 Tag 的答案前上下文]
    T --> L[完整作者 Q-Former：语言到 SGIN 图]
    S --> L
    L --> Z[零初始化、有界图节点反馈]
    Z --> H[原 SGIN attr_heads 与 total_head，FP32]
    H --> O[五属性分与总分]
```

`Tag→Patch` 注意力是弱监督证据权重，不代表已获得人工框或像素级定位真值。Qwen→SGIN 使用的是可在推理时取得的诊断上下文表征，不是训练参考答案的嵌入，也不声称是完整推理链文本。

## 2. 文献、作者仓库与实际采用范围

| 文献 | 论文与作者代码 | 本项目实际采用 |
|---|---|---|
| BLIP-2，ICML 2023 | [论文](https://proceedings.mlr.press/v202/li23q.html)、[Salesforce LAVIS](https://github.com/salesforce/LAVIS/tree/05cb670f47296522e24e7727e366b4a997d28582/lavis/models/blip2_models) | 使用完整 `Qformer.py` 的 BertModel/Encoder/Layer，执行双向查询桥；不是重新写一个简化 cross-attention |
| Set Transformer，ICML 2019 | [论文](https://proceedings.mlr.press/v97/lee19d.html)、[作者仓库](https://github.com/juho-lee/set_transformer/tree/73432c640ac78140496d6738416c54d32c686d65) | 完整原模块用于空间 Patch 的 SAB；旧残差桥对照仍保留完整集合编码/解码器。当前 Q-Former 反馈直接读取全部 Tag，不再叠加冗余的六槽集合解码器 |
| CG-IAA，TCSVT 2025 | [论文](https://doi.org/10.1109/TCSVT.2024.3470870)、[作者仓库](https://github.com/sxfly99/CG-IAA) | 支持“属性评语有助于美学评分”的研究定位。仓库公开评语生成及数据，完整评分模型仍标为待发布；没有声称复现未公开的 MAP 训练模块 |
| RALI，ICLR 2026 | [论文](https://arxiv.org/abs/2510.11369)、[作者仓库](https://github.com/xuanyuzhang21/RALI) | 用于说明诊断语言可以形成质量语义表征。公开仓库主要提供推理；本实现不冒称完整 RALI 训练、PCA/分桶校准或强化学习复现 |
| ArtiMuse，CVPR 2026 | [论文](https://openaccess.thecvf.com/content/CVPR2026/papers/Cao_ArtiMuse_Fine-Grained_Image_Aesthetics_Assessment_with_Joint_Scoring_and_Expert-Level_CVPR_2026_paper.pdf) | 作为多属性美学分析的相关工作；其大模型直接评分路线不同于本项目，不迁移为最终评分头 |

LAVIS 固定提交 `05cb670f47296522e24e7727e366b4a997d28582`。`third_party/lavis_qformer/` 保留完整源码、BSD-3-Clause 许可证与 SHA256；唯一源码适配是将三个未改变的 Transformers 工具函数导入地址改到 `transformers.pytorch_utils`。测试会逆向还原这个导入改动并核对上游 SHA256，防止以后悄悄缩减模型。

**完整源码不等于完整 BLIP-2 复现。** 本任务没有采用 BLIP-2 的大规模预训练数据、两阶段预训练目标或其预训练 Q-Former 权重。查询桥从随机初始化训练；只复用作者完整的查询 Transformer 实现，再作本任务的输入/输出适配。

默认保持 12 层、每 2 层一次 cross-attention；hidden=256、heads=8、FFN=4×hidden、dropout=0.1 是针对本任务的容量配置，不伪称 BLIP-2 原论文的全部超参数。可在 Notebook 修改宽度/层数并单独标注容量实验。完整原模型中的未使用文本 FFN/词嵌入分支保留在代码与模型里，但在 query-only 模式下不参与优化。

## 3. 两条查询桥的具体逻辑

### SGIN→Qwen

每个 Tag 的学习查询以局部融合证据为条件，读取全部 49 个 Patch、6 个 SGIN 图节点及预测属性先验。作者 Q-Former 执行查询 self-attention、周期性 cross-attention、查询 FFN 和残差归一化，再投影到 Qwen soft-prefix 维度。输入不包含真实属性分或真实总分。

Patch 带空间位置，图节点带全局/属性角色。Qwen 接收此 soft prefix、既有 Pass 1 全图摘要和 Tag 问题，使用 LoRA 学习缺陷描述，视觉编码器继续冻结。

### Qwen→SGIN

SGIN 的 6 个原图节点作为 query，读取同图所有 Tag 的诊断上下文表征。不同图片有独立 attention mask；补齐位置完全屏蔽。Tag memory 不加序列位置，因此同图 Tag 重排不改变 eval 输出。

Q-Former 输出投影为图节点残差，末层零初始化；残差幅度限制为节点 RMS 尺度的 0.1。反馈先进入 SGIN 图节点，随后运行原有 `SGINet.score_nodes`，即原五个 `attr_heads` 和 `total_head`。没有另设 Qwen 评分头，没有把两套分数直接相加。最终原评分头禁用 autocast，保持 FP32。

## 4. 损失、梯度与第一点的可比性

本轮发现旧实现将五属性 BCE 取均值、总分使用较大权重的 SmoothL1；这与第一点 `SGIN/train_eval.py` 的尺度不同。当前默认评分主目标按原代码恢复：

```text
L_attr  = 各属性累计阈值 BCE 求和，再对图片求均值
          标签平滑 0.05，属性等级先按原 SGIN 转为 0..4
L_total = 原始总分 MSE
L_score = 1.0 * L_attr + 0.02 * L_total
L_image = L_score(交互节点) + 0.2 * L_score(无反馈节点) + 0.001 * 图残差均方
L_all   = L_image + L_text_CE + 0.3 * Tag_BCE
```

测试直接提取第一点的 `cumulative_link_loss` 函数，核对当前主评分目标的值和梯度；不是只和另一份手写公式比对。辅助无反馈损失和残差正则是第二点新增项，不能称为与第一点训练完全相同；对照实验必须保持这些设置一致。

实时 SGIN 的评分计算图保留到图片级损失反向。进入多个 Tag 文本微批次的视觉证据使用 detached 副本，避免重复消耗 SGIN 图。Tag 文本/分类损失先分批反向；图片级损失求得每个 Tag 表征的梯度后，用相同序列、padding、labels 和 RNG 重放文本微批次，回传评分语言梯度。默认模式 `replay`；`detached` 仅作诊断消融。

SGIN BatchNorm 固定运行统计以支持图片微批次1，仿射参数仍可训练。当前Notebook的独立协议 `sgin_aligned_v2` 将16个图片微批次的梯度按实际图片数平均，再裁剪并更新一次优化器/调度器；1071张图片对应67次更新，最后15张独立归一化，评分VJP不重复缩放。SwanLab按优化器步记录指标，并分别记录两组学习率及有效图片数。累积不恢复原物理batch16的BatchNorm统计行为，不能称为完整复现第一点训练。

根目录 `SGIN/` 为用户新提供的第一点参考源码，`SGIN_REFERENCE.json` 保存原参数和文件哈希。原网络与嵌入版的区别仅为前向拆分，真实ResNet50前向、参数键和严格加载已做对照。当前新协议first_point恢复该源码中的水平翻转、亮度/对比度增强及SGIN专用weight decay=2e-5；验证仍确定性，SGIN与各Tag的证据共享同一次增强。当前与原增强顺序已做逐像素随机种子对照，旧photometric设置保留作历史配置。此前以273行“左/右”命中为由认为必须避免翻转的推断已撤回：这些命中全部来自同一句“构图比例拿捏得当，画面上下左右的空间分配较为均衡。”，不是具体的左右方位缺陷标注。

SGIN保留微调学习率 `1e-5`，LoRA/查询桥等其余模块 `8e-5`。原参考的 `5e-5` 用于从SSL骨干开始训练评分模型，不能直接视为成熟专家微调的最优值。当前不改原评分损失、桥结构或额外损失项，也不把constant调度声称为原参考cosine调度。新协议从原完整SGIN初始化，与旧两轮结果独立；改变协议时拒绝继续加载旧优化器。保留 `legacy_epoch12` 配置供原实验续训。尚无新协议提升性能的实测证据。

## 5. 初始化、数据与来源边界

- 默认恢复服务器已有完整 Fold 0 checkpoint，保留训练好的骨干、图和评分头。用户于 2026-12-06 确认它经过 **无标注预训练 100 epoch→有标注评分训练 65 epoch**，并决定先沿用它。当前 seed42/Fold0 的图片名单已与原 SGIN 规则及第一点历史五折预测逐一核对，CSV 哈希一致。不能根据文件名的 `nossl` 否定用户确认的预训练来源。
- 若研究比较要求“第一点 SketchSiam100 最佳模型”，应填入该实验同折完整 checkpoint，并核对原切分记录。不能只因为文件存在就将其称为对应基线。
- 选择 `SGIN_INIT='sketchsiam'` 时实际读取 `resnet50_sketch_epoch100.pth`，只初始化骨干；其余评分模块从头训练，初始化快照不是已训练的第一点基线。
- 保持现有 `_002.csv` 与 `all.csv` 不变：1,339 张图、33,475 行、25 Tag/图；按完整 `all.csv` 的 `overall_score//5` 做 5 折，再与有 Tag 的图片求交集。Fold0 为 1,071/268 张训练/验证图。
- 第一点评分历史五折平均为 SROCC=0.8841、RMSE=4.1337，Fold0 为 0.8948/3.9528。后者与已找到历史训练日志第 30 轮一致，找到的本地“属性 QWK + 总分 SROCC”联合筛选规则也选中该轮；当前指定完整权重独立评估为约 0.9017/4.5252，与同日志第 66 轮的最高总分 SROCC 结果非常接近。需明确区分论文选轮规则与当前 checkpoint 实测基线；详细证据见 REVIEW_REPORT.md。
- 同图多 Tag 不跨 train/val，不把 33,475 行作为独立评分样本。不将参考描述、真实评分或验证标签输入推理路径。

## 6. 实验矩阵与结果要求

Notebook 的 `EXPERIMENT_PRESET` 来自 `experiment_presets.py`：

| 预设 | 改动 | 要验证的问题 |
|---|---|---|
| `full` | 双向完整 Q-Former | 评分与描述联合表现 |
| `no_language_feedback` | 关闭 Qwen→SGIN | 语言反馈是否改善评分 |
| `no_visual_bridge` | 关闭 SGIN→Qwen soft prefix | 视觉桥是否改善描述 |
| `no_interaction` | 两向都关闭 | 相同训练流程下的无交互对照，不等同第一点完整复现实验 |
| `residual_bridge` | 原 v1 类型投影桥及集合聚合，保持新评分损失 | 强查询桥与简单桥的比较；这是模块组对照，不是单层单变量消融 |
| `no_patch_relations` | 去除 Patch SAB | 空间关系建模的作用 |
| `no_score_to_language_gradient` | 评分语言梯度不 replay | 评分监督到语义分支的作用 |

每个实验固定 Fold、seed、初始化、训练轮数、SGIN/LoRA 学习率和选择最佳模型规则。至少完成全部 5 折后报告均值和标准差；可再跨 seed 重复。按用户最新确认，best 必须最大化“五属性平均 QWK + 总分 SROCC”（`Val_Selection_Score = Val_Avg_Attr_QWK + Val_Image_Total_SROCC`），两项等权相加。QWK 使用 SGIN 原阈值解码的 1..5 离散评分，包含艺术感染力。属性 SROCC、总分 RMSE 继续报告，不参与选 best，不预先宣称超过 SGIN。

报告总分 SROCC/PLCC/MAE/RMSE、五属性指标、25 Tag 分类的宏/逐类指标。验证同时计算初始化冻结 SGIN、当前无反馈 SGIN、最终交互 SGIN，使用相同图片集合。新增 `Val_SGIN_Ordinal_Attr_*` 直接使用原 SGIN 的阈值解码，便于与第一点的离散属性指标核对；已有 soft 属性回归指标保持单独命名。

每轮输出 `val_scores_epoch*.jsonl`，保存每图真值、最终分数、初始化和无反馈对照分、离散属性和反馈范数，支持逐样本复核。`split_manifest.json` 保存数据/权重/关键源码哈希，checkpoint 保存完整 SGIN、冻结初始化快照、两条查询桥、LoRA 与优化器状态。不同架构标识会拒绝混用 checkpoint。

文字评估默认只生成少量样本用于运行诊断，记录 `Val_Text_Samples` 与 `Val_Text_Coverage`。论文完整文字评估使用最佳 checkpoint 的 `--gen-eval-batches -1`；Notebook 已提供此配置。字符 ROUGE-L 只是字面一致性指标，不能代替语义正确性、专家盲评或定位标注。`Val_Tag_F1` 属于证据分类头，不等于生成文字的缺陷判断准确率。

## 7. 已验证和仍需实验的边界

本地测试覆盖作者源码完整性、12 层/周期性交叉注意力配置、Tag 排列不变性、跨图隔离、两向桥梯度、原 SGIN 评分头归属、FP32 精度、原评分目标数值/梯度一致性、答案隔离、replay、原始切分和完整 checkpoint 保存恢复。实际服务器验证结果另随本轮测试记录报告。

两步训练通过只能证明链路可运行；不能证明更高评分性能、生成质量、统计显著性或论文创新成立。上述假设需要完整实验矩阵和对照分析支持。
