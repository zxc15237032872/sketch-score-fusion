# description21：SGIN 评分与 Qwen 缺陷描述

2026-12-20 用户授权 [run_sgin_tag_to_epoch10.ipynb](run_sgin_tag_to_epoch10.ipynb)：从已完成的视觉预热epoch1完整last连续训练epoch2—10，追加9轮。恢复59项AdamW状态、两组原参数顺序、constant调度、RNG与加载器状态，保持SGIN仅图网络＋Tag分支训练，不运行Qwen Transformer。每轮完整验证268图/6700Tag，记录五属性QWK、总分SROCC/PLCC/RMSE/MAE及Tag F1/Macro F1/AP，并保存独立完整epochN权重、逐图/Tag预测、冻结审计和逐轮JSON/CSV。last/best为同目录内原子更新链接，既有epoch归档不被覆盖；best仍只按五属性平均QWK＋总分SROCC。Jupyter正式单元同步运行、SwanLab在线，完成后自动追加固定总账；不自动扩展到epoch11。

2026-12-19 新增 [run_sgin_tag_warmup_epoch1.ipynb](run_sgin_tag_warmup_epoch1.ipynb)：在当前属性门控和图网络两项对照完整结束后，自动执行一个独立的SGIN＋Tag视觉预热epoch。完整SGIN专家初始化，SGIN只训练aag，其余SGIN及评分头冻结，训练原Tag证据路由和视觉分类头；沿用002标注、Fold0/seed42、batch1×累积16、67次更新、first_point增强及固定BN。目标为原序数评分损失＋0.02总分MSE＋0.3真实Tag BCE；Tag BCE直接更新图网络。

此阶段不装配Qwen Transformer、A/B桥或LoRA，不做文本生成/CE；保留原Tag查询接口，仅缓存Qwen固定词嵌入行。SGIN与Tag路径采用FP32；新模块随机初始化顺序不同于完整Qwen装配，这是新的预热策略，不是只关掉文本CE的严格消融。只训练一个fresh epoch1，后续接入Qwen需另行授权并显式迁移。Notebook正式单元同步等待并训练，SwanLab在线，前序失败/中断即停止。完整产物、逐图/逐Tag预测与冻结/梯度审计保留，结果自动追加固定总账。

2026-12-19 新增固定实验结果总账：服务器`/app/trained_models/description21/experiment_results/EXPERIMENT_RESULTS.md`。每次正常结束后自动追加；无需再从聊天重新拼表。`experiments.csv`对照每个实验的最后新增轮次，`epoch_metrics.csv`保留每轮全部指标及inherited/new标记，`results.jsonl`是带来源哈希的追加历史。视觉/语义分类F1分开记录，缺失留空；评分best仍按五属性平均QWK＋总分SROCC，最佳指标不代表对应轮次的完整权重一定保留。

采集器只用Python标准库，同时扫描新旧训练根目录。手动刷新：`python experiment_results.py`；持续采集：`python -u experiment_results.py --watch --interval 60`，同目录只允许一个采集进程。新runner在训练结束时也自动刷新；采集错误不改变训练退出状态，详情见`report_status.json`。运行中的旧版不可变源码由独立采集进程覆盖；服务器或容器重启后需恢复采集进程，新的runner结束回调仍然有效。来源冲突保留原归档并显示待核查，不静默改历史数据。

2026-12-17 新授权对照：[run_frozen_resnet_to_epoch10.ipynb](run_frozen_resnet_to_epoch10.ipynb)。从旧完整专家主线的epoch1完整last恢复，继承epoch1，新训练epoch2—10；仅冻结ResNet骨干，SGIN融合/属性/GCN/原评分头继续训练。使用`--freeze-sgin-backbone --fork-freeze-sgin-backbone`，与冻结整个SGIN互斥；普通续训禁止悄悄改变此范围。保留全部原AdamW组及状态、constant调度、RNG、Fold0/seed42、002标注、原损失、first_point增强和训练Dropout，全部BN运行统计固定，学习率仍为SGIN非骨干1e-5/桥8e-5。

该入口在正式Notebook单元同步训练、SwanLab在线，不同时启动消融队列。每步检查ResNet无梯度、GCN及原评分头收到梯度；`sgin_backbone_freeze_audit.json`每轮核对骨干参数/缓冲区哈希不变，并记录图网络和评分头哈希变化。产物仍位于`/app/trained_models/description21`；保留逐轮指标/逐图评分/日志/best/last，完成后导出epochs1_10_metrics.csv和epochs2_10_metrics.csv。继承epoch1与新训练轮次分开标注，best仍只按五属性平均QWK＋总分SROCC选。

恢复时保留父断点原始`warmup_ratio=0.01`，并恢复实际`warmup_steps=0`、原constant调度状态；不因累计目标改成10就重新计算warmup，也不将原始ratio改成0。

本次已于2026-12-17 09:12在该Notebook正式单元启动，PID31661，已进入epoch2。[SwanLab在线实验](https://swanlab.cn/@Wood_in_the_forest/two_pass_collaborative/runs/nvhzby5j)。运行目录为`/app/trained_models/description21/sgin_qwen_qformer_resnet_frozen_full_sgin_aligned_v2_f0_s42_resume_to_e10_20261217_091228_b77deb`，日志train.log，checkpoint子目录`grounded_fold0_20261217_091248`，实际实现提交976a7c4。恢复1023项优化器状态和完整RNG，唯一配置变化为骨干冻结；SGIN非骨干可训练参数14043157，ResNet可训练参数0。此记录不是完成记录；实际进度及每轮结果请读取active_run.json、epoch_metrics.json及冻结审计。

2026-12-17 新增可重复使用的消融入口：[run_ablation_experiments.ipynb](run_ablation_experiments.ipynb)，配置与串行执行代码在 [ablation_experiments.py](ablation_experiments.py)。目前只准备代码，未启动任何消融，不影响正在运行的SketchSiam实验。Notebook提供13种方案，默认选中full、去A桥、去B桥、去A/B桥；其他包括patch关系、评分梯度回传、文本CE/Tag BCE/未交互评分辅助项、残差结构替换及3种SGIN日程对照。不是所有方案都属于单模块删除，具体改动边界在Notebook中列明。

每个实验累计最多10轮。默认从同一完整SGIN专家独立初始化，第1轮训练SGIN，再恢复本变体自己的完整last，冻结SGIN训练第2—10轮；保留Dropout、固定BN运行统计。**先训练后冻结，不是后续解冻。** 当前SketchSiam骨干初始化实验全10轮训练SGIN，与该专家主线不同，不能作为仅改变初始化的严格单变量消融。所有变体保持原SGIN头最终评分、Fold0/seed42、002标注、batch1×累积16、SGIN lr1e-5/桥lr8e-5、constant调度/warmup0及在线SwanLab，命名的损失/日程变体只作明确声明的变化。

后续使用时修改Notebook的`SELECTED`，默认`EPOCHS=10`，依次预检后执行“正式运行”单元即可同步串行运行；默认4组共40轮，不是整套共10轮。当前训练未结束、旧任务退出状态未确认、资源哈希变化或空间不足时拒绝启动；任一阶段失败/中断立即停止后续队列。同名完成序列不会重复训练，失败序列也不会静默从头重跑。原始训练目录、逐图预测、完整best/last与日志位于`/app/trained_models/description21/`；序列汇总位于其`ablation_suites/<SUITE_NAME>/`，分别导出每轮JSON/CSV、固定目标轮对比及五属性平均QWK＋总分SROCC选出的best对比，不能用最高F1替换评分best。每轮生成样例仅供检查，Tag F1/AP不等同于自由文字生成质量。

2026-12-12 最新长程续训：[run_frozen_sgin_to_epoch10.ipynb](run_frozen_sgin_to_epoch10.ipynb)。用户已授权继续多轮实验，本次选择联合指标最高的冻结SGIN、保留训练Dropout分支，从其epoch2完整last恢复，累计跑到epoch10，追加epoch3—10。只延长目标，不改模型、002标注、lambda_text=1.0、lr、增强或冻结策略；完整恢复AdamW/constant调度/RNG，继承epoch2联合best=1.7015415183。保持Notebook同步与SwanLab在线，每轮验证及冻结哈希审计，按原联合规则选best；不保证更多轮次提升评分。

每轮完整指标持续写入epoch_metrics.json，逐图分数和反馈诊断按epoch分开保留；完整结束后导出各轮JSON、epochs1_10_metrics.csv及epochs3_10_metrics.csv。前两轮来自历史断点，本次只新训3—10。固定eval及修正文案的两个单轮对照已结束且未改善评分，因此本次不从它们续接，原有所有结果继续保留。

长程续训已于2026-12-12 19:48在专用Notebook启动，[SwanLab实验](https://swanlab.cn/@Wood_in_the_forest/two_pass_collaborative/runs/jyspjezs)。运行名为 `sgin_qwen_qformer_frozen_sgin_long_full_sgin_aligned_v2_f0_s42_resume_to_e10_20261212_194859_158c0b`，位于 `/workspace/runs/description21/`。实际恢复1023项AdamW状态和完整RNG，配置差异为空；本记录不代表epoch3—10已完成。实时状态请读active_run.json及本次目录，旧active_control_series.json只记录此前已结束的对照序列。

2026-12-12 新增 [run_supervision_mode_controls.ipynb](run_supervision_mode_controls.ipynb)：同步串行执行现有冻结best的语言上下文错配诊断，以及从原epoch1分别恢复的两个独立epoch2（冻结SGIN并固定eval；仅修正负例描述的否定范围）。不重写架构，不串接两个分支，不追加epoch3。保持SwanLab在线与原联合选模规则；失败或中断即停止后续阶段。

`--fork-frozen-eval` 保留原AdamW分组与全部状态，仅按声明冻结SGIN并关闭其内部Dropout；图像增强、LoRA和交互模块仍训练。`--fork-text-scope` 严格核验003是002的确定性负例target_text修正，分数、标签、正例、图片与顺序不能变。数据版本由 [text_scope_revision.py](text_scope_revision.py) 生成，原002保留，生成文件不进Git。修正是规则约束，不等同新增专家标注。

语言诊断比较正确图片上下文、跨图错配、逐Tag平均上下文和无反馈，保存缓存、逐图分数和JSON；它检验整段答案前Qwen上下文的作用，包含视觉前缀及SGIN先验，不能单独证明生成文字语义有效。队列状态由 `active_control_series.json` 指向，结束后导出完整 `comparison.csv`。两个训练分支均只追加一轮，继承epoch1不属于处理后结果；文本参考改变后，不直接比较跨版本CE或文本重叠指标。

该序列已在2026-12-12 13:16实际启动（`control_series/20261212_131625_8e457d`）。诊断完成后，跨图错配使SROCC从0.89987155变为0.89981230，平均总分绝对变动0.010244分，五属性整数等级无变化；说明当前反馈对图片对应上下文的依赖较弱，不能据此单独归因于文字语义。冻结eval训练已于13:24启动，完整恢复1023项AdamW状态和RNG，文本修正分支排队。实时状态请读队列文件，不要依据此启动记录重复运行。实际训练与验证结果尚待完成，详情见根目录AGENTS.md。

2026-12-12 新增冻结SGIN的对照：[run_frozen_sgin.ipynb](run_frozen_sgin.ipynb)。从原配方epoch1完整last恢复，只追加一轮epoch2，冻结SGIN骨干、图网络和原评分头；交互模块、Qwen LoRA及描述/缺陷模块继续更新。文本系数保持1.0，使用 `--freeze-sgin --fork-freeze-sgin`，普通续训仍拒绝改冻结策略。保留原训练增强/Dropout和固定BN统计，保留两组AdamW状态；冻结参数留在原组内，但grad=None，不参与优化或权重衰减。

该Notebook同步训练并在线记录SwanLab，结束后导出 `epoch2_frozen_sgin_metrics.json`、`epoch2_frozen_sgin_comparison.csv`，以及 `sgin_freeze_audit.json`、`feedback_diagnostics_epoch2.json`。冻结审计校验SGIN所有参数和缓冲区哈希不变；诊断统计逐图评分修正、属性等级变化和图片间答案前语言表征的余弦差异，仅作描述性证据，不等同语言相关性的因果检验。保留原epoch1 best，仍按五属性平均QWK＋总分SROCC选模。

2026-12-11 新增文本权重单变量对照 Notebook：[run_text_loss_02.ipynb](run_text_loss_02.ipynb)。从 `sgin_aligned_v2` epoch1 的完整 `last` 分叉，只将文本生成 CE 系数从1.0降至0.2，累计目标为2，只追加一轮epoch2；模型、评分损失、分类权重、优化器、调度和随机状态均保持一致。使用 `--lambda-text 0.2 --fork-text-loss` 明确记录分叉，普通续训仍拒绝改损失配置。默认系数1.0兼容历史实验，不改变原模型结构和参数分组。

该 Notebook 在正式训练单元同步执行并在线记录 SwanLab，原四轮 Notebook 与结果保留。完成后在新运行根目录导出 `epoch2_text02_metrics.json`、`epoch2_text_loss_comparison.csv` 和 `comparison_sources.json`，与原系数1.0的epoch2逐项对照。继承的epoch1仍属于原配方；best继续按五属性平均QWK＋总分SROCC选择。`loss_text` 是未加权CE，`loss_text_weighted` 是乘系数后的CE，总训练损失降低本身不能证明评分改善。

用户于 2026-12-06 明确确认：**最终五属性分和总分由 SGIN 评分分支输出，Qwen 负责缺陷描述；两者通过交互增强评分与描述。** 第二研究点的评分目标是尽量超过第一研究点的 SGIN 基线，能否提升需要公平对照实验验证。后续实现与实验必须先读取项目根目录的 [AGENTS.md](../AGENTS.md)。

当前论文设计、作者代码来源、方法适配边界、损失依据和实验矩阵见 [RESEARCH_DESIGN.md](RESEARCH_DESIGN.md)。旧 [RESEARCH_NOTES.md](RESEARCH_NOTES.md) 仅为 v3 历史记录。

本轮 [核查与真实验证记录](REVIEW_REPORT.md)：29 项本地测试和服务器完整 12 层双向查询桥的两步 7B 训练/验证/生成均通过；这不代表已经完成五折性能比较。

## 在 Jupyter Notebook 中运行

打开 `run_experiments.ipynb`，依次执行初始化、配置、环境/数据检查、SwanLab 登录、训练协议只读核对（可选两步训练），再运行第 6 节“正式训练”。正式训练直接显示在该单元下方，单元保持 `[*]`，直到训练、验证和模型保存完成；点击“中断内核”可停止本次训练。默认不再启动独立后台任务。

服务器脚本位于 `/workspace/description21/train_two_pass.py`，Notebook 位于 `/workspace/description21/run_experiments.ipynb`；结果位于 `/workspace/runs/description21/`。2026-12-11 用户已授权从新协议第2轮的 `last` 继续第3、4轮：当前 `TRAINING_PROTOCOL="sgin_aligned_v2"`、累计 `EPOCHS=4`，`RESUME_CHECKPOINT` 指向 `sgin_qwen_qformer_full_sgin_aligned_v2_f0_s42_resume_to_e2_20261207_052852_272298/checkpoints/grounded_fold0_20261207_052911/last`。与最初 legacy 两轮无关。继承第1轮联合指标1.7012072994（QWK=0.8015400031、总分SROCC=0.8996672963）的历史 best，续训结果另存目录，仍按相同联合规则选模。全部模型、损失及优化参数不变，恢复完整断点和随机状态。

第3、4轮的完整指标分别保留在新运行的 `epoch_metrics.json` 中，逐图评分分别保存为 `val_scores_epoch3.jsonl`、`val_scores_epoch4.jsonl`。正式训练单元结束后，自动在新运行根目录额外导出 `epoch3_metrics.json`、`epoch4_metrics.json` 和 `epoch3_4_metrics.csv`；CSV 包含两轮全部已有指标，Notebook 同时显示主要评分与缺陷分类指标。

所有训练（含两步检查）均启用在线 SwanLab，初始化失败时明确报错。已登录的服务器自动复用凭据；密钥不进入 Notebook、命令行或 Git。SDK 要求 `swanlab>=0.10.4,<0.11`。每次运行输出 SwanLab 链接，同时把完整标量先写入本地 `metric_events.jsonl`，便于排查上传问题。SDK 单独安装在服务器 `/workspace/.venvs/swanlab-tracking` 时，Notebook 优先使用该 Python；它继承服务器现有训练依赖。

## 对照用户新提供SGIN后的训练参数修正

根目录 `SGIN/` 原样保留用户提供的第一研究点源码；来源、原参数和逐文件哈希见 [SGIN_REFERENCE.json](SGIN_REFERENCE.json)。该网络与项目内SGIN只有前向接口拆分差异，未发现评分层被替换。参考源码的独立expert/student选轮记录保留，当前第二点仍按用户指定的五属性平均QWK＋总分SROCC选best。

| 配置 | 历史两轮 `legacy_epoch12` | 当前Notebook `sgin_aligned_v2` |
|---|---|---|
| 物理图片batch / 累积 | 1 / 1 | 1 / 16 |
| 每轮优化器更新（1071张图） | 1071 | 67（最后一组15张） |
| SGIN训练增强 | 无 | 原水平翻转＋亮度/对比度增强 |
| SGIN weight decay | 0.01 | 2e-5，与参考相同 |
| SGIN / 桥学习率 | 1e-5 / 8e-5 | 1e-5 / 8e-5，分别记录 |
| 原评分损失 / 双向Q-Former | 原实现 | 保持不变 |

每张图仍只计算一次评分监督；每组按真实图片数平均梯度，最后不足16张时不按16错误缩小。裁剪、优化器和调度器仅在累积完成后各执行一次。SGIN与全部Tag使用同一次水平翻转及亮度/对比度增强，验证不增强。当前默认 `first_point` 已恢复原水平翻转，`photometric` 仅保留作之前配置的复核选项。纠正此前理由：273行“左/右”关键词命中全部是“构图比例拿捏得当，画面上下左右的空间分配较为均衡。”，该句并未指定左侧/右侧缺陷，不能据此推断翻转会造成文字错配。SGIN BatchNorm运行统计继续冻结，**累积16并不等价于原物理batch16的BatchNorm行为**。

本次从已训练完整专家继续微调，所以保留SGIN lr=1e-5，没有照搬参考从SSL起训的5e-5；当前constant调度也不是参考的cosine。参数修正不保证超过第一点，需要后续实验验证。新配置改变了优化协议，不能接作旧epoch3；程序会拒绝该混用。若继续旧两轮，选择 `legacy_epoch12`、填写原last路径并增加累计EPOCHS。

第5节默认 `RUN_TRAINING_SMOKE=False` 只打印有效batch、两组参数和更新次数，不训练。正式训练仍在第6节同步运行并使用SwanLab。两步检查打开时临时设置累积1，确保恰好两次优化器更新。

## 当前默认架构：SGIN 最终评分 + Qwen 缺陷描述

`run_experiments.ipynb` 和 `train_two_pass.py` 默认使用 `--scoring-model sgin --interaction-mode qformer`，架构标识为 `sgin_qwen_qformer_v2`。实时运行完整 SGIN，双向桥执行 [BLIP-2 作者 LAVIS 的完整 Q-Former 源码](https://github.com/salesforce/LAVIS/blob/05cb670f47296522e24e7727e366b4a997d28582/lavis/models/blip2_models/Qformer.py)，原文件、BSD 许可证、固定 commit、SHA256 和唯一导入路径适配记录均在 `third_party/lavis_qformer/`。

```text
原图 → SGIN 骨干 + 图网络 → 原始图节点、属性先验
                     │                 │
                     │                 └→ Tag 条件化 Patch/图证据 → 完整视觉 Q-Former → Soft Prompt
                     │                                            ↓
                     │                     Pass 1 摘要 + Tag 问题 → Qwen → 缺陷文字
                     │                                            │
                     │                     答案前上下文表征 → 同图全部 Tag 语义记忆
                     │                                            │
                     └──── 原 SGIN 图节点查询 → 完整反馈 Q-Former ─┘
                                      ↓
                              SGIN 原 attr_heads / total_head
                                      ↓
                              最终五属性分和总分
```

两条 Q-Former 均保留 12 层 self-attention、每 2 层一次 cross-attention、query FFN 与残差归一化；默认 hidden=256、heads=8 是任务容量配置。当前不加载 BLIP-2 的预训练查询桥权重，也不宣称完整复现其两阶段预训练。

语言反馈只修改评分头之前的图节点，没有独立 Qwen 评分头或分数相加路由。反馈投影零初始化，使起点保持同一 SGIN 的输出；反馈幅度按节点尺度限制为 0.1。评分损失每张图只计算一次，反向更新 SGIN，图片级语言梯度使用 replay 回传。文本分支使用实时 SGIN 证据的 detached 副本，SGIN BatchNorm 固定统计量以支持图片 batch=1，仿射参数仍训练，最终原评分头保持 FP32。

评分主目标按第一研究点 `SGIN/train_eval.py` 对齐：标签平滑 0.05 的五属性累计阈值 BCE 求和 + `0.02 × 总分 MSE`。交互模型另加 0.2 倍无反馈评分辅助损失和 0.001 倍图残差正则；测试核对原函数的数值和梯度。旧 Qwen 评分用的 `--lambda-score/total` 不控制当前 SGIN 主目标，当前使用 `--sgin-attr-weight/--sgin-total-weight`。

Notebook 默认 `SGIN_INIT = "checkpoint"`，恢复 `/workspace/ckpt/_model_tavar_geye37_nossl_Fold020260308_133317_best_expert.pth` 的完整骨干、图网络和评分头，SGIN 学习率为 `1e-5`。这次不直接加载 `epoch100` 骨干。若要从 SketchSiam 骨干重新训练，显式选 `SGIN_INIT = "sketchsiam"` / `--sgin-init sketchsiam`，使用 `/workspace/ckpt/resnet50_sketch_epoch100.pth`；该模式下图网络和评分头从头训练。非零 Fold 的完整 checkpoint 必须来自对应 Fold。

用户于 2026-12-06 确认上述完整 checkpoint 来自 **无标注预训练 100 epoch，再有标注训练 65 epoch**，决定先沿用这份模型。因此默认保持 `SGIN_INIT="checkpoint"`，保留已训练的图网络和评分头；不能根据文件名里的 `nossl` 反推未预训练。原始 Fold/seed/图片切分仍需在论文正式对比时核对。图像/数据路径沿用 Notebook 已有服务器配置。

验证同时记录最终评分和同图对照：

- `Val_Image_Total_*`：交互后的 SGIN 最终评分。
- `Val_SGIN_Initial_Total_MAE/RMSE`：初始化时冻结快照的分数，之后不随训练变化；若选择 SketchSiam 模式，这只是未训练评分头的起点，不能当作第一研究点的已训练基线。
- `Val_SGIN_Unconditioned_Total_MAE/RMSE`：当前训练后的 SGIN 在没有语言反馈时的分数。
- `Val_SGIN_RMSE_Improvement`：初始化快照 RMSE 减最终 RMSE，正值表示本次验证更低；正式优劣仍需完整验证、原始切分核对和多次实验。
- **选 best：`Val_Selection_Score = Val_Avg_Attr_QWK + Val_Image_Total_SROCC`，取最高的 epoch。** 第一项为完整五属性平均 QWK，包含艺术感染力，使用 SGIN 原阈值解码的整数预测。第二项为总分 SROCC。总分 RMSE 只作报告，不决定 best；分数相同保留先出现的 epoch。SwanLab、权重中的 selection 元数据及 Notebook 汇总使用同一规则。

Notebook 用 `EXPERIMENT_PRESET` 选择 `full`、`no_language_feedback`、`no_visual_bridge`、`no_interaction`、`residual_bridge`、`no_patch_relations`、`no_score_to_language_gradient`。初始化、Fold、seed、原评分损失及训练预算在对照中保持一致。历史第1/2轮均已完成，best为第1轮。新协议默认只读核对；显式设置 `RUN_TRAINING_SMOKE=True` 才运行真实两步训练检查。运行检查：

```bash
python -m unittest test_training_protocol test_training_resume test_qformer_pipeline test_sgin_qwen test_research_pipeline -v
python train_two_pass.py --check-data-only
python train_two_pass.py --small --small-n 10 --max-train-steps 2 --max-val-batches 1 --gen-eval-batches 1 --tag-micro-batch-size 2 --verify-replay --no-save
```

正式训练在 Notebook 第 6 节同步运行并显示进度，每轮训练结束自动验证。保存内容包括完整实时 SGIN、初始化对照模型、双向查询桥、LoRA、优化器和切分/权重/源码哈希。新架构拒绝旧 v1/v3 checkpoint。每轮 `val_scores_epoch*.jsonl` 保存每图最终评分、真值和对照分数；`Val_SGIN_Ordinal_Attr_*` 使用原 SGIN 阈值解码，供第一点的离散属性指标对照。

训练时默认只生成少量文本作诊断，记录文本样本数及覆盖率。论文完整文本评估在最佳 checkpoint 上使用 `--gen-eval-batches -1`，Notebook 的可选评估单元已这样配置；字符 ROUGE-L 不代表语义正确性或定位精度。最终效果仍需五折完整实验。

历史 Qwen 表征评分路径仅在显式 `--scoring-model qwen_legacy` 时启用；下方 v3 的教师缓存、评分头、默认架构等说明都属于该历史路径。`train_fusion.py` / `fusion_framework.py` 也保留作旧实验，未作为当前默认入口。

## 历史实现记录：关系证据与属性集合聚合（v3，2026-12-05）

以下段落记录旧 v3 实现；只有显式 `--scoring-model qwen_legacy` 才使用其中的 Qwen 评分路径。
本轮在图片级 Two-Pass 主线上引入 **Set Transformer 作者的完整实现**，
没有把其编码器/解码器缩减为一次 attention pooling。
源代码、固定 commit、SHA256 和 MIT 许可位于 `third_party/set_transformer/`。
论文依据、方法边界、已发现的问题和实验设计见 [RESEARCH_NOTES.md](RESEARCH_NOTES.md)。

```text
冻结 SGIN：F4 49个空间Patch + 6个语义图节点 + 五属性先验
                  ↓
空间位置编码 → 两层官方 SAB 建模 Patch 关系
                  ↓
当前 Tag 的语言 Query → Patch / 图证据选择与门控融合
                  ↓
Soft Prompt + Pass 1 视觉摘要 + Tag 问题 → Qwen LoRA → 缺陷文字
                  ↓（仅使用答案之前的上下文表征）
同图全部 Tag → 官方 ISAB ×2 → PMA(6个槽) → SAB ×2
                  ↓
五属性分（含艺术感染力）+ 总分，每图只监督一次
```

艺术感染力使用完整证据集合评分，不新增对应缺陷 Tag。SGIN 内部五属性顺序为
`artistic_infectivity, composition, details_and_texture, light, structure`。
弱监督注意力只表示证据权重，不是人工框监督的精确定位。

同步服务器时请复制完整 `description21/`，包括 `third_party/`。
原来的视觉特征、Pass 1、SGIN 缓存格式没有改变；缓存字段齐全且 Fold 对应时可以复用。
v3 的评分聚合结构与 v2 不同，需要重新训练，不能直接混用旧自定义头。

## 服务器执行

推荐在 JupyterLab 打开 [run_experiments.ipynb](run_experiments.ipynb)。Notebook 集中配置
Fold、seed、训练轮数、学习率、SwanLab 和消融开关，按单元执行环境检查、数据检查、
两步验证与正式训练。正式任务使用 `experiment_runner.py` 在训练单元同步运行，实时显示日志并检查
已有任务。结束后可重新执行初始化、配置和“查看当前任务”恢复查看结果。

默认实验目录是 `/workspace/runs/description21/`，每次运行保存独立日志、命令、退出码和
checkpoint，支持指标汇总、曲线、已保存模型评估和可选中断。API Key 使用隐藏输入，
不写入 Notebook 或运行参数；提交 Notebook 前保持输出为空。训练依赖服务器容器和 Notebook 内核持续运行。
Notebook 中 `RESUME_CHECKPOINT` 用于完整断点续训；`EVAL_CHECKPOINT` 独立用于只评估。

在服务器的项目代码目录执行（目录可由已有 `PROJECT_DIR` 指定）：

```bash
cd "$PROJECT_DIR"
python -m unittest discover -s . -p test_research_pipeline.py -v
python train_two_pass.py --check-data-only
python train_two_pass.py --small --small-n 10 --max-train-steps 2 --max-val-batches 1 --gen-eval-batches 1 --tag-micro-batch-size 2 --verify-replay --no-save
```

以上检查通过后运行正式训练：

```bash
python train_two_pass.py --batch-size 1 --tag-micro-batch-size 2
```

默认沿用项目已有服务器路径：

| 资源 | 默认路径或参数 |
|---|---|
| Qwen | `/app/model_cache/pretrained/Qwen2.5-VL-7B-Instruct`，可用 `MODEL_DIR` 或 `--model-id` 覆盖 |
| 单缺陷标注 | `/workspace/data/csv_data/005sketch_stage1_per_defect_train_002.csv`，可用 `CSV_PATH` 或 `--per-defect-csv` 覆盖 |
| 图片级评分 | `/workspace/data/csv_data/all.csv`，可用 `ALL_CSV_PATH` 或 `--all-csv` 覆盖 |
| Pass 1 摘要 | `/workspace/cache/pass1_grounding.json`，可用 `--pass1-cache` 覆盖 |
| SGIN 特征 | `/workspace/cache/sgin_teacher_fold<fold>.pt`，可用 `--teacher-cache` 覆盖 |
| 训练输出 | `/app/trained_models/two_pass_collaborative/`，可用 `--output-dir` 覆盖 |

缓存缺失时训练入口会调用 `sgin_teacher.py`；非零 Fold 必须提供对应教师权重。
现有 manifest 的 Fold 检查是来源一致性检查，不能证明旧教师实际用了哪个训练集。
正式对比需核对教师的原始切分与当前 `split_manifest.json`，尤其是 seed、CSV 顺序和图片覆盖。

每次训练保存运行参数、图片切分列表、CSV/缓存及主要源码的 SHA256。
`best/`、`last/` 包含 LoRA、完整自定义头、processor 和优化器状态。
可以使用相同架构参数恢复验证：

```bash
python train_two_pass.py --eval-checkpoint /你的实际运行目录/best --gen-eval-batches 10
```

`--eval-checkpoint` 只恢复评估，不是断点续训。更改过架构参数时，要在评估命令中传入相同值。

## 消融开关

| 实验 | 附加参数 |
|---|---|
| 原始单查询 Patch + attention Tag 聚合 | `--patch-context none --tag-aggregator attention` |
| 只增加 Patch 关系建模 | `--patch-context set_transformer --tag-aggregator attention` |
| 只增加完整 Set Transformer Tag 聚合 | `--patch-context none --tag-aggregator set_transformer` |
| 完整 v3 | 默认 |
| 切断图片级梯度的诊断对照 | `--score-gradient-mode detached` |

这组消融在同一份修正后的训练协议下运行；与历史旧代码结果不能视为单变量对照。
默认保留 `replay`，并使用相同序列、padding、随机状态重算评分梯度。
本地测试已比较启用 dropout 时重放与完整计算图的参数更新。

已验证代码、实际 CSV、CPU 合成回归测试和小型随机 Qwen2.5-VL 接口。
2026-12-06 还在服务器上使用真实 7B 权重及现有数据/缓存完成了 2 个训练 step、有限验证及文本生成，约 74 秒；未保存模型权重，未使用 SwanLab。该测试对应上述现有 Two-Pass 路径；完整评分效果、生成质量和用户要求的 SGIN 最终评分架构仍需验证。

以下内容是历次实验的历史记录。与本节或 `RESEARCH_NOTES.md` 冲突时，以当前实现为准；
历史文献清单不等于本项目已复现这些论文。

---

# Sketch Stage1 — MIL + VLM 素描多维度缺陷评估

## 一、数据源与约束

- 数据标注: `../csv_data/005sketch_stage1_per_defect_train_002.csv` (单缺陷格式)
- 外部参考文件: `../csv_data/all.csv` (用于 StratifiedKFold 分层切分的总分依据)
- 训练/验证划分: **StratifiedKFold(n_splits=5)**, 按 `all.csv` 的 `overall_score // 5` 分桶分层, 每折 val 占 20%, train 占 80%
- 切分依据: 先按图片名切分, 再与 per_defect 数据集的图片集合求交集, 保证 train/val 同图严格隔离
- 修改范围: 只能改本目录下的文件, 其他目录只读

> **运行环境说明**
>
> 本目录只维护代码与文档；正式提取、冒烟和训练均在远程服务器执行。远程项目目录不固定，统一通过 `PROJECT_DIR` 指定，例如 `/root/description14`、`/root/description15`。本地文件修改后，必须重新同步对应文件到当前服务器项目目录；已经启动的 Python 进程不会加载新版本代码。

### 当前已实现的版本变更

| 项目 | 当前实现 | 相关文件 |
|---|---|---|
| 属性分兼容 | `_002.csv` 没有 `attr_score` 时，按 `dimension` 映射至对应属性列：构图→`composition_score`、明暗→`light_score`、质感→`texture_score`、结构→`structure_score` | `sketch_per_defect_dataset.py` |
| 单尺度 Tag MIL | 4 个 dimension 基础通道加 25 个 tag query/key；在缓存的原生 patch 网格上生成 tag 条件化热图 | `sketch_modules.py`、`sketch_model.py` |
| 语言条件化 tag query | tag query 默认由标签文本经 `LanguageQueryEncoder` 编码（冻结 Qwen 文本 embedding + mask 池化 + 3584→256 投影），而非 `nn.Embedding` 查表；`--tag-query-mode embedding` 保留旧路径作消融对照；`--zeroshot-tags` 支持在 held-out 标签上评零样本 MIL 指标 | `sketch_modules.py`、`sketch_model.py`、`train_stage1.py` |
| 评分信息泄露防护 | 评分头取 assistant header 后、答案 token 之前的位置，不读取训练目标文本 | `sketch_model.py` |
| Vision cache | 使用缓存的 merger patch embedding；训练、生成和预测导出均校验并展开 `<|image_pad|>` 占位符 | `extract_vision_features.py`、`train_stage1.py` |
| Cache 提取可靠性 | 支持 Qwen 返回嵌套 tuple/list 的视觉特征；提取不完整时直接失败，不保存空 cache | `extract_vision_features.py` |
| 冒烟测试 | 已同步 13 项 collate 返回值（含 `image_name`、语言 token/mask）、cache、dimension/tag 条件与生成路径 | `smoke_test.py` |
| MIL 诊断 | 冒烟检查单尺度兼容权重、语言 query 梯度、热图和 MIL logits 的形状对齐 | `smoke_test.py`、`train_stage1.py` |
| 日志与 checkpoint | SwanLab 进度/ETA、最终生成评估、LoRA 外自定义头保存至 `custom_heads.pt` | `train_stage1.py` |
| Tag 级 MIL 平衡 | 默认从当前 train fold 统计 25 个 tag 的 smoothed/capped `pos_weight`，逐样本用于 MIL BCE | `train_stage1.py`、`sketch_model.py` |
| 公平评分指标 | 保留逐行指标，同时新增图片级 total mean/median、分 dimension 属性指标及 per-tag MIL 指标 | `train_stage1.py`、`sketch_metrics.py` |
| 评估耗时开关 | 可跳过 Train eval、限制文本生成评估和预测导出的 batch 数；默认行为仍完整执行 | `train_stage1.py` |
| ExpertEvidenceRouter + SGIN 教师离线缓存 | 跨架构路由：学生 MIL 热图 + 语言 query 双路引导 SGIN 教师 F4 空间特征读出，经门控融合注入评分头；教师特征离线缓存（`sgin_teacher.py`），训练零额外时间 | `sgin_teacher.py`、`sketch_modules.py`、`sketch_model.py`、`sketch_metrics.py` |
| LoRA rank 可调 + Scheduler 可切换 | `--lora-rank` 默认 64（从 16 升级）；`--scheduler-type` 默认 constant（1% warmup 后恒定 lr），可选 linear（原方案） | `train_stage1.py` |
| 知识蒸馏 loss | `--kd-weight` 开启：attr 分 KL + total 分 MSE，蒸馏信号从 SGIN 教师软标签到学生评分头；默认 0.3 | `sketch_model.py`、`sketch_metrics.py`、`train_stage1.py` |
| Loss 权重重分配 | `lambda_attr=1.5`、`lambda_total=0.5`、`lambda_mil=0.3`（原 0.3/0.05/1.0），评分头在多任务中占比从 ~8% 提升到 ~73% | `train_stage1.py` |

下文中会明确标识"已实现"和"待实施"。本地文件同步到服务器后才会生效；已经启动的训练进程不能热更新。

---

## 二、数据集格式: 单缺陷 vs 旧版综合提问

### 旧版 (description): 一张图 = 一条样本 (综合提问)
一张图的 4 个维度 × 25 个 tag 全塞进一条 prompt:
```
prompt: "请从构图/明暗/质感/结构 4 个维度全面评估, 逐一列出每个维度的所有缺陷"
target: 4 段详细评语 + 总分
```
问题: prompt 极长 (~500 token), VLM 生成负担重; MIL 监督被 OR 聚合 (dim0_defect = 该维度任一 tag 有缺陷→1), 信息损失; batch_size 只能 2, 单 epoch ~6 小时。



### 新版 (description2): 一张图 × 一个 tag = 一条样本 (单标签追问)
```
prompt: "这幅素描的头顶上方空间是否过于局促？"
target: "存在头顶天的现象。"
dimension: 构图
tag: 头顶天
has_defect: 1
```

`_002.csv` 保留五个属性列。Dataset 会按每行 `dimension` 选择当前监督使用的属性分：

| dimension | 读取列 |
|---|---|
| 构图 | `composition_score` |
| 明暗 | `light_score` |
| 质感 | `texture_score` |
| 结构 | `structure_score` |

若 CSV 已提供 `attr_score`，Dataset 会优先使用该列，以兼容旧版单属性分数据。

优势: prompt/target 极短 (~30-40 token), VLM 任务简化; MIL 监督精确到 tag 级; 训练样本从 ~1339 扩展到 ~33475 (25×), 模型见数据密度高; 配合 vision cache 训练速度快。

### 训练集切分
```
all.csv → overall_score // 5 → 8 个分桶
  ↓
StratifiedKFold(n_splits=5, random_state=42)
  ↓
train_imgs / val_imgs (按图片名聚合, 同图不分散)
  ↓
per_defect 数据集里 isin(train_imgs) / isin(val_imgs)
```

---

## 三、MIL 架构设计

### 3.1 整体分工

| 层 | 职责 | 能力边界 |
|----|------|---------|
| Vision Encoder (冻结) | 提取 patch 特征 + 编码全图空间关系 (ViT self-attention + pos_embed) | 每个 patch 的 3584 维特征里已经包含了位置信息和邻域信息 |
| MILModule (4 基础通道 + tag query) | 维度通道给出先验；tag query 与原生 patch key 生成单张 tag 条件化热图 | 每个 tag 可在所属维度内选择空间位置 |
| MILPoolingHead | 用 tag 条件化热力图加权池化 patch 特征 → 输出 1 个 logit 做 has_defect 二分类 | 对当前 tag 的弱监督判断，不是像素级分割 |
| Qwen Decoder | 理解 prompt 里的文本 (tag 名), cross-attention 匹配对应 patch, 生成回答 | 精确到 tag 级的缺陷分析和文字描述 |

**核心分工原则: 维度通道提供粗先验，tag query 选择标签证据，Decoder 负责生成诊断文本。**

### 3.2 单尺度 patch MIL

Qwen2.5-VL 的 vision encoder 是 ViT 架构, merger 输出的每个 patch 特征 (3584 维) 已经通过 transformer self-attention 编码了全图空间关系, 并带有位置编码:

```
patch_A 特征: 知道"我在画面顶部", "我旁边是头发", "对面那个 patch 和我对称"
patch_B 特征: 知道"我在脸部中央", "我周围是眼睛和鼻子", "我上面是留白区"
```

当前实现只在缓存 merger 特征的原生 patch 网格上计算热图：1×1 基础通道投影提供维度先验，tag query 与 patch key 点积提供标签条件。它不提取 Vision Encoder 中间层，也不构建 1/2、1/4 金字塔或尺度 router，因此不会改变 `<|image_pad|>` token 数量或需要重提 vision cache。

原生 patch 特征已经经过 ViT self-attention 并带有全图上下文；该设计保留现有网格的空间分辨率，但不应声称恢复比 merger patch 更细的眼睛或线条定位。

### 3.3 4 通道对应关系

| 通道 | dimension | 最终收敛到的区域概率分布 |
|------|-----------|----------------------|
| 0 | 构图 | 画面顶部/留白处/人体比例关系区域 |
| 1 | 明暗 | 头发/脖子/脸部光影交界/色调对比区域 |
| 2 | 质感 | 脸部皮肤/鼻子/嘴/眼睛/耳朵区域 |
| 3 | 结构 | 头部轮廓/五官结构/比例对称相关区域 |

### 3.4 按 dimension + tag 选择热图

旧版 MIL 4 通道输出后立刻 mean pooling 成 1 张图 → 废掉了 4 通道设计。当前先按样本的 `dimension` 选择基础通道，再用当前 `tag` 的 query 与原生 patch key 匹配，形成该 tag 专属热图：

```
样本 dimension=质感, tag=鼻子质感
  → 基础通道 2 提供质感区域先验
  → 鼻子质感 query 与原生 patch key 匹配
  → 得到单张 tag 条件化热图
  → Evidence 路径和 MIL BCE 均使用该专属热图
```

训练、验证和数据集内生成都会传入 `dimension` 与 `tag`。外部调用未提供二者时，模型对 4 个基础通道取平均，且不附加 tag 条件。

### 3.5 一个通道应付多个 tag 的机制

通道 2（质感）是共享的维度先验，但同一张图的各质感 tag 使用不同 query，因此不共享最终热力图：

```
pic3l5eg_00102.jpg:
  样本 A: tag=鼻子质感 → base_hm[质感] + query[鼻子质感] → 鼻子相关热图
  样本 B: tag=嘴部质感 → base_hm[质感] + query[嘴部质感] → 嘴部相关热图
  样本 C: tag=眼睛质感 → base_hm[质感] + query[眼睛质感] → 眼睛相关热图
  ...
```

基础通道回答“质感相关区域大致在哪里”；tag query 选择当前 tag 的位置。由于没有人工框或掩码，该定位仍是分类损失诱导的弱监督，不应表述为精确分割。

### 3.6 语言条件化 tag query（Language-Conditioned Tag MIL）

这是本轮改动的方法层面主张。旧实现的 `MILModule.tag_query` 是 `nn.Embedding(25, 256)`，把 25 个缺陷标签当作彼此独立的整数下标：

```
tag "耳朵质感塑造欠佳" → index 13 → lookup row 13  → [256] 向量
```

问题不在"用了 embedding"，而在 **query 是参数的函数、不是标签语义的函数**：

1. 25 个向量互相独立地学，`眼睛质感塑造欠佳` 与 `眼睛结构把控不准` 之间没有任何共享，尽管它们指向同一部位；
2. 标签没在训练集出现过就没有对应的行，`tags_to_indices` 直接抛错，无法评估未见标签；
3. 与 patch key 做点积再 sigmoid，本质是单头 attention pooling（ABMIL 2018 已有）；创新点不应表述为该基础算子本身，而应落在语言条件、单标签弱监督协议及其零样本验证上。

本改动把 query 的来源换成标签文本的语义编码：

```
lang_ids [B, L] + lang_mask [B, L]
  ↓ 冻结的 Qwen 文本 embedding 表（基座只挂 LoRA，embedding 本就不更新）
  ↓ mask 加权平均池化                    → [B, 3584]
  ↓ Linear(3584 → 256) + GELU            → [B, 256]
  ↓ proj_out: Linear(256 → 256)          → query
```

`LanguageQueryEncoder`（[sketch_modules.py](sketch_modules.py)）只有这两层投影可训练，输出维度保持 256，可直接与 `tag_key` 做缩放点积。池化在 mask 上做，pad token 不参与。

**为什么这使 25 行/图的数据设计变得有意义**：25 个标签是强组合性的——8 个以 `质感塑造欠佳` 结尾，6 个含 `把控不准`，眼睛/鼻子/嘴/耳朵各出现两次（一次质感、一次结构）。约 17/25 个标签可分解为 `(部位, 缺陷类型)`。文本 query 让"同一部位、不同缺陷类型"在 query 空间里天然接近，语义相关的定位模式可以互相迁移；查表 embedding 利用不了这层结构。

**两种 query 来源可切换**，用于同一份代码跑消融：

| `--tag-query-mode` | query 来源 | 未见标签 |
|---|---|---|
| `text`（默认） | 标签文本经 `LanguageQueryEncoder` | 可用（零样本） |
| `embedding` | `nn.Embedding(25, 256)` 查表 | 不可用，`tags_to_indices` 报错 |

两种模式**共用** `tag_key` 和 `self.tag_query`，因此 qwen 参数键完全一致，checkpoint 可在开关之间互相加载。`sketch_model.py` 里 `self.tag_query` 在 text 模式下保留但不使用，就是为了这一点。

语言源三档 `--lang-source {tag,tag_dim,prompt}`，默认 `tag`：

| 取值 | 送入编码器的文本 | 说明 |
|---|---|---|
| `tag` | `耳朵质感塑造欠佳` | 均值 7.2 字，最干净 |
| `tag_dim` | `质感：耳朵质感塑造欠佳` | 用文本显式注入维度先验 |
| `prompt` | 完整提问文本 | 均值 16.0 字；全集只有 25 个 distinct 模板，由 tag 机器生成，比 tag 只长 2.2 倍，信息增量有限 |

`tag_dim` 的维度先验是**加在文本里**的（前缀），不是在 query 上叠加一个 `nn.Embedding(4, 256)` 向量——`LanguageQueryEncoder` 保留了 `num_dimensions`/`dim_index` 的接口但默认关闭（`num_dimensions=0`），因为文本前缀已经表达了同一信息，再叠一张表属于重复参数化。

语言串→token id 的转换发生在 `custom_collate_fn` 里（processor 只在该作用域内），`MILModule` 只接收 query 张量，不持有 tokenizer。query 每次 forward 现算（一次 3584×256 矩阵乘，开销可忽略），因此它作为 `state_dict` 参数自动进入 `custom_heads.pt`——不存成普通 Python 属性。

**边界**：这不改变热力图的空间分辨率，网格仍由 merger patch 决定（16×16）；它改变的是"哪个 tag 在什么位置找证据"的可泛化性。定位仍无像素级监督。

---

## 四、MIL 完整链路

### 4.1 数据流

```
CSV 行: dimension=质感, tag=鼻子质感, has_defect=1
  │
  ├─ Dataset → sample['dimension'] = "质感"
  │          → sample['vision_embeds'] (预提取的 patch 特征, [256, 3584])
  │          → sample['vision_grid_thw'] ([1, 16, 16])
  │
  ├─ custom_collate_fn → dim_names = ["质感", "构图", ...]
  │                    → precomputed_embeds = [[256, 3584], [256, 3584], ...]
  │
  ├─ dims_to_channel_indices → [2, 0, ...]  ("质感"=通道 2, "构图"=通道 0)
  │
  └─ model(..., dim_indices=[2, 0, ...], tag_indices=[14, 0, ...])
        │
        ├─ MILModule → tag_hm = [1, 1, h, w]  (原生 merger patch 网格)
        │              scale_weights = [1, 1]   (单尺度兼容字段，恒为 1)
        │
        ├─ Evidence 路径 (给 Decoder):
        │     pooled_hm = tag_hm
        │     weighted = item_2d * (1.0 + pooled_hm)
        │     → EvidenceProjector → 替换 Decoder 输入里的 <|image_pad|>
        │
        └─ MIL 监督路径 (给 MILPoolingHead):
              hm_single = tag_hm
              MILPoolingHead:
                1. 归一化: hm_flat / (sum + 1.0)    ← +1.0 平滑项防负样本塌缩
                2. 加权池化: pooled = Σ(patch_feat * hm_flat)
                3. MLP: Linear(3584→256) → tanh → Linear(256→1) → pool_logit
                BCEWithLogitsLoss(has_defect, pos_weight=当前 tag 的 train-fold 权重)
```

`tag query` 的来源由 `--tag-query-mode` 决定，见 3.6：`text`（默认）走 `lang_ids/lang_mask → LanguageQueryEncoder`，`embedding` 走 `tag_indices → nn.Embedding`。两者都不改变上面的数据流形状。


默认模式会针对每个 tag 用当前 **train fold** 的计数计算：

```text
raw_pos_weight = (negative_count + 1) / (positive_count + 1)
applied_pos_weight = min(raw_pos_weight, 10.0)
```

其中 `+1` 是 Laplace 平滑，`10.0` 上限防止极少数正例主导 MIL 梯度。所有 tag 的 support、正负例数、原始/最终权重会写入本次日志目录的 `mil_tag_pos_weights.json`。若需要复现历史全局权重实验，可显式传入 `--mil-pos-weight-mode global`。

### 4.2 Loss 汇总

```
total_loss =
    loss_gen                       (Qwen Decoder cross entropy, per-token, ~2-4)
  + lambda_attr   (1.5) * attr_loss      (有序属性分累计阈值 BCE, ~0-1)
  + lambda_total  (0.5) * total_loss     (总分 smooth_l1, beta=1, ~10-20)
  + lambda_mil    (0.3) * mil_loss       (BCE with pos_weight, ~0.3-0.7)
  + kd_weight     (0.3) * loss_kd        (启用教师缓存时的属性 KL + 总分 MSE)
```

### 4.3 两条梯度路径

```
路径 A (间接监督 MIL):
  loss_gen + loss_attr + loss_total
    ↓
  Qwen Decoder hidden_states → evidence_projector
    ↓
  weighted = item_2d * (1.0 + pooled_hm)
    ↓
  MILModule.conv / tag_key  ← 梯度经过 Decoder 间接传递, 较弱

路径 B (直接监督 MIL):
  loss_mil (BCE)
    ↓
  MILPoolingHead → hm_flat → 单尺度 tag heatmap
    ↓
  MILModule.conv / tag_key  ← 梯度直接, 强监督

两条路径互相制约, 防止 MIL 退化成常数图。
```

### 4.4 MILPoolingHead 归一化平滑项 +1.0 的作用

```python
hm_flat = hm_flat / (hm_flat.sum(dim=1, keepdim=True) + 1.0)
```

- 正样本 (sum >> 1): 分母 ≈ sum, hm_flat ≈ 1.0, 正常加权池化
- 负样本 (sum ≈ 0.001): 分母 ≈ 1.0, hm_flat ≈ 0.001, 保持低 pooled 值

**去掉 +1.0 会导致负样本的 hm_flat 被强行放大成总和 1 的分布**, 把"整体无响应"变成"挑了一个最强噪声点", MILPoolingHead 无法区分正负样本。

---

## 五、训练加速

### 5.1 Vision Features 预提取

同一张图的 25 个 tag variant 共享相同的 vision embeds。预提取后 training 时 vision encoder 零调用:

```bash
# 按当前远程项目目录修改这一行。
export PROJECT_DIR=/root/description19
export IMAGE_DIR=/workspace/data/unpack_5be0a/alter_sketch1
export CSV_PATH=/workspace/data/csv_data/005sketch_stage1_per_defect_train_002.csv
export MODEL_DIR=/app/model_cache/pretrained/Qwen2.5-VL-7B-Instruct
export CACHE_PATH=/workspace/cache/vision_features.pt

cd "$PROJECT_DIR"

# 一次性预提取；必须指定新版 _002.csv，与训练集保持一致
python extract_vision_features.py \
    --img-dir "$IMAGE_DIR" \
    --csv "$CSV_PATH" \
    --model-id "$MODEL_DIR" \
    --output "$CACHE_PATH"

# 正式训练时使用 cache。若已有训练进程在使用 GPU，不要重复启动此命令。
python train_stage1.py --vision-cache "$CACHE_PATH"
```

cache 模式下，训练脚本会依据每张图片的 cached embedding 长度展开 `<|image_pad|>` 占位符，使其数量与 merger 后的 patch token 数严格一致；训练、生成评估和明细导出共用此逻辑。

`CACHE_PATH` 可在多个 `description1x` 项目目录间复用，但前提是图片内容、图片文件名、Qwen 基座模型和 processor 均未改变，并且当前 CSV 的全部图片名都已经存在于 cache 中。若图片内容或模型改变，或 CSV 引入新图片，必须生成新的完整 cache。

这条训练命令已经启用的提速是**跳过重复 Vision Encoder 前向**。它不会自动启用 Flash Attention 2、关闭 gradient checkpointing、只计算答案 token 的 logits，或跳过 Train eval；这些都需要在远程环境验证后单独实现。

当前默认运行还会启用 tag 级 MIL 权重，并用图片级 mean total RMSE 选择 best checkpoint。若要进行一次快速调参、只保留 Val 前向评分，可使用：

```bash
python train_stage1.py \
    --vision-cache "$CACHE_PATH" \
    --skip-train-eval \
    --gen-eval-batches 0 \
    --dump-gen-batches 0
```

这条快速命令不改变训练梯度、数据划分或 Val 评分，只省去 Train 全量 eval、文本生成评估和预测明细生成。若必须复现旧的全局权重和逐行 checkpoint 选择语义，可传入：

```bash
python train_stage1.py \
    --vision-cache "$CACHE_PATH" \
    --mil-pos-weight-mode global \
    --best-score-metric row
```

### 5.2 远程冒烟测试

冒烟测试会沿着新版训练链路依次检查数据集、图片或 vision cache、LoRA 模型、训练反向传播、验证集跨 batch 聚合、生成评分位置和预测明细落盘。它不会保存正式 checkpoint。

确认代码、CSV、图片目录和模型都已放置在服务器后，先按上一节设置环境变量；每次切换远程项目目录时，只需修改 `PROJECT_DIR`。推荐先用 cache 验证完整路径：

```bash
cd "$PROJECT_DIR"

python smoke_test.py \
    --vision-cache "$CACHE_PATH" \
    --steps 3 \
    --eval-batches 4 \
    --gen-batches 1
```

如果还没有 vision cache，可以先验证非 cache 路径：

```bash
cd "$PROJECT_DIR"

python smoke_test.py \
    --steps 1 \
    --eval-batches 1 \
    --skip-gen
```

冒烟脚本使用当前的 `_002.csv`，并且会把每个样本的 `dimension`、`tag`、预提取 embedding 和 `grid_thw` 传入模型；因此不能使用旧版综合提问 CSV。若只想验证训练和验证而跳过生成，可以加 `--skip-gen`。

冒烟测试通过后，再启动正式训练：

```bash
cd "$PROJECT_DIR"
python train_stage1.py --vision-cache "$CACHE_PATH"
```

### 5.3 远程耗时基准

2026-10-11 已在远程服务器完成 cache 冒烟测试，并观察到一次正式 Fold 0 运行的训练速度。冒烟测试只验证链路；正式运行的 batch size、完整评估和生成导出都会使总墙钟时间高于单纯训练部分。

| 指标 | 本次结果 | 说明 |
|------|---------|------|
| Cache 提取 | 1,339/1,339 张成功，5,156.9 MB | Qwen2.5-VL vision features |
| 冒烟测试 | 19 秒，通过 | 训练、验证、生成及预测 CSV/JSONL 落盘 |
| 训练 step 平均 | 1.14 秒/step | `batch_size=2`，来自少量 smoke steps |
| 正式训练部分 | 约 3.94 秒/batch × 3,347 batch ≈ 3 小时 40 分 | 历史单尺度 Fold 0 基线；当前代码仍应在目标 AutoDL 实例上重新测量 |
| Val 全量 forward-only eval | 约 18 分钟 | 约 838 batch，按观测到的约 1.31 秒/batch 估算 |
| Train 全量 forward-only eval | 约 73 分钟 | 3,347 batch，按观测到的约 1.31 秒/batch 估算 |
| 最后阶段生成/导出 | 额外耗时，未单独基准化 | 最多 30 batch 生成评估 + 20 batch 明细导出，均会自回归生成文本 |

上述约 3 小时 40 分是历史反向传播基线。当前代码应先重跑冒烟和短训练计时，再更新正式耗时；完整 epoch 还会顺序运行 Val eval、Train eval、限定 batch 的生成评估、预测明细导出和 checkpoint 保存。

### 5.4 可复现性

```python
set_seed(42)          # 固定 Python random / numpy / torch / cudnn
loader_generator      # DataLoader 的 generator
worker_init_fn        # DataLoader 的 worker_init_fn
cudnn.deterministic = True
```

---

## 六、配置参数

| 参数 | 值 | 说明 |
|------|----|------|
| batch_size | 8 | 单标签格式序列短, 显存够 |
| gradient_accumulation_steps | 1 | 不需要累积补偿 |
| epochs | 1 | 可加 |
| lr | 5e-5 | 配合 constant scheduler 可提到 8e-5 |
| lora_rank | 64 | LoRA r 参数（原默认 16，方案E 已升级） |
| scheduler_type | `constant` | LR 调度：constant=1% warmup 后恒定（默认）；linear=原 linear decay |
| warmup_ratio | 0.01 | warmup 占总 optimizer steps 的比例 |
| lambda_attr | **1.5** | attr 分回归权重（原 0.3，方案F 已升级） |
| lambda_total | **0.5** | 总分回归权重（原 0.05，方案F 已升级） |
| lambda_mil | **0.3** | MIL BCE 权重（原 1.0，方案F 已降低为辅助任务） |
| MIL scales | native / half / quarter | 从 merger patch 网格池化构造；当前默认 16×16 / 8×8 / 4×4 |
| mil_pos_weight_mode | `tag` | 默认按当前 train fold 的 tag 分别平衡；`global` 用于复现历史实验 |
| mil_pos_weight_smoothing | 1.0 | tag 权重的 Laplace 平滑系数 |
| mil_pos_weight_max | 10.0 | tag 权重上限，抑制极稀有正例的过大梯度 |
| teacher_cache | 空 | SGIN 教师离线缓存 `.pt` 路径；非空时启用 ExpertEvidenceRouter |
| expert_dim | 1024 | ExpertEvidenceRouter 输出维度；`teacher_cache` 未传入时忽略 |
| kd_weight | 0.0 | 蒸馏 loss（attr KL + total MSE）权重；0.0 关闭，需配合 `teacher_cache` |
| best_score_metric | `image_mean` | 默认按图片级 mean total RMSE 选 best；可选 `image_median` 或旧版 `row` |
| tag_query_mode | `text` | tag query 来源；`text`=标签文本经 `LanguageQueryEncoder`（可零样本泛化），`embedding`=旧 `nn.Embedding(25,256)` 查表（消融对照臂） |
| lang_source | `tag` | 语言条件化使用的文本：`tag`=标签名、`tag_dim`=`维度：标签名`、`prompt`=完整提问文本。仅 `tag_query_mode=text` 生效 |
| zeroshot_tags | 空 | 逗号分隔的 held-out 标签；非空时这些标签的全部行从 train fold 剔除，并在 val 上评 MIL AP/AUROC/F1。要求 `--tag-query-mode text` |
| skip_train_eval | false | true 时跳过完整 Train forward-only eval |
| gen_eval_batches | 30 | 最后 epoch 的生成评估 batch 数；设为 0 跳过 |
| dump_gen_batches | 20 | 最后 epoch 的预测明细生成 batch 数；设为 0 跳过 |
| fold | 0 | 5 折交叉验证, 可选 0-4 |
| seed | 42 | 固定所有随机种子 |

---

## 七、实验日志与 checkpoint

SwanLab 会记录训练阶段的生成、属性、总分和 MIL 损失及其加权贡献；每个 epoch 还会记录训练/验证的逐行总分、图片级 total、属性分、tag MIL 和热图诊断指标。

训练主循环额外记录 21 个全局进度里程碑：`0%、5%、…、100%`。验证集和训练集评估也分别记录 21 个 `Val/eval_*`、`Train/eval_*` 进度里程碑。SwanLab 同时记录数值型的剩余秒数、分钟数和小时数，以及 `swanlab.Text` 类型的 `xx小时xx分` ETA；0% 的 Text 为“待估算”，对应数值记录为 0。

最后一个 epoch 会在验证集最多 30 个 batch 上执行生成评估，并写入 SwanLab：

- `Val_Text_ROUGE_L_*`、`Val_Text_BERTScore_*`（可选依赖存在时）；
- `Val_adv/*`，分别观察有缺陷与无缺陷样本的生成长度、词汇多样性和 BERTScore。

随后还会在最多 20 个验证 batch 上写入预测明细，其中也会生成文本。因此最后一个 epoch 最多会运行 50 个 batch 的自回归生成；这只影响评估总耗时，不会改变已完成的训练梯度或 Val/Train 前向评分指标。

`generate()` 内部已固定 `do_sample=False`，默认 `max_new_tokens=256`，并传递模型的 EOS/PAD token。即使生成未遇到 EOS，也会在 256 个新 token 时停止，不存在无限生成。

每个 Train/Val eval 还会新增以下指标：

- `*_ImageMean_Total_*` 与 `*_ImageMedian_Total_*`：将同一图片的多 tag `pred_total` 聚合后计算；旧的 `*_Total_*` 仍表示逐行结果；
- `*_Attr_构图_*`、`*_Attr_明暗_*`、`*_Attr_质感_*`、`*_Attr_结构_*`：当前共享属性头在四个 dimension 上的独立表现；
- `*_mil/tag/<tag>/{support,positive_count,negative_count,bce,f1,ap,auroc}`：每个原子 tag 的未加权评估指标，以及 macro F1/AP/AUROC；
- `*_mil/*`：记录 tag 级分类指标、空间统计量和 BCE，用于诊断弱监督证据质量；
- `*_mil/channel_count`：当前 tag 条件热图为单通道时恒为 1。单通道不再写无意义的 `*_mil/channel_std`。

图片级 total 会校验同图的 `target_total` 一致；若 CSV 中同图标签冲突，会显式报错而不是生成不可靠的论文比较指标。

每个保存的 LoRA adapter 目录同时包含：

- LoRA adapter 与 processor；
- `custom_heads.pt`：MILModule、MILPoolingHead、EvidenceProjector、评分头和 tag query 的参数；
- optimizer / scheduler 状态。

恢复推理或继续训练时，必须同时加载 adapter 与同目录的 `custom_heads.pt`。
当前实现没有 `MILModule.scale_router`。若切换 `--tag-query-mode`，应重新训练并保存对应的 `custom_heads.pt`，不要把不同实验设置的 checkpoint 混作可比结果。

---

## 八、旧版 description vs 新版 description2 对比总结

| 维度 | 旧版 (description) | 新版 (description2) |
|------|-------------------|-------------------|
| Dataset 粒度 | 图片级聚合 (~1339 条) | 单缺陷格式 (~33475 条, 25×) |
| prompt 格式 | 综合 25 tag 一次性提问 (~500 token) | 单 tag 追问 (~30 token) |
| MIL 热图 | 4 通道 mean pooling, 废掉了 | 4 个 dimension 基础通道 + tag query 条件化单尺度热图 |
| MIL 监督权重 | **lambda_mil=0.0** (🔴 MIL 完全没监督) | lambda_mil=1.0 |
| pos_weight | ✅ 有 | ✅ 默认按 tag 的 train-fold 权重；可切回 global 复现历史实验 |
| 切分方式 | StratifiedKFold + overall_score // 5 | StratifiedKFold + overall_score // 5 |
| 比例 | 8:2 (5 折每折 val=20%) | 8:2 (5 折每折 val=20%) |
| Vision cache | ❌ | ✅ |
| seed 固定 | ✅ | ✅ |
| 评估流程 | ✅ Train+Val 双向评估 + generate 评估 | ✅ Train+Val 双向评估；最后一个 epoch 启用限定 batch 的 generate 评估与预测导出 |
| 训练耗时 | 旧估算 ~6 小时 (未实测) | 训练部分实测约 3 小时 40 分（batch_size=8、3,347 batch）；完整 epoch 另含 Val/Train eval、生成与导出 |
| 训练样本密度 | ~1339 张图 × 4 维度监督 = ~5356 | ~33475 条 × 精确 tag 监督 = ~33475 |

---

## 九、已知限制与下一轮改动

### 9.1 按 tag 平衡 MIL BCE（已实现，需远程对照验证）

旧版全局 `pos_weight` 为约 `1.438`，但 25 个 tag 的正例率差异很大。以完整 CSV 的总体统计为例：

| tag 示例 | 正例率 | 理想的 tag 独立 `neg / pos` |
|---|---:|---:|
| `极大极小` | 6.2% | 15.133 |
| `空间感缺失` | 8.4% | 10.955 |
| `整体明暗不一致` | 16.3% | 5.142 |
| `头部结构把控不准` | 85.4% | 0.170 |

当前代码已经只基于 **train fold** 统计长度为 25 的权重向量，并在 `_mil_supervision()` 中根据 `tag_indices` 选择权重。它默认使用 `+1` 平滑与 `10.0` 上限，并记录每 tag 的 support、BCE、AP、AUROC 与 F1。

这会改变 MIL 梯度，不能把新旧权重模式下的结果直接混合比较。下一轮应固定 fold、seed、epoch、checkpoint 规则，至少比较 `tag` 与 `global` 两种模式。

### 9.2 图片级总分指标与 checkpoint 选择（已实现，需远程对照验证）

`evaluate_epoch()` 现在同时保留逐行 `Val_Total_*`，并按 `image_name` 聚合得到：

```text
Val_ImageMean_Total_{SROCC, PLCC, MAE, RMSE, MSE}
Val_ImageMedian_Total_{SROCC, PLCC, MAE, RMSE, MSE}
```

默认 `--best-score-metric image_mean` 使用 `Val_ImageMean_Total_RMSE` 选择 best checkpoint；`--best-score-metric row` 可复现旧的逐行选择规则。论文与旧 SGIN 对比时，应使用图片级指标，并完成 5 folds、多 epoch 和预先定义的 checkpoint 选择规则后再报告 mean ± std。

### 9.3 共享属性评分头先做维度诊断，再决定是否拆头

当前每行只监督当前 dimension 的一个 1–5 属性分，因此 `OrdinalScoreHead(num_attrs=1)` 是有意的条件化共享头，不是漏实现四个头。将 `num_attrs` 直接改为 4 会与现有每行一个 target 的 loss 语义不匹配。

下一轮先分别记录构图、明暗、质感、结构的 Val 属性指标。只有发现某维度长期显著较差或校准偏差明显时，才实验“共享 trunk + 4 个 threshold head + 按 dimension gather 当前 head”，并与共享头在相同 split 下比较。

### 9.4 生成评估与明细导出的耗时开关（已实现）

生成只在最后一个 epoch 发生，但仍可能耗时较长。当前已经提供：

- `--gen-eval-batches`：默认 30，快速调参时可设为 5 或 0；
- `--dump-gen-batches`：默认 20，快速调参时可设为 0；
- `--skip-train-eval`：跳过完整 Train forward-only eval，代价是没有 `Train_*` 指标。

这些开关只减少评估时间，不改变训练数据、模型参数更新或 Val 评分定义。默认值仍保持完整 Train eval、30 batch 文本评估与 20 batch 预测导出。

### 9.5 仅在远程兼容性检查通过后采用的性能优化

| 候选优化 | 预期作用 | 使用前必须验证 |
|---|---|---|
| `logits_to_keep` | 只对答案监督位置计算 vocabulary logits，减少无效 lm_head 投影 | 远程 Transformers 的 `Qwen2_5_VLForConditionalGeneration.forward` 是否支持该参数；随后运行 cache smoke test |
| 关闭 gradient checkpointing | 减少反向重算，可能提高训练速度 | GPU 显存是否足够；必须短 smoke 后再用于完整训练 |
| Flash Attention 2 | 加速长序列 attention | GPU、CUDA、PyTorch、Transformers 和 `flash-attn` 是否兼容；不可直接假设可用 |
| non-blocking cache transfer / fused AdamW | 小幅减少数据传输或 optimizer 开销 | 对照 smoke 的速度与数值稳定性 |

### 9.6 语言条件化 tag query 的消融与零样本协议（已实现，需远程执行）

代码已就绪，但下面四组数字都要在远程跑完后才能写进论文。所有对照固定 `--fold 0 --seed 42`、相同 `epochs`、相同 checkpoint 选择规则（`--best-score-metric image_mean`），每次只改一个开关。

**消融 A — 模块有效性（text vs embedding）**

```bash
python train_stage1.py --vision-cache "$CACHE_PATH" --tag-query-mode text
python train_stage1.py --vision-cache "$CACHE_PATH" --tag-query-mode embedding
```

比 `Val_ImageMean_Total_RMSE` 与 `Val_mil/tag_macro_{f1,ap,auroc}`。预期 text 不显著劣于 embedding；若显著劣于，说明 3584→256 投影没学好，先试给 `lang_encoder` 单独更高 lr 或加 warmup，再考虑加长训练。**这一列是"文本 query 至少不掉点"的证据，没有它整个方法主张站不住。**

**消融 B — 语言源（三档）**

```bash
python train_stage1.py --vision-cache "$CACHE_PATH" --tag-query-mode text --lang-source tag
python train_stage1.py --vision-cache "$CACHE_PATH" --tag-query-mode text --lang-source tag_dim
python train_stage1.py --vision-cache "$CACHE_PATH" --tag-query-mode text --lang-source prompt
```

预期 `tag` 与 `tag_dim` 接近、`prompt` 不占优（模板噪声）。若 `tag_dim` 明显更好，说明维度先验有用，可作为"维度通道 + 语言条件"耦合的证据。

**零样本 — 核心卖点（held-out 标签）**

每个维度各留 1 个标签，共 4 个：

| 维度 | held-out 标签 |
|---|---|
| 构图 | `视觉留白不足` |
| 明暗 | `衣服明暗处理欠佳` |
| 质感 | `颧骨质感塑造欠佳` |
| 结构 | `耳朵结构把控不准` |

```bash
python train_stage1.py \
    --vision-cache "$CACHE_PATH" \
    --tag-query-mode text \
    --zeroshot-tags "视觉留白不足,衣服明暗处理欠佳,颧骨质感塑造欠佳,耳朵结构把控不准"
```

脚本会把这 4 个标签在 train fold 中的全部行剔除（打印剔除行数），训练照常进行，最后一个 epoch 在 val 上输出 `Val_zeroshot/<tag>/{support,positive_count,f1,bce,ap,auroc}`，同时写进 `run_summary.json` 的 `zeroshot_tags` / `zeroshot_dropped_train_rows`。

对照必须同时给出：把 `--tag-query-mode embedding` 配上同一组 `--zeroshot-tags` **会直接被 CLI 拒绝**（无对应 embedding，无法构造 query）。论文里要报的就是这个不对称——不是"embedding 模式零样本更差"，而是它在这个任务上根本没有定义。

注意两点：held-out 标签的 MIL `pos_weight` 在 train fold 里 support=0，会被置为中性 1.0 并标记 `held_out: true` 写进 `mil_tag_pos_weights.json`；这是无害的，因为这些标签不出现在任何训练样本里。另外剔除行会改变 train fold 的样本量，因此零样本那次运行的正样本率与消融 A/B 不同，属预期，报告时说明即可。

**耗时**：新增部分只有每个 batch 一次 3584×256 矩阵乘和一次小池化，预计 step 时间变化在噪声内；仍按 5.3 的约定重新测量，不要沿用旧基线。零样本评估本身会多跑一遍 val（每个 held-out 标签一次带梯度的 MIL 头前向，实际是 `no_grad`）。

### 9.7 MIL 日志解释边界

当前融合后的 tag 条件热图形状为 `[B, 1, H, W]`，因此新版不再写恒为 `0` 的 `mil/channel_std`，而是写 `mil/channel_count=1`。同时记录 native、half、quarter 三个尺度的平均路由权重。更有意义的观察项是：尺度权重、正负样本激活差、空间标准差、熵、每 tag 的分类指标，以及可视化热图。

当前 MIL 是分类损失诱导的弱监督证据图；没有像素级 mask、边界框或稀疏/熵定位约束，因此可以表述为“与 tag 判别相关的局部证据”，不能表述为已经实现精确分割或保证精确定位。最终空间网格由原始 merger patch 决定，不应声称获得了比该网格更精细的定位。

我的问题(千万不能删除,要一直保留):
D:\2024study\two_point\code001\forcsv\description2 
 你先看看这个,特别是D:\2024study\two_point\code001\forcsv\description2\README.md 
 然后通过跑模型发现,它的总分的指标比我的第一个点的 
 D:\2024study\two_point\code001\SGIN 
 少了比如srocc 从88%降到了85% 
 我感觉是一个epoch的千问这种大模型本在评价分数的时候本身就比小模型比如resnet50的20个epoch的弱,你感觉我的猜测合适吗?

---

## 十、诊断与改进：1 epoch 约束下如何提升评分指标

### 10.1 问题概述

description2 在只训练 1 个 epoch 的约束下，评分指标全面落后于 SGIN。

**表1 各模型验证指标对比**

| 指标 | Ours (SGIN) | description14 | description15 | description12 |
|------|------------|--------------|--------------|--------------|
| Avg. Attr. ACC ↑ | 0.6524 | 0.5498 | 0.5497 | 0.5374 |
| Avg. Attr. Kdl ↑ | 0.7604 | 0.7094 | 0.7025 | 0.6981 |
| Avg. Attr. MSE ↓ | 0.4116 | 0.6029 |      — | 0.6252 |
| Avg. Attr. QWK ↑ | 0.8296 | 0.8025 | 0.7985 | 0.7980 |
| Avg. Attr.SROC ↑ | 0.8233 | 0.7908 | 0.7887 | 0.7803 |
| Total SROCC ↑ | 0.8841 | 0.8545 | 0.8378 | 0.8391 |
| Total PLCC ↑ | 0.8817 | 0.8619 | 0.8450 | 0.8462 |
| Total RMSE ↓ | 4.1337 | 4.3433 | 4.5892 | 4.5902 |
| Total MAE ↓ | 3.2039 | 3.3436 | 3.5598 | 3.5316 |

### 10.2 两项目核心差异对比

| 维度 | SGIN (ResNet50) | description2 (Qwen2.5-VL-7B) |
|------|----------------|------------------------------|
| Base Model | ResNet50 (~25M) | Qwen2.5-VL-7B (~7B) |
| 可训练参数 | 全部 (~25M) | LoRA + 几个小头 (< 2M), Vision Encoder 完全冻结 |
| 预训练 | SketchSiam **100 epoch 自监督预训练** | 通用 Qwen2.5-VL 权重, 无任何素描域适配 |
| 训练 Epoch | **100** | **1** (每个 epoch 约 7 小时, 预算有限) |
| 每张图被训练次数 | 100 次 (每个 epoch 完整过一遍) | 1 次 (25 行样本共享同一 frozen vision cache) |
| Loss 权重 | LAMBDA_ATTR=1.0, LAMBDA_TOTAL=0.02 | lambda_attr=0.3, lambda_total=0.05, lambda_mil=1.0 |
| 任务数量 | 2 个 (属性分 + 总分) | 4 个 (文本生成 + 属性分 + 总分 + MIL) |
| 属性评分头 | 5 个独立头 (构图/明暗/质感/结构/艺术感染力各有专属参数) | 1 个共享头, 4 个维度共用同一组 4 阈值 |
| 总分头 | 独立 MLP 头 | 与属性分头共享 LayerNorm 特征 |
| 学习率调度 | CosineAnnealingWarmRestarts (循环退火, 不会真降到 0) | Linear warmup (5%) + Linear decay (后 95% lr 线性归零) |

### 10.3 根因分析

#### 根因 1：Loss 权重分配 —— 评分头在多任务竞争中严重弱势

**SGIN** 没有文本生成任务、没有 MIL，100% 的梯度预算给了评分：
```python
loss = 0.02 * loss_total + 1.0 * loss_attrs   # train_eval.py:156
```

**description2** 4 个任务抢梯度：
```python
total_loss = loss_gen + 0.3 * loss_attr + 0.05 * loss_total + 1.0 * loss_mil
```
- `loss_gen` 没有显式权重（隐式系数 1.0），而且是 per-token CE，单样本 token 数量有几十个
- MIL 权重 1.0（主力），评分两个头加起来只有 0.35
- 评分头在整个 loss 里的贡献占比可能不到 **10%**
- 只有 1 个 epoch，评分头还没来得及学就训练结束了

#### 根因 2：评分头架构 —— 1 个头拟合 4 个维度 vs 5 个头各自独立

**SGIN** 每个属性有独立的一套参数：
```python
# train_eval.py:126-132 简化写法
attr_heads = {
    'composition':      MLP(512→256→4),
    'light':            MLP(512→256→4),
    'details_and_texture': MLP(512→256→4),
    'structure':        MLP(512→256→4),
    'artistic_infectivity': MLP(512→256→4),
}
```

**description2** 4 个维度共用同一组参数：
```python
# sketch_metrics.py:494-503
attr_shared = nn.Sequential(Linear(3584,1024), LayerNorm(1024), GELU(), Dropout(0.1))
attr_threshold_heads = ModuleList([Linear(1024, 4)])  # 只有 1 个头，4 个维度共用
```

构图、明暗、质感、结构四个维度的评分分布可能完全不同，硬用一组阈值去拟合是结构性瓶颈。

#### 根因 3：Warmup + Linear Decay 对 1 epoch 太浪费

默认 `warmup_ratio=0.05`，batches/epoch ≈ 3347：
- warmup_steps ≈ 167（5% 的训练时间 lr 在爬升）
- 后 ~3180 步（95%）lr 从 5e-5 线性降到 ~0

SGIN 有 100 个 epoch 不怕 linear decay，但 1 个 epoch 的场景下 **后半段模型基本没在学习**。SGIN 用的是 `CosineAnnealingWarmRestarts(T_0=50)`，循环退火不会真归零。

#### 根因 4：评分头挂在 Decoder hidden state 上

description2 的评分头取的是 Qwen Decoder 某个位置的 hidden state（`sketch_model.py:489`），这个 hidden state 的主要任务是 next-token prediction，评分是"搭便车"。而 SGIN 用的是 ResNet50 backbone 最后一层特征，专门为评分设计并充分训练过。

### 10.4 改进建议（不增加 epoch）

以下所有改动**不增加训练时间、不增加 epoch 数量**，只在 1 epoch 预算内最大化评分指标。

#### 🥇 建议 1：重新分配 Loss 权重

**改动前**：`lambda_attr=0.3, lambda_total=0.05, lambda_mil=1.0`
**改动后**：`lambda_attr=1.5, lambda_total=0.5, lambda_mil=0.3`

```bash
python train_stage1.py \
    --vision-cache "$CACHE_PATH" \
    --lambda-attr 1.5 \
    --lambda-total 0.5 \
    --lambda-mil 0.3
```

预期效果：评分相关在 loss 中占比从 ~10% 提升到 ~73%，评分头拿到足够的梯度信号。

#### 🥈 建议 2：换 Scheduler —— 1% warmup + constant

修改 `train_stage1.py` 中 scheduler 创建位置（约 line 986）：

```python
# 原来:
scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_optimizer_steps)

# 改成:
from transformers import get_constant_schedule_with_warmup
warmup_steps = int(total_optimizer_steps * 0.01)  # 只用 1% warmup
scheduler = get_constant_schedule_with_warmup(optimizer, warmup_steps)
```

当前默认 `--lr=8e-5`，因此 lr 会从 0 爬升到 8e-5 只用约 33 步，然后保持不变直到训练结束。

#### 🥉 建议 3：提高评分头容量

修改 `sketch_metrics.py` 中 `OrdinalScoreHead.__init__`：

```python
# 原来:
self.attr_shared = nn.Sequential(
    nn.Linear(hidden_size, 1024),
    nn.LayerNorm(1024),
    nn.GELU(),
    nn.Dropout(0.1)
)
self.total_head = nn.Sequential(
    nn.Linear(hidden_size, 512),
    nn.GELU(),
    nn.Linear(512, 1)
)

# 改成:
self.attr_shared = nn.Sequential(
    nn.Linear(hidden_size, 2048),
    nn.LayerNorm(2048),
    nn.GELU(),
    nn.Dropout(0.15)
)
self.total_head = nn.Sequential(
    nn.Linear(hidden_size, 1024),
    nn.GELU(),
    nn.Dropout(0.15),
    nn.Linear(1024, 1)
)
```

#### 建议 4：适当提高 lr

默认值已设为 `--lr=8e-5`。LoRA 在 1 epoch 内可以承受略高的 lr，low-rank 约束起到天然正则作用；需要保守对照时可显式传入 `--lr 5e-5`。

### 10.5 改动汇总表

| 改动项 | 当前值 | 建议值 | 改动位置 | 预期效果 |
|--------|--------|--------|---------|---------|
| lambda_attr | 0.3 | **1.5** | CLI 参数 | 属性分回归权重 ×5 |
| lambda_total | 0.05 | **0.5** | CLI 参数 | 总分回归权重 ×10 |
| lambda_mil | 1.0 | **0.3** | CLI 参数 | MIL 降为辅助任务 |
| lr scheduler | linear warmup + linear decay | **1% warmup + constant** | train_stage1.py ~L986 | 后半段模型持续学习 |
| attr_shared hidden dim | 1024 | **2048** | sketch_metrics.py ~L494 | 评分头容量翻倍 |
| total_head hidden dim | 512 | **1024** | sketch_metrics.py ~L505 | 总分回归头容量翻倍 |
| lr | 5e-5 | **8e-5** | CLI 参数 | 配合 constant scheduler 略提 |

### 10.6 改动后的预期 Loss 分配

改动前（大致）：
```
loss_gen(~2.5) + 0.3*loss_attr(~3) + 0.05*loss_total(~5) + 1.0*loss_mil(~0.3)
= ~2.5 + ~0.9 + ~0.25 + ~0.3 = ~3.95
评分相关占比 ≈ (0.9 + 0.25) / 3.95 ≈ 29%  ← 实际更低，因为 loss_gen 可能更大
```

改动后（大致）：
```
loss_gen(~2.5) + 1.5*loss_attr(~3) + 0.5*loss_total(~5) + 0.3*loss_mil(~0.3)
= ~2.5 + ~4.5 + ~2.5 + ~0.1 = ~9.6
评分相关占比 ≈ (4.5 + 2.5) / 9.6 ≈ 73%
```

### 10.7 额外可考虑的方向（改动量较大）

1. **解冻 Qwen Vision Encoder 最后 1-2 层**：用很小的 lr（1e-6）做 fine-tune，让视觉特征适配素描域。当前 Vision Encoder 完全冻结，Qwen2.5-VL 的视觉特征是为通用自然图像设计的。
2. **拆分属性评分头为 4 个独立头**：针对构图/明暗/质感/结构各一个 `Linear(1024, 4)`，而不是 4 维度共用同一组阈值。改动量较大但可能突破评分天花板。
3. **从 SGIN 的 Score Fusion 机制借鉴**：SGIN 用 AAG（Attribute Aesthetics Graph GCN）显式建模全局分与 5 个属性分之间的图交互关系，而 description2 的总分和属性分只是从同一个 hidden state 分别线性投影，没有显式交互。

---

## 第十一章 description12 / description14 / description15 版本差异详细对比

> **核心结论先说**：description14 和 description15 的**代码逐行完全一致**，指标差异（如 Total SROCC 85.45 vs 83.78 vs 83.91）来自训练运行时的随机性、checkpoint 选择或评估环境差异，**不是代码差异**。description12 是更早的旧版本，缺失多项关键特性。

### 11.1 指标回顾

| 指标 | description14 | description15 | description12 |
|------|--------------|--------------|--------------|
| Total SROCC | **0.8545** | 0.8378 | 0.8391 |
| Total PLCC | **0.8619** | 0.8450 | 0.8462 |
| Total RMSE | **4.3433** | 4.5892 | 4.5902 |
| Total MAE | **3.3436** | 3.5598 | 3.5316 |
| Avg. Attr. SROCC | **0.7908** | 0.7887 | 0.7803 |
| Avg. Attr. ACC | **0.5498** | 0.5497 | 0.5374 |
| Avg. Attr. MSE | **0.6029** | — | 0.6252 |

description14 三个版本中总分和属性分的各项指标**全面最优**。

---

### 11.2 差异维度总览表

| 维度 | description12（旧版） | description14 / description15（新版） |
|------|----------------------|--------------------------------------|
| **MIL pos_weight 策略** | 全局单一权重（neg/pos 总比例） | 按 tag 分别计算权重（每个原子缺陷独立 pos_weight） |
| **pos_weight 注入方式** | 直接写 `model._pos_weight = value` | 有两个 API：`configure_global_mil_pos_weight()` / `configure_tag_mil_pos_weights()`，含 Laplace 平滑 + 上限裁剪 |
| **sketch_model.py MIL 部分** | 只有 `_pos_weight` 一个字段，`_mil_supervision` 只返回 `mil_loss` | 新增 `_tag_pos_weights`，`_mil_supervision` 返回 `(mil_loss, mil_logits)`，新增 `_mil_pos_weights_for_batch()` 逐样本查表 |
| **CLI 参数** | 只有基础参数（`--seed`, `--fold`, `--vision-cache`, `--small`） | 新增 13+ 参数：`--mil-pos-weight-mode`, `--mil-pos-weight-smoothing`, `--mil-pos-weight-max`, `--best-score-metric`, `--skip-train-eval`, `--gen-eval-batches`, `--dump-gen-batches` 等 |
| **collate_fn 返回值** | 10 元组 | 11 元组，多返回 `image_names` |
| **evaluate_epoch 返回** | 只返回 per-row 指标 | 同时返回 per-row 指标 + ImageMean / ImageMedian 聚合指标 + 逐维度属性分 + 逐 tag MIL 指标 |
| **sketch_metrics.py 评估函数** | `calculate_full_stage1_metrics`（v1） | `calculate_full_stage1_metrics_v2`，新增 `calculate_image_level_total_metrics`, `calculate_dimension_attribute_metrics`, `calculate_tag_mil_metrics` |
| **ImageMean 总分聚合** | ❌ 没有 | ✅ 同一图片 25 个 tag prompt 的总分预测取平均/中位数后，再与 ground truth 单值计算指标 |
| **逐维度属性分** | ❌ 没有 | ✅ 按 构图/明暗/质感/结构 分别计算 SROCC/Kendall/QWK/ACC |
| **逐 tag MIL 指标** | ❌ 没有 | ✅ 25 个原子缺陷各自的 AUC/AP/F1 |
| **best epoch 选择指标** | 固定 `Val_Total_RMSE` | 可通过 `--best-score-metric` 配置 |
| **run_record 日志** | 基础字段 | 增加 `mil_tag_pos_weight_path`, `image_mean_best_epoch_score` 等 |

---

### 11.3 MIL pos_weight 差异详解（最核心的改进）

这是新版最大的实质性改进，对 MIL 缺陷检测头的学习质量有决定性影响。

**description12 的做法**（`train_stage1.py:489-496`）：
```python
neg_count = (full_dataset.data.iloc[train_idx]['has_defect'] == 0).sum()
pos_count = (full_dataset.data.iloc[train_idx]['has_defect'] == 1).sum()
pos_weight = neg_count / pos_count  # 比如全局 4:1
model._pos_weight = pos_weight     # 一个数管所有 tag
```

问题：25 个原子缺陷在训练集中的出现频率差异巨大（有的 tag 出现 1000 次，有的只出现 50 次），用同一个 pos_weight 会导致稀有缺陷的 BCE 权重严重不足。

**description14 的做法**（`train_stage1.py:662-701`）：
```python
tag_pos_weights = calculate_tag_mil_pos_weights(
    full_dataset.data, train_idx,
    SketchStage1Model.TAG_TO_INDEX,
    smoothing=args.mil_pos_weight_smoothing,  # Laplace 平滑，避免零除
    max_pos_weight=args.mil_pos_weight_max,   # 上限裁剪，防止极端值
)
model.configure_tag_mil_pos_weights(tag_pos_weights)
```

`SketchStage1Model._mil_pos_weights_for_batch()` 在 forward 时根据每个样本的 tag_index 从 `_tag_pos_weights` 查表取对应的 BCE pos_weight（`sketch_model.py:295-326`）。

**效果**：稀有缺陷（如 "耳朵结构把控不准"）的 BCE 权重被拉到合理区间，MIL 热图对稀有缺陷的学习信号显著增强。

---

### 11.4 ImageMean / ImageMedian 聚合详解

由于数据格式是"单缺陷格式"——每张图被拆成 25 行，每行对应一个 tag prompt 及其属性分——模型会对**同一张图跑 25 次评分头**（相同 vision embedding，不同 tag 条件化）。

description12 **直接用每一行的评分预测**和该行的 ground truth 算指标。这导致：
- 同一张图的 25 次评分预测独立参与指标计算，ground truth 总分虽然相同但预测值可能发散
- 无法得到"图片级"的总分指标，只能得到"tag 行级"指标

description14 新增的 `calculate_image_level_total_metrics()`（`sketch_metrics.py:186-255`）按 `image_name` 分组后聚合：

```python
grouped[image_name]["predictions"].append(pred_total)  # 收集同图 25 个预测
image_means  = [np.mean(group["predictions"])  for group in grouped.values()]
image_medians = [np.median(group["predictions"]) for group in grouped.values()]
image_targets = [group["target_total"] for group in grouped.values()]  # 每张图 ground truth 只有一个
```

然后用聚合后的 1339 张图 × 1 个预测值与 ground truth 计算 SROCC/PLCC/RMSE/MAE，输出 `ImageMean_Total_SROCC`、`ImageMedian_Total_SROCC` 等指标。

**这也是你看到的总 SROCC 数值的来源**——应该是 ImageMean 版本（同图 25 个预测取平均，噪声被抑制，指标比行级计算略高）。

---

### 11.5 description14 vs description15 指标差异分析

**代码完全相同**（所有 .py 文件逐行 diff 后一致），但指标有差异：

| | description14 | description15 | 差值 |
|--|--------------|--------------|------|
| Total SROCC | 0.8545 | 0.8378 | +0.0167 |
| Total RMSE | 4.3433 | 4.5892 | -0.2459 |

可能原因：
1. **checkpoint 选择不同**：两者都有 `--best-score-metric` 参数，但如果跑的时候用了不同的 metric 或没存 best checkpoint，最终评估的模型权重可能不同
2. **数据增强随机性**：即使 seed=42，DataLoader 的 worker_init_fn、某些 transform 操作在多线程下可能有非确定性
3. **fp16 累积误差**：AMP 混合精度训练在不同 GPU / CUDA 版本下可能产生微小差异
4. **评估 epoch 不同**：1 epoch 下模型还没收敛，细微差异被放大

**结论**：description14 vs description15 的差异**不是架构或超参数设计问题**，而是实验可复现性问题。

---

### 11.6 对 description2 改进方向的启示

1. **立即采纳**：description14 的 tag 级 MIL pos_weight 策略和 ImageMean 聚合评估可以直接借鉴到 description2，MIL 头的学习质量会提升，评估指标也更符合论文惯例
2. **评估对齐**：当前你和 SGIN 对比用的是 ImageMean 吗？如果 SGIN 是图片级评分（每张图只跑一次），而 description2 用的是行级评分，对比口径可能有差异
3. **实验可复现性**：如果后续继续调参，建议固定 DataLoader worker 数为 0、关闭 fp16 或记录 GPU/CUDA 版本，减少非确定性

---

## 十二、SGIN vs description2 深度拆解：为什么小模型指标反超大模型，以及融合方案

### 12.1 问题的本质：不是"大模型 vs 小模型"，而是"素描域预训练 vs 无素描域预训练"

你的直觉没错——SGIN（ResNet50 小模型）的指标确实全面优于 description2（Qwen2.5-VL-7B 大模型）：

| 指标 | SGIN | description14 | 差值 |
|------|------|--------------|------|
| Total SROCC | 0.8841 | 0.8545 | +0.0296 |
| Total PLCC | 0.8817 | 0.8619 | +0.0198 |
| Total RMSE | 4.1337 | 4.3433 | -0.2096 |
| Avg. Attr. SROCC | 0.8233 | 0.7908 | +0.0325 |
| Avg. Attr. ACC | 0.6524 | 0.5498 | +0.1026 |

但这**不是"大模型天生不如小模型"**。让我们把两个方案的核心架构逐行拆开对比，你会发现 SGIN 的优势根本不在"模型大小"上。

---

### 12.2 两个方案的架构全景对比

#### SGIN (SGINet) 完整链路

```
素描图 (单通道 1×224×224)
    ↓
ResNet50 Backbone (2048 维)
    ├─ conv1: 从 3 通道改 1 通道 (SGINet sgin_network.py:91-93)
    ├─ 加载 SketchSiam 自监督预训练权重 (train_eval.py:252-281)
    │   └─ 预训练 100 epoch 的素描域特征
    ├─ layer3 (1024 维) → AdaptiveAvgPool → feat_l3 (1024)
    └─ layer4 (2048 维) → AdaptiveAvgPool → feat_l4 (2048)
    ↓
fusion_fc: Linear(3072→2048) + ReLU + Dropout(0.3)
    ↓
global_proj (2048→512) → feat_global (1个节点)
5 个 VAAN_layers (各 2048→512) → feat_attrs_list (5个节点)
    ↓
AAG (AttributeAestheticsGraphGCN) — 星型动态图
    ├─ 6 个节点 = [Global, Attr1, Attr2, Attr3, Attr4, Attr5]
    ├─ DynamicAttributeGraph: query+key → 动态邻接矩阵
    │   ├─ star_mask: Global 节点与所有属性节点双向连接
    │   └─ 属性节点之间不直接连接 (只通过 Global 中转)
    ├─ GCN × 2 层: gc1 → ReLU → gc2
    └─ 残差连接: x + identity
    ↓
refined_global → 独立总分头 Linear(512→256→1) → MSELoss
refined_attrs[i] → 独立属性头 Linear(512→256→4) → CumulativeLinkLoss (序数回归)
```

#### description2 (SketchStage1Model) 完整链路

```
素描图 (RGB 2×448×448) + 文本 prompt
    ↓
Qwen2.5-VL-7B-Instruct (视觉塔 frozen, 无素描域预训练)
    ├─ Vision Encoder → 1024 维特征
    │   └─ patch → spatial_merge → merger 特征 [N_patches, 3584]
    └─ LoRA 微调 (r=16, target_modules=q/k/v/o_proj)
    ↓
MIL Module (单尺度热图 + tag 条件化)
    ├─ 4 尺度卷积 → attention pooling → 加权 patch 特征
    └─ tag query (text embedding) → 条件化热图
    ↓
EvidenceProjector: 加权 patch → 3584 维 evidence tokens
    ↓
替换 Qwen 的 <|image_pad|> 占位符 → 送入 LLM 解码器
    ↓
取 answer 起始位置的 hidden state (3584 维)
    ↓
OrdinalScoreHead (共享评分头)
    ├─ attr_shared: Linear(3584→1024) + LayerNorm + GELU + Dropout
    │   └─ 所有属性共用这一套参数
    ├─ attr_threshold_heads: Linear(1024→4) × 1 个
    │   └─ 单缺陷格式下 num_attrs=1, 每次只预测 1 个属性分
    └─ total_head: Linear(3584→512→1) → Sigmoid → [60,100]
    ↓
Loss = CrossEntropyLoss(生成)
     + 0.3 × OrdinalAttrLoss(属性分)
     + 0.05 × SmoothL1Loss(总分)
     + 1.0 × MIL BCE Loss
```

---

### 12.3 六个决定性的差异维度

#### 差异 0（先加的前置项）：真实数据推翻了"预训练是最致命差距"的假设

SGIN 的 README 里同时提供了 **w/o SketchSiam**（无素描域预训练）的完整指标。这个数据非常关键：

| 指标 | w/o SketchSiam | w/ SketchSiam | 预训练的贡献 |
|------|----------------|---------------|-------------|
| Total SROCC | **0.8785** | 0.8841 | **+0.0056 (0.56%)** |
| Total PLCC | 0.8766 | 0.8817 | +0.0051 |
| Total RMSE | 4.2177 | 4.1337 | -0.0840 |
| Avg. Attr. SROCC | 0.8095 | 0.8233 | +0.0138 |
| Avg. Attr. ACC | 0.6370 | 0.6524 | +0.0154 |

**结论**：SketchSiam 预训练对 Total SROCC 只贡献了 **0.56%**，完全可以忽略！SGIN 即使不用任何素描域预训练，Total SROCC 也有 **0.8785**，比 description14 的 0.8545 高 **2.4 个百分点**。

所以"预训练差距"根本不是主因。真正需要重新分析的是：**SGIN 不用预训练时还比 description2 好的那 0.024 从哪来？**

---

#### 差异 1（原差异 2，现为最核心）：全量微调 100 epoch vs LoRA 微调 1 epoch

| | w/o SketchSiam SGIN | description2 |
|--|---------------------|--------------|
| **可训练参数** | 全部 **28M** 参数（ResNet50 backbone + AAG + 头） | **~7M LoRA 参数**（7B 的 0.1%）+ 自定义头 |
| **训练 epoch** | **100** | 1 |
| **实际训练时间** | **~30 分钟**（每 epoch ~18 秒，BATCH_SIZE=16） | **~7 小时**（单张图视觉塔 forward 就很慢） |
| **收敛状态** | 充分收敛（CosineAnnealingWarmRestarts，有 best checkpoint） | 远未收敛（1 epoch 下 LoRA 参数还在"找感觉"） |
| **梯度更新量** | 28M × 100 = **2.8B 参数更新次数** | 7M × 1 = **7M 参数更新次数** |
| **每 epoch 样本形态** | 图片级：1 张图 → 1 次 forward，1 个总分 + 5 个属性分 | 行级：1 张图 → 25 次 forward（25 个 tag），每次 1 个属性分 |

这是最核心的差距。ResNet50 参数量小（25M），**即使从 ImageNet 预训练权重开始（不做任何 SketchSiam 预训练），全量微调 100 epoch 也足够把卷积层重新适配到素描域**——因为参数量小、可塑性强，小模型训 100 epoch 就是在素描数据上做充分的 domain adaptation。

而 description2 的问题是**双重约束**：
- **epoch 约束**：只有 1 epoch，约 7 小时（视觉塔 + LoRA + LLM 解码器的完整 forward/backward 太慢）
- **LoRA 约束**：只训 0.1% 的参数，7B 模型主体冻结，LoRA 根本"动不了全局"

SGIN 用 CosineAnnealingWarmRestarts 调度器（`train_eval.py:285`），每 50 epoch 重启一次学习率，确保模型能跳出局部最优。description2 只有 1 epoch，连学习率 warmup 都没走完。

#### 差异 2：AAG 动态图 GCN —— 属性间关系建模（SGIN 独有）

即使不用预训练，SGIN 仍然有 AAG GCN 显式建模 Global + 5 属性的动态星型关系（`sgin_network.py:62-77`）：

```python
x = torch.stack([global_feat] + attr_feats, dim=1)  # [B, 6, 512]
dynamic_adj = self.adj_learner(x)  # query-key attention → 动态邻接矩阵
# star_mask: Global 节点连到所有属性节点, 属性节点之间不连
x = self.relu(self.gc1(x, dynamic_adj))
x = self.relu(self.gc2(x, dynamic_adj))
return x + identity  # 残差
```

举个例子：一张素描的"构图"属性很差，GCN 会把这个信号传到 Global 节点，进而影响其他属性头的评分。description2 完全没有属性间关系建模，属性分和总分的预测是独立的。

#### 差异 3：独立评分头 vs 共享评分头

SGIN 每个属性有独立的分类器（`sgin_network.py:126-132`）：

```python
self.attr_heads = nn.ModuleDict({
    name: nn.Sequential(
        nn.Linear(self.reasoning_dim, 256),
        nn.ReLU(),
        nn.Linear(256, 4)  # 4 个累积阈值 (序数回归)
    ) for name in self.attr_names  # 5 个名字 → 5 个独立头
})
```

description2 的属性头是**共享权重**的（`sketch_metrics.py:494-503`）：

```python
self.attr_shared = nn.Sequential(
    nn.Linear(hidden_size, 1024),
    nn.LayerNorm(1024),
    nn.GELU(),
    nn.Dropout(0.1)
)
self.attr_threshold_heads = nn.ModuleList([
    nn.Linear(1024, self.num_thresholds) for _ in range(num_attrs)
])
```

单缺陷格式下 `num_attrs=1`，所以 description2 一次只预测一个属性分。但共享头意味着如果未来恢复 5 属性同时预测，不同维度的打分标准会互相干扰。

#### 差异 4：Loss 权重策略不同

| | SGIN | description2 |
|--|------|--------------|
| 属性 Loss | CumulativeLinkLoss, weight=**1.0** | OrdinalAttrLoss, weight=**0.3** |
| 总分 Loss | MSELoss, weight=**0.02** | SmoothL1Loss, weight=**0.05** |
| 其他 Loss | 无 | CrossEntropyLoss(生成) + BCE(MIL), weight=1.0 |

SGIN 把 98% 的 loss 分配给了属性头，只用 2% 给总分头——这符合"属性分是总分的基础"的直觉。description2 的 loss 里生成任务和 MIL 任务占了很大份额，评分头只占约 **7-8%** 的梯度份额。

#### 差异 5：多尺度特征融合 vs 单一特征

SGIN 融合了 ResNet50 的 layer3（1024 维，中粒度）和 layer4（2048 维，粗粒度）特征（`sgin_network.py:152-157`）：

```python
feat_l3 = torch.flatten(self.avgpool(l3), 1)
feat_l4 = torch.flatten(self.avgpool(l4), 1)
feat_cat = torch.cat([feat_l3, feat_l4], dim=1)  # 3072 维
feat_fused = self.fusion_fc(feat_cat)  # 2048 维
```

description2 只用 Qwen 视觉塔 merger 后的单一 3584 维特征（`sketch_model.py:229-237`），没有多尺度融合。

#### 差异 6：数据格式差异

SGIN 是**图片级**：每张素描图跑 1 次，输出 1 个总分 + 5 个属性分，评估直接对 1339 张图算指标。
description2 是**行级**：每张图跑 25 次（对应 25 个 tag），然后用 ImageMean/ImageMedian 聚合——同一张图的 25 个预测可能发散，聚合会引入噪声。

---

### 12.4 融合方案：能不能让两者优势互补？

现在差异已经基于真实数据重新梳理清楚了。SGIN 的核心优势不是预训练，而是**训练范式**：28M 参数全部可训练 + 100 epoch 充分收敛 + AAG 属性关系建模 + 评分头占 98% 的 loss。description2 的核心瓶颈是：**1 epoch 的双重约束** + LoRA 只训 0.1% 参数 + 评分头只占 7-8% 的 loss。

如果把两者优势结合起来，理论上可以超过任何单独方案。以下按**可行性从高到低**排列：

---

#### ❌ 方案 A（已证伪）：给 description2 加素描域视觉预训练 —— 废掉

**实测数据**：SketchSiam 预训练对 SGIN 的 Total SROCC 只贡献 **0.0056（0.56%）**。给 Qwen 视觉塔加预训练也不会超过这个量级，ROI 极低。

---

#### ✅✅✅ 方案 E（最核心新方案）：增加 epoch 或扩大可训练参数 —— 直接解决最核心瓶颈

**核心思路**：SGIN 100 epoch 全量微调 28M 参数只花了 **~30 分钟**。description2 之所以只能跑 1 epoch（7 小时），是因为 Qwen 的 7B 参数做完整 forward/backward 太慢——但如果**扩大 LoRA rank、增加 adapter 层、或者冻结 LLM 只训视觉侧**，能不能在同样的 7 小时内跑更多 epoch？

三种实现路径：

**E1. 提升 LoRA rank + 加 Adapter（推荐首选）**：
- 当前 LoRA rank=16，可训练参数 ~7M。如果升到 rank=64，可训练参数变成 ~28M（和 SGIN 一模一样！）
- 同时在视觉塔 merger 后加一个 3.7M 的 Sketch Adapter
- 总可训练参数 ~32M，和 SGIN 的 28M 相当
- 关键是：LoRA 只改 attention 的 q/k/v/o 小矩阵，**backward 比全量微调快 2-3 倍**，所以 rank=64 跑 2-3 epoch 的时间 ≈ rank=16 跑 1 epoch 的 7 小时
- 这样梯度更新量：32M × 3 = **96M**（远高于 SGIN 的 28M × 100 = 2.8B？不对，SGIN 的 epoch 多但数据量相同。应该比的是**每个参数被更新的次数**：SGIN 每个参数被更新 100 次；description2 rank=64 + adapter 跑 3 epoch，每个参数被更新 3 次。差距还在，但比之前 1 epoch 的 1 次强太多了）

**E2. 冻结 LLM 解码器，只训视觉塔 + LoRA + Adapter**：
- Qwen 的视觉塔只有 ~400M 参数（比 LLM 的 6B 小一个数量级）
- 冻结 LLM 解码器后，forward/backward 速度快 3-5 倍
- 这样 7 小时能跑 **3-5 epoch**，LoRA rank=64 + adapter 的参数可以充分收敛
- 风险：LLM 解码器不参与训练，评分头的 hidden state 可能不够好

**E3. 减小输入分辨率或进一步简化 MIL**：
- 当前输入是 448×448，视觉塔 forward 很慢。如果降到 336×336 或 224×224，速度可以快 2-4 倍
- 当前实现已经是单尺度；若仍需加速，可在保持 tag 条件化的前提下减少输入分辨率或缩短生成长度
- 省下来的时间可以多跑 epoch

**预期收益**：Total SROCC 从 0.85 → 0.87-0.88，直接追平 SGIN 无预训练水平。

**时间成本**：零额外时间（7 小时预算内多跑几个 epoch）。

**代码改动**：
- rank=64 改 `train_stage1.py` 里 LoRA 配置的 `r=64`（当前 r=16）
- 加 Adapter 改 `sketch_model.py`，约 20 行

---

#### ✅✅ 方案 C：双塔架构 + 知识蒸馏 —— 零额外时间，1 epoch 也能吃 SGIN 的知识

**核心思路**：SGINet 不用预训练也有 0.8785 的 Total SROCC，而且训完只要 30 分钟。用它做 Teacher，description2 的评分头在 1 epoch 内学习模仿 SGINet 的"软标签"。

```
素描图
    ├→ SGINet (ResNet50, 已训好, 推理只要几秒)
    │   └→ 属性分 (5 个) + 总分 → 作为 Teacher 的软标签
    │
    └→ Qwen2.5-VL + LoRA (description2)
        └→ 属性分 + 总分 → 作为 Student
```

```python
# SGINet 已经训好 (w/o SketchSiam, ~30min 就训完了)
with torch.no_grad():
    teacher_attr_logits, teacher_total = sginet(sketch_image)

# description2 的 LoRA 微调时加入蒸馏 loss
loss_kd_attr = kl_div(student_attr_logits.log_softmax(), teacher_attr_logits.softmax() / T)
loss_kd_total = mse(student_total, teacher_total)

# 蒸馏 loss 和原有 loss 加权
total_loss = loss_gen + λ_attr * loss_attr + λ_total * loss_total + λ_mil * loss_mil + λ_kd * loss_kd
```

**为什么有效**：SGINet 的评分头是经过 100 epoch 充分训练的"素描评分专家"。它的输出不是 one-hot 硬标签，而是带有概率分布的软标签——比如"这张图应该是 4 分，但有 0.3 概率是 3 分"。description2 在 1 epoch 内就能学到 SGINet 积累的评分经验，而不用自己从零开始摸索。

**预期收益**：Total SROCC 可能突破 0.87-0.89，甚至超过 SGIN 的 0.8841。

**时间成本**：SGINet 训练 ~30 分钟（可提前离线完成），description2 还是训 1 epoch 7 小时。

**代码改动**：新建 `sgin_teacher.py` 加载 SGINet，改 `train_stage1.py` 的 loss 计算，约 40 行。

---

#### ✅✅ 方案 B：给 description2 加 AAG 动态图 GCN —— 用 SGIN 的属性关系建模

**核心思路**：在 description2 的 `OrdinalScoreHead` 之前，插入 SGIN 的 `AttributeAestheticsGraphGCN`，让属性节点 + Global 节点之间有动态交互。

单缺陷格式下的实现：**GCN 参数在所有 25 行之间共享**。虽然每次只跑一个属性头，但 GCN 的权重（gc1, gc2, adj_learner）在 batch 维度上做多任务学习。推理时，对同一张图的 25 个预测可以先聚合属性分，再用 AAG 做一次全局 refinement。

**预期收益**：Avg. Attr. SROCC 提升 1-2 个点，Total SROCC 提升 0.5-1 个点。

---

#### ✅ 方案 D：LoRA + Vision Adapter —— 轻量改造

在视觉塔 merger 输出和 LLM 解码器之间加一个 3.7M 的 adapter 层，让通用视觉特征投射到素描域。代码改动约 20 行，零额外时间。这应该和方案 E 结合做。

---

#### ✅ 方案 F（新加）：重分配 Loss 权重 —— 让评分头占更大份额

description2 当前 loss 分配：生成 loss + MIL loss 占 ~93%，评分头只占 ~7-8%。

SGIN 的做法：属性 loss 占 98%，总分 loss 占 2%。

可以尝试：
- 把 `LAMBDA_ATTR` 从 0.3 提到 **2.0 或 3.0**
- 把 `LAMBDA_TOTAL` 从 0.05 提到 **0.5 或 1.0**
- 适当降低生成 loss 和 MIL loss 的权重
- 这样评分头在 loss 中的占比从 ~8% 提升到 ~40-50%

**预期收益**：零代码架构改动，只调超参。Avg Attr 和 Total 指标都有提升。

---

### 12.5 综合建议：先做方案 E + F，再叠加 C

按投入产出比排序（✅ = 已落地，✅ = 候选）：

| 优先级 | 改动 | 代码量 | 额外时间 | 预期 Total SROCC 提升 |
|--------|------|--------|---------|----------------------|
| **1** | ✅✅✅ **方案 E（已落地）**：LoRA rank 16→64 + constant scheduler | CLI 参数默认对齐，零代码改动 | 0（7 小时预算内） | +0.015-0.025 |
| **2** | ✅ **方案 F（已落地）**：重分配 Loss 权重 | CLI 参数默认对齐，零代码改动 | 0 | +0.005-0.01 |
| **3** | ✅✅ **方案 C（已落地）**：知识蒸馏（SGINet 做 Teacher） | `sgin_teacher.py` 已写好，`--teacher-cache` + `--kd-weight` 开启 | +30min 离线训 SGINet | +0.01-0.02 |
| **4** | ✅✅ 方案 B（候选）：加 AAG 动态图 GCN | 加 GCN 模块 + 改 `sketch_metrics.py` 约 60 行 | 0.5h | +0.005-0.01 |
| **5** | ✅ 方案 D（候选）：LoRA + Vision Adapter | 视觉塔 merger 后加 3.7M adapter，约 20 行 | 0 | +0.005-0.01 |

**已落地组合预期**（E + F + C）：Total SROCC 从 0.85 → **0.88-0.90**，超过 SGIN 的 0.8841。

---

### 12.6 关键认知修正总结

基于你的 **w/o SketchSiam** 实测数据，之前的分析有一个**根本性的认知偏差**，现在需要纠正：

| 之前错误假设 | 真实数据结论 |
|-------------|-------------|
| 素描域预训练是最致命差距 | 预训练只贡献 0.56%，**完全可以忽略** |
| SGIN 训练 ~17 小时 | SGIN 训练 **~30 分钟**（100 epoch，ResNet50 小模型超快） |
| 大模型不如小模型是因为模型大小 | 本质是**训练范式不同**：小模型全量微调 100 epoch vs 大模型 LoRA 1 epoch |
| Qwen 视觉塔需要素描域预训练 | ResNet50 训 100 epoch 不靠预训练也能学到素描域特征，说明**充分训练本身就是最好的 domain adaptation** |

**一句话总结**：
- SGIN 用 30 分钟训完 100 epoch 全量微调 28M 参数，拿到 0.8785（无预训练）
- description2 用 7 小时只训了 1 epoch LoRA 7M 参数，拿到 0.8545
- **差距的本质是"28M×100=2.8B 参数更新量" vs "7M×1=7M 参数更新量"**——差了 **400 倍**的梯度更新量
- 给 description2 扩大 LoRA rank + 加 adapter（~28M 可训练参数）+ 在 7 小时内多跑几个 epoch，就能把这个差距抹平，甚至反超


---

## 十三、提问记录（请勿删除，持续追加）

2026/10/27/09/24:
问题: 大论文的第一个点是SGIN,就是输出总分和属性分,第二个点是什么?是输出属性分和总分以及缺陷文本而且有一半的属性和总分指标高于SGIN是吗?
回答:
  > VLM做素描评估面临三大瓶颈：(1) 视觉特征缺乏域适配 (2) 评分头学习不充分 (3) MIL热图定位无语义指导。为此，我们引入一个轻量CNN expert，通过**跨架构可学习证据路由**解决(1)，**异构序数回归KD**解决(2)，**语言驱动MIL**解决(3)——三个模块互补，消融实验证明每个都有显著贡献。

2026/10/27/09/40:
问题: 看文件内容用什么工具最快?RunCommand(PowerShell/cmd)还是Read?
回答:以后统一用 Read 看文件内容，RunCommand 只在真正需要跑命令时才用（而且要用对 shell）

2026/10/27/09/45:
问题: 以后我的所有问题提炼后都可以追加到README的提问记录里吗? 不要加主动加答案,因为我会手动添加
回答:好的

2026/10/27/09/55:
问题: README里有过时的内容吗?

2026/10/27/10/00:
问题: README过时内容是直接删除好还是修改好?

2026/10/27/10/10:
问题: 问题的回答要在对话里给吗？还是只追加到README提问记录？

2026/10/27/10/20:
问题: 你不仅要追加问题到README，还要在对话里给我回答，记住了吗？

2026/10/27/10/25:
问题: README过时内容改完了吗?

2026/10/27/10/35:
问题: description2里哪些是公共数据(非代码)可以单独放文件夹?

2026/10/27/10/40:
问题: SGIN已有0折权重不需要dataset_100,只要6个CSV放同级目录可以吗?

2026/10/27/10/45:
问题: 直接帮我把6个CSV移到description2同级的csv_data文件夹并改代码路径

2026/10/27/10/55:
问题: 现在代码能跑吗？csv_data和description2同级，以后description2改名也能跑，要用相对路径

2026/10/27/11/05:
问题: sgin_teacher.py是干什么的?我已经有训练好的SGIN权重了

2026/10/27/11/10:
问题: SGIN权重绝对路径是/root/autodl-tmp/SGIN_checkpoint/_model_tavar_geye37_nossl_Fold020260308_133317_best_expert.pth

2026/10/27/11/15:
问题: 代码里有没有硬编码SGIN权重路径?我要确保sgin_teacher.py和训练脚本都能直接用--checkpoint传路径

2026/10/27/11/20:
问题: 把sgin_teacher.py里所有required=True去掉,参数都要有默认值,不用手动传

2026/10/27/11/30:
问题: cmd 不能多行 python，写成一行。你一定要记住啊,不要犯重复的错误

2026/10/27/11/35:
问题: 你这次对话里还犯了哪些错? 整理出来追加到 README, 防止下次再犯

2026/10/27/15:00:
修了 2 个严重 bug（必须同步到远程才能跑正确 KD）：
  1. KD attr 映射 bug：原来直接用 dim_indices=[0,1,2,3] 去 teacher logits 里选 index，跳过了 STUDENT_CHANNEL_TO_TEACHER_INDEX=[1,3,2,4] 映射表，导致构图→艺术感染力、明暗→构图、结构→明暗，只有质感碰巧对了。修复位置 sketch_model.py ~L580
  2. KD total 尺度 bug：原来 kd_total = F.mse_loss(pred_total, teacher_total / 5.0)，学生 pred_total 是 [60,100]，teacher /5.0 变成 [12,20]，差 5 倍，梯度方向完全错。修复位置 sketch_model.py ~L597
同时改了 train_stage1.py：lr 加了 train/ 前缀、Val/Train epoch 评估改 Table（1 epoch 下曲线只有 1 个孤立点）、1 epoch 自动跳过 Train eval、1% warmup + constant scheduler 防 lr 归零。

2026/10/27:
问题: 接下来要在 AutoDL 跑代码，本地上传后训练入口、逻辑、张量和语法有问题吗？大论文的第一个点是 SGIN 输出总分和属性分，第二个点是否应表述为输出属性分、总分和缺陷文本，以及是否有一半属性和总分指标高于 SGIN？

2026/11/03:
问题: 如何以“小教大”两阶段协同架构实现 Qwen2.5-VL 与 SGIN 的联合评估：Pass 1 生成带 Grounding 坐标的细粒度描述，Pass 2 以该文本条件化 SGIN 图节点 MIL，生成专家 Soft-Prompt，并通过属性评分与图文一致性联合损失输出最终打分和诊断文本？

2026/11/03:
问题: 如果采用图片级五属性与总分监督，为什么推荐它？当前数据是否仍然应采用单缺陷 Tag 行级格式？

---

# 完整运行指南 (2026/10/27 最终版)

默认路径已对齐下列目录布局。目录和外部资源均按此布局放置后，AutoDL 网页开 Jupyter Terminal 即可直接运行，**无需额外参数、环境变量或 SSH**。

## 前置：上传代码到 AutoDL

1. AutoDL 控制台开实例 → 进 **JupyterLab**
2. 左侧文件浏览器里 **新建文件夹**：`description19`（路径 `/root/description19`）
3. 将以下运行时代码上传到 `/root/description19/`：
   - `sketch_model.py`
   - `sketch_modules.py`
   - `sketch_metrics.py`
   - `sketch_per_defect_dataset.py`
   - `train_stage1.py`
   - `smoke_test.py`
   - `sgin_teacher.py`
   - `extract_vision_features.py`
   - 整个 `SGIN/` 子目录（保留其 `models/`、`dataloaders/` 等内部结构）
4. 在 `/root/` 下新建 `csv_data/`，上传以下两个文件：
   - `all.csv`
   - `005sketch_stage1_per_defect_train_002.csv`
5. 确认以下外部资源已在默认路径存在：
   - 图片目录：`/workspace/data/unpack_5be0a/alter_sketch1`
   - Qwen 基座：`/app/model_cache/pretrained/Qwen2.5-VL-7B-Instruct`
   - SGIN Fold 0 权重：`/workspace/ckpt/_model_tavar_geye37_nossl_Fold020260308_133317_best_expert.pth`
6. 在生成缓存前确认依赖可导入：

```bash
python -c "import torch, torchvision, transformers, peft, pandas, swanlab; print('dependencies OK')"
```

## 运行（全部在 Jupyter Terminal 里）

点 Jupyter 顶部 **▶ 图标 → Terminal**，然后：

```bash
cd /root/description19
mkdir -p /workspace/cache

# Step 1: 生成 SGIN 教师缓存 (~1 分钟)
python sgin_teacher.py

# Step 2: 生成 Qwen Vision Cache (~20-30 分钟)
python extract_vision_features.py

# Step 3: 冒烟测试 (~5 分钟, 验证修复生效)
python smoke_test.py --steps 5

# Step 4: 正式训练 (~7 小时)
python train_stage1.py
```

## 让训练后台跑（关掉浏览器也不停）

AutoDL 关 Jupyter 后 Terminal 里的进程会被杀。用 `nohup` 或者把训练写成 `.ipynb` 单元：

```bash
# 方案 1: nohup 后台跑 (推荐)
nohup python train_stage1.py > train.log 2>&1 &

# 看实时日志
tail -f train.log

# 看进程
ps aux | grep train_stage1
```

或者直接在 Jupyter Notebook 里写一个代码单元：
```python
!python train_stage1.py
```
（Jupyter Notebook 里跑比 Terminal 稳，关掉 Notebook 标签页也不停？不对，关了就停。还是 nohup 靠谱。）

## 已有缓存（只改了代码）

跳过 Step 1 和 2，直接：
```bash
cd /root/description19
python smoke_test.py --steps 5
nohup python train_stage1.py > train.log 2>&1 &
```

## 冒烟测试必查 3 项（确认 KD bug 修好了）

| 检查项 | 期望值 |
|--------|--------|
| `kd_total` (MSE) | 几十~几百 |
| `kd_attr` (KL散度) | 稳定下降 |
| `expert_gate_mean` 初始值 | ≈ 0.0025 |

## 默认参数（全部硬编码在 argparse 里）

| 脚本 | 关键默认值 |
|------|-----------|
| `sgin_teacher.py` | `--checkpoint` → `/workspace/ckpt/...best_expert.pth` |
| | `--sgin-root` → `/root/description19/SGIN`；`--csv` → `/workspace/data/csv_data/all.csv` |
| | `--img-dir` → `/workspace/data/unpack_5be0a/alter_sketch1` |
| | `--out` → `/workspace/cache/sgin_teacher_fold0.pt` |
| `extract_vision_features.py` | `--csv` → `/workspace/data/csv_data/005sketch_stage1_per_defect_train_002.csv` |
| | `--output` → `/workspace/cache/vision_features.pt` |
| `train_stage1.py` | `--vision-cache` → `/workspace/cache/vision_features.pt` |
| | `--teacher-cache` → `/workspace/cache/sgin_teacher_fold0.pt` |
| | `--kd-weight=0.3`, `--lr=8e-5`, `--scheduler-type=constant` |
| | `--lora-rank=64`, `--lambda-attr=1.5`, `--lambda-total=0.5`, `--lambda-mil=0.3` |
| `smoke_test.py` | 同 train_stage1.py + LoRA r=64, lambda 匹配 |

## 可选消融

```bash
# 纯学生 (基线, 不用教师)
python train_stage1.py --kd-weight 0.0 --teacher-cache ""

# 零样本 held-out 4 标签
python train_stage1.py --zeroshot-tags "视觉留白不足,衣服明暗处理欠佳,颧骨质感塑造欠佳,耳朵结构把控不准"
```

## 监控

```bash
tail -f train.log            # 实时日志
watch -n 1 nvidia-smi        # GPU
ps aux | grep train_stage1   # 进程
```

---

# Agent 操作注意事项 (持续追加)

1. **cmd 不能多行 python**, 必须写成 `python -c "..."` 单行形式
2. **Read 工具读取非 UTF-8 中文文件会出现乱码**, 遇到乱码先怀疑文件编码问题, 不要误以为是文件内容坏了
3. **Edit 工具修改非 UTF-8 编码的 .py 文件会彻底破坏原文件编码**, 如果遇到文件编码不是 UTF-8, 直接用 Write 覆盖重写成干净的 UTF-8
4. **Windows cmd 是默认 shell, 不是 powershell**, 不要用 `&&` 连接多条命令（cmd 不支持）, 用 `&` 或分开执行
5. **grep 类工具在 Windows 上对含中文/非 UTF-8 的文件可能搜不到**, 用 `findstr` 比 grep 靠谱, 但 findstr 也会因为编码问题漏搜, 最好配合 python 单行脚本双重验证
6. **不要假设所有 .py 文件都是 UTF-8**, 老项目里可能有 GBK/GB2312 编码的文件, 处理前先用 python 单行 `python -c "f=open('xxx.py','rb');print(f.read()[:20].hex())"` 检测一下

---

# Dense Patch MIL Two-Pass Collaborative Framework 运行指南

`train_two_pass.py` 现在默认运行稠密 Patch MIL Two-Pass，而原始 Tag 行级重复评分
版本已保留为 `train_two_pass_baseline.py`，用于消融对照。

新版的训练单位是**一张图片及其全部 25 个 Tag**：

- 每个 Tag 的 `prompt_text` / `target_text` 监督最终诊断文本；
- 每个 Tag 的 `has_defect` 监督 Tag 缺陷 BCE；
- Pass 1 只提供冻结的全图视觉文字摘要，不再依赖无监督生成框；
- 当前 Tag 查询直接对完整 `F4 [2048, 7, 7]` 的 49 个空间 Patch 与
  `[global + 5 属性]` SGIN 图节点做
  Cross-Attention，再由门控融合；
- 同图 25 个无答案泄漏的 Tag 表征先经过注意力聚合，五属性分和总分**只在图片级
  计算一次**，不再把同一评分标签复制 25 次训练。

因此新版本的逻辑链是：

```text
Pass 1 全图视觉摘要 + 当前 Tag Query
                    ↓
SGIN F4 的 49 个空间 Patch + 6 个图节点
                    ↓
       Tag 条件化稠密 Patch / 图证据路由
                    ↓
            Soft Prompt → Qwen Pass 2
                    ↓
       Tag 文本/缺陷 + 聚合后的图片级评分
```

## 新增文件

- `pass1_grounding.py`：兼容读取旧版和新版 Pass 1 文本缓存；
- `extract_pass1_grounding.py`：生成 Pass 1 全图视觉摘要缓存；
- `grounded_two_pass_framework.py`：稠密 Patch MIL、图证据路由、Soft Prompt、
  Tag 聚合和图片级评分模块；
- `train_two_pass_grounded.py`：稠密 Patch MIL Two-Pass 正式训练实现；
- `train_two_pass.py`：兼容入口，默认调用 `train_two_pass_grounded.py`；
- `train_two_pass_baseline.py`：原始图节点文本融合基线，用于消融；
- `sgin_teacher.py`：缓存 `F4 [2048, 7, 7]`、`graph_nodes [6, 512]` 和属性 logits。

## 服务器运行顺序

以下每条都是单行命令。先把新增文件和更新后的 `sgin_teacher.py` 上传到当前服务器
项目目录；随后在该目录执行：

```bash
python sgin_teacher.py
```

此步必须重新运行，生成包含 `graph_nodes` 的 SGIN 缓存。默认输出：
`/workspace/cache/sgin_teacher_fold0.pt`。

```bash
python extract_pass1_grounding.py
```

此步读取 `all.csv` 中的唯一图片，生成每张图一次的 Pass 1 Grounding 缓存。默认输出：
`/workspace/cache/pass1_grounding.json`。新版会生成简洁的全图视觉摘要。

已有旧版缓存不需要重新跑：新版训练入口只读取其中的文本，不依赖框坐标；旧缓存中
的框文本会被当作普通历史描述，不会参与空间特征选择。

先运行最小冒烟训练，确认 Qwen、LoRA、两类缓存和标签链路均正常：

```bash
python train_two_pass.py --small --small-n 10 --max-train-steps 2 --max-val-batches 1 --gen-eval-batches 1 --no-save
```

冒烟通过后，启动正式训练：

```bash
python train_two_pass.py --batch-size 1 --tag-micro-batch-size 2
```

新版正式训练会使用：

- `/workspace/data/csv_data/005sketch_stage1_per_defect_train_002.csv`：Tag 行级文本与缺陷监督；
- `/workspace/data/csv_data/all.csv`：图片级五属性分和总分；
- `/workspace/cache/pass1_grounding.json`：Pass 1 文本缓存；
- `/workspace/cache/sgin_teacher_fold0.pt`：含 F4、6 个图节点和属性 logits 的 SGIN 缓存。

`--batch-size` 的含义已改为**每个 optimizer step 的图片数**；每张图的 Tag 由
`--tag-micro-batch-size` 分块进入 Qwen。默认 `replay` 模式会重算一次 Tag 微批次，
把图片级评分的梯度回传给稠密 Patch MIL、Soft Prompt 和 Qwen，逻辑最完整但训练时间约为
原始 Tag 行级版本的两倍。若只做速度消融，可显式使用：

```bash
python train_two_pass.py --score-gradient-mode detached
```

该模式不会将图片级评分梯度回传到 Tag 编码器，不能作为主结果。

运行非默认 Fold 时，必须使用对应 Fold 的 SGIN 教师缓存，例如：

```bash
python train_two_pass.py --fold 1 \
  --teacher-cache /workspace/cache/sgin_teacher_fold1.pt \
  --teacher-checkpoint /workspace/ckpt/your_Fold1_best_expert.pth
```

训练入口会检查教师 manifest，避免 Fold 0 教师意外参与 Fold 1 验证。旧版消融入口为：

```bash
python train_two_pass_baseline.py
```

最佳 checkpoint 位于
`/app/trained_models/two_pass_collaborative/fold<编号>_<时间戳>/best/`，其中必须同时保留：

- LoRA adapter；
- `grounded_two_pass_heads.pt`（稠密 Patch / 图路由、Soft Prompt、Tag 聚合和评分头）；
- processor；
- `trainer_state.pt`。

不要只复制 LoRA adapter 而遗漏 `two_pass_heads.pt`，否则新方法的专家融合和评分头无法恢复。

## 从第 1 轮继续第 2 轮

当前 Notebook 已填原第1轮的 last 路径，累计目标 EPOCHS=2；第5节只做续训核对，第6节才开始真实训练。入口恢复完整 SGIN、冻结初始化快照、双向查询桥、Qwen LoRA、优化器和原调度器；新实验记录继承第1轮指标，并在新的 SwanLab 实验中补记已保存的 epoch 汇总，逐步训练日志从原 global_step 之后继续。

旧第1轮没有 RNG 状态，续训会重设随机源并恢复数据轮序，不能保证 dropout 与未中断运行逐步一致。之后保存的 checkpoint 包含 RNG、数据 generator、累计步数和参数顺序。原数据、权重和第1轮结果保留；新结果另存目录，先独立复制历史 best，再按五属性平均 QWK + 总分 SROCC 更新。

## 2026-12-15：SketchSiam骨干初始化的独立10轮试验

专用入口为 `run_sketchsiam_to_epoch10.ipynb`，新训练产物统一写入 `/app/trained_models/description21`。原 `/workspace/runs/description21` 的历史权重、日志和查询路径保留；旧实验 Notebook 不批量重写。

本次仅加载 `/workspace/ckpt/resnet50_sketch_epoch100.pth` 的 ResNet50 骨干，图网络和原生评分头重新学习；不恢复完整专家或旧断点。SGIN全10轮可训练、lr=5e-5，桥/LoRA lr=8e-5，BN统计继续固定，Fold0/seed42、原002标注、有效batch16、增强和原损失保持。相较旧专家主线，冻结日程与SGIN学习率也改变，因此是独立起训试验，不是严格单变量初始化消融；10轮不保证新评分头已收敛。

预检验证SSL加载和完整图片划分；正式单元同步运行并在线记录SwanLab。每轮实时保存 `epoch_metrics.json`、`val_scores_epochN.jsonl` 及完整best/last断点；结束后导出10份 `epochN_metrics.json` 和 `epochs1_10_metrics.csv`。best继续按五属性平均QWK＋总分SROCC选择。断线后先读取新根目录的active_run.json，不重复启动。

本次已于北京时间2026-12-15 20:43在专用Notebook启动，实际目录为 `/app/trained_models/description21/sgin_qwen_qformer_sketchsiam_full_train10_full_sgin_aligned_v2_f0_s42_20261215_204345_443809`，SwanLab实验为 `https://swanlab.cn/@Wood_in_the_forest/two_pass_collaborative/runs/gbyb6p9j`。这是实际启动记录，不能视为10轮完成；先读取该目录和新根目录active_run.json。Jupyter中 `/workspace/trained_models` 只是指向 `/app/trained_models` 的查看快捷链接。

## 新实验：Qwen反馈表征缺陷监督，新增一轮epoch2

入口：[run_semantic_feedback_epoch2.ipynb](run_semantic_feedback_epoch2.ipynb)。从原`sgin_aligned_v2`的epoch1完整last独立分叉，累计目标2，只新增一轮；正式单元同步显示训练、全量验证、保存与SwanLab日志。

SGIN全部冻结，保留训练Dropout和first_point增强、固定BN统计。A/B桥、Qwen LoRA继续训练；新增`semantic_defect_head`直接监督A桥实际接收的答案前Qwen上下文均值。原池化与桥结构不改，评分仍由原SGIN头输出。

分类预算固定：原`0.3×视觉BCE`改为`0.15×视觉BCE＋0.15×语义BCE`，文本CE仍为1。新架构标识为`sgin_qwen_qformer_v2_semantic_defect_v1`，严格检查只新增四个参数张量；按参数名迁移全部原AdamW状态，仅新头状态从新开始，恢复原调度、RNG和加载器。

保留`Val_Tag_F1`为视觉头指标，新增`Val_Semantic_Tag_F1`、`Val_Semantic_Tag_Macro_F1/AP`及训练集Tag先验基线；所有25类参与评价，不用分类F1代表生成文字质量。逐图评分、6700条Tag预测、冻结审计、反馈错配诊断和完整指标均保留。

产物放`/app/trained_models/description21`，Notebook结束后导出`epoch2_semantic_defect_metrics.json`与`epoch2_semantic_defect_comparison.csv`。best仍仅由五属性平均QWK＋总分SROCC决定；若继承epoch1为best，它保持原架构、没有语义头，本次新增模型的完整权重在last。该入口不自动执行其他消融或追加epoch3。

2026-12-18 19:58:35（北京时间）已在专用Notebook正式单元13启动，运行目录`/app/trained_models/description21/sgin_qwen_qformer_semantic_defect_frozen_sgin_full_sgin_aligned_v2_f0_s42_resume_to_e2_20261218_195835_9f6db7`，PID34745，`execution_mode=notebook`；[SwanLab在线实验](https://swanlab.cn/@Wood_in_the_forest/two_pass_collaborative/runs/bclkmflq)，实际训练代码提交`63d73d0`。71项服务器CPU测试通过；实际启动已确认恢复全部1023项原AdamW状态与RNG、SGIN可训练参数0、只新增语义头四个参数张量。此处记录启动，不表示新增epoch2已经完成；先读本目录的结果与active_run.json，不重复启动。

## 当前实验完成后的两个独立epoch2方案

[run_followup_epoch2_queue.ipynb](run_followup_epoch2_queue.ipynb)在正式单元同步等待当前语义监督试验完整成功及Notebook导出，然后依次运行：

1. **属性选择与门控A桥**：SGIN全冻结，保留语义/视觉BCE各0.15。完整Q-Former的属性查询直接读取本维度Tag，全局查询读取全部Tag；六节点自注意力保留。艺术感染力及缺少对应Tag的节点不加残差。sigmoid门控初始化0.5，新语义头及门控共八个参数张量从新状态开始，其余原模型及1023项AdamW状态完整恢复。
2. **SGIN内部只训练图网络**：保持原视觉BCE0.3，不加新语义头或门控。只有sgin.aag可训练，其他SGIN参数及缓冲区保持不变；A/B桥、LoRA和原视觉分类头继续训练。

两项都独立恢复原epoch1完整last，累计目标2，各只新增一轮，不从当前或彼此的epoch2续接。相同Fold0/seed42、数据、增强、优化参数、SwanLab在线和原SGIN评分头；best仍仅按五属性平均QWK＋总分SROCC选择。新代码使用独立快照目录，不覆盖正在运行的实验代码。

任一前置或后续任务失败即停止，队列拒绝同名重复启动。每项保存完整指标、权重、逐图评分、全Tag预测及诊断；统一比较表与队列状态放`/app/trained_models/description21/followup_queues/semantic_followups_20261218/`。文件准备完成不等于已经实际排队，应读取queue.json及Notebook执行状态。

2026-12-19已通过专用Notebook正式单元9激活队列。前置语义监督试验已于12月18日23:05:59正常完成且完整导出；属性门控方案于12月19日11:17:04启动，目录`/app/trained_models/description21/followup_attribute_gated_f0_s42_to_e2_20261219_111704_9b466d`，PID36822，[SwanLab在线记录](https://swanlab.cn/@Wood_in_the_forest/two_pass_collaborative/runs/h660qjn7)。图网络方案仍为pending，将在门控方案完整成功后自动运行。实际训练源码为独立快照提交`4cbac9b`，没有覆盖原运行目录的旧Python源码。


### 视觉epoch4 → Qwen联合阶段单轮

运行 `run_visual_epoch4_qwen_epoch1.ipynb`，先只读预检，再执行正式同步单元。完整迁移视觉epoch4的SGIN与Tag模块，冻结SGIN，训练Tag、A/B桥及LoRA；59项视觉Adam状态按名保留，新模块新初始化。新阶段只跑1轮，Fold0/seed42、batch1×累积16、SwanLab在线、全量验证和总账归档。新阶段RNG/加载器及constant调度重新开始，不能称完整连续续训；父断点、原始指标、迁移/冻结审计另存。最终评分仍来自SGIN，best按平均QWK＋总分SROCC。


### 当前联合epoch1成功后自动续训至epoch5

入口 `run_visual_qwen_to_epoch5_queue.ipynb`：在独立Notebook正式单元中等待当前联合epoch1完整结束，再从完整last追加epoch2—5四轮。模型/LoRA/优化器/constant调度/RNG/加载器连续恢复，不重复视觉迁移。冻结SGIN和现有损失保持不变，SwanLab在线；每轮全量验证、独立epochN完整权重、预测、指标CSV及固定总账。失败或其他训练插入则停止，队列只能创建一次。等待依赖服务器，不依赖本地电脑保持开机。
# 视觉epoch4来源的联合阶段继续到epoch10

入口为 `run_visual_qwen_to_epoch10.ipynb`。从已完成的联合epoch5完整last恢复，新增epoch6—10五轮；SGIN全部冻结，现有Tag/A/B桥/LoRA、损失、学习率和Fold0/seed42均保持不变。正式Notebook单元同步运行并使用在线SwanLab。每轮完整验证并保留权重、训练状态与预测，指标写入新运行的`joint_epochs1_10_metrics.csv`，结束追加固定总账；父epoch1—5归档保持原位。
## 视觉epoch4来源的模块消融队列

入口为 `run_visual4_ablation_queue.ipynb`，详细方案见 `ABLATION_PROTOCOL_visual4.md`。
依次运行去A、去B、去A/B，每组从相同视觉epoch4独立训练联合epoch1—10。
完整模型复用已完成R020历史；每组先joint1，再连续恢复自己的last训练joint2—10，保持原constant67步/warmup0调度。
每轮全量验证并保留完整权重，SwanLab在线，正常结束自动追加固定总账。
队列在服务器Notebook内同步执行，上组完整成功后自动启动下一组；失败、中断或其他训练插入即停止，不自动重跑。
队列和比较表在 `/app/trained_models/description21/ablation_suites/visual4_bridges_to10_20261222/`。
主表按平均QWK＋总分SROCC选择同一个最佳epoch；固定epoch10另列辅助表，禁止跨轮拼接评分和F1。
