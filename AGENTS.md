# description21 项目长期约束

## 固定第二研究点模型，转入论文整理（2026-12-29，用户最新决定）

- 用户明确表示“不打算调模型了”。固定当前SGIN–Qwen框架及已完成实验，后续不主动修改架构、损失、冻结策略或追加调参/训练；旧串行训练授权已经执行完毕，不能据此继续新增实验。用户后续另有明确要求时再开展对应工作。
- 第二研究点按“素描多属性评分、缺陷识别与辅助文字反馈的大小模型协同方法”组织；SGIN仍负责最终评分，Qwen负责辅助描述，通过A/B桥交互。评分综合表现与第一点接近，当前完整模型在已完成四组消融的预设联合指标上最优，但增益较小，不包装成显著超越第一点或每项指标均最好。
- 主结果固定Full联合epoch5，评分与Tag指标全部使用同一断点；epoch10及各组F1峰值仅作为明确标注的辅助分析，不能跨轮拼接成同一个最终模型结果。
- 接下来优先整理数据集扩展、模型方法、实验设置、完整结果/消融、已有标签可核验的预测案例及论文写作。需要案例时可进行独立推理和只读分析，不改变固定模型。辅助描述的模板监督来源及缺少细节真值的限制如实说明，分类F1不作为文本质量指标；最终论文要求由导师把关，不作毕业保证。

## 三组消融epoch1—10已全部完成（2026-12-29实际核实）

- 已重新读取真实queue.json、active_run/result及末轮日志，并对三个末阶段调用只读完整产物核验。队列completed、全部六个子阶段completed/exit0，每组联合epoch1—10齐全，SwanLab finished；全部逐轮权重、268图/6700Tag预测、SGIN冻结和禁用桥审计通过。最终组于2026-12-26 08:56:25北京时间结束。没有自动追加epoch11或其他训练。
- 去A末运行`/app/trained_models/description21/visual4_ablation_no_A_f0_s42_resume_to_e10_20261223_022750_33d2ef`，checkpoint根`checkpoints/grounded_fold0_20261223_022809`，2026-12-24 03:31:08北京时间结束；总账R022，SwanLab `https://swanlab.cn/@Wood_in_the_forest/two_pass_collaborative/runs/7rjqtokq`。
- 去B末运行`/app/trained_models/description21/visual4_ablation_no_B_f0_s42_resume_to_e10_20261224_061149_2cc61b`，checkpoint根`checkpoints/grounded_fold0_20261224_061209`，2026-12-25 06:16:42北京时间结束；总账R024，SwanLab `https://swanlab.cn/@Wood_in_the_forest/two_pass_collaborative/runs/tks2weey`。
- 去A/B末运行`/app/trained_models/description21/visual4_ablation_no_AB_f0_s42_resume_to_e10_20261225_085706_8ba0d6`，checkpoint根`checkpoints/grounded_fold0_20261225_085727`；总账R026，SwanLab `https://swanlab.cn/@Wood_in_the_forest/two_pass_collaborative/runs/9m17zw0a`。末轮日志明确Done；active_run已completed、running=false，不再沿用12月22日启动时的epoch1进度。
- 主选模仍严格最大化平均QWK＋总分SROCC，其他指标来自同一轮：Full epoch5为QWK0.802520686267/SROCC0.900841997391/联合1.703362683659/F1 0.788534157226；去A epoch1为0.800576565268/0.901168805658/1.701745370926/F1 0.745750581499；去B epoch5为0.801301333349/0.900670485419/1.701971818768/F1 0.773328434974；去A/B epoch1评分与去A完全相同、F1 0.736724008975。去A和去A/B评分十轮并列，按既定规则选最早轮；不是这些组的F1最佳轮。
- 固定epoch10辅助F1：Full0.805622341409、去A0.775865479723、去B0.792192881745、去A/B0.746379809681。Full主选模联合指标领先三组，但增幅仅0.00139—0.00162；总分SROCC/RMSE不是每项最优，固定epoch10的联合评分及Macro AP也未优于所有消融。不能声称所有指标/轮次都最好、显著提升，或将F1当文本质量。
- 固定总账现26条运行记录、114行含继承标记的epoch记录，errors为空；六个子运行不是六组独立消融。服务器三份比较CSV齐全。本地报告及四组40行指标导出在`output/experiments/visual4_ablation_20261229/ABLATION_RESULTS.md`、score_best_comparison.csv、fixed_epoch10_comparison.csv、all_epoch_metrics.csv。原始指标和权重未改动。

## 已完成权重存储清理（2026-12-22，用户明确授权）

- 用户要求清理没用的权重。本次仅对已completed/exit0历史运行中SHA-256完全相同的独立副本进行原子硬链接去重；全部权重路径、best/last、逐轮归档、指标和不可变总账内容均保留，没有删除独有模型。当前整个消融运行及本批所有visual4_ablation目录不参与清理；原始专家、SketchSiam/Qwen预训练文件和数据集不在范围内。
- 共处理64份重复物理副本，跨两个不同文件系统合计释放26.9623GiB：`/app/trained_models/description21`34份、12.7578GiB，可用空间214.1662→226.9237GiB；`/workspace/runs/description21`30份、14.2045GiB，该盘剩余2638.2943GiB。不能把两盘合计释放量与仅/app一盘空闲增量相混。
- 审计目录`/app/trained_models/description21/storage_cleanup/20261222/`含inventory_before.json、deduplication_plan.json、deduplication_actions.jsonl、cleanup_report.json；全部被替换文件均完整校验SHA-256和链接身份，原权重访问路径仍有效。总账哈希保持不变，采集报告errors为空；没有停止任何训练/Notebook进程。
- 去重后的已完成权重存在共享硬链接，应视为只读历史归档。后续续训须加载父断点并写入新的运行目录；不要对旧best/last/epochN的模型或训练器文件进行原地写入，否则会同时改变其他同内容别名。当前运行中的快照和保存策略未改动。

## 视觉epoch4三组模块消融串行启动（2026-12-22，最新明确授权）

- 用户明确要求“开始跑吧，一旦一个跑完就下个无缝连接”。授权顺序为去A桥、去B桥、去A/B桥三组，每组从相同视觉epoch4独立开始联合epoch1—10，共30个新增联合epoch；完整Full主线复用R020，不重训视觉预热或完整模型，不追加epoch11，不启动其余旧消融变体。
- 专用入口`description21/run_visual4_ablation_queue.ipynb`，执行器`visual_ablation_queue.py`；隔离快照`/workspace/experiment_versions/visual4_ablation_v1_20261222/description21`，一次性控制`/app/trained_models/description21/ablation_suites/visual4_bridges_to10_20261222/queue.json`。GitHub推送、服务器pull后，经Notebook正式单元同步激活；必须读取真实Notebook、active_run和日志才确认启动。
- 每组均显式迁移相同视觉epoch4及59项视觉Adam状态、新建共同seed42桥和LoRA。为严格沿用主线constant67/warmup0日程，每组先joint1，再完整恢复自己joint1的模型/LoRA/Adam/调度/RNG/加载器继续joint2—10；不能将上一组last传给下一组。SGIN全冻结、训练Dropout、固定BN、原002和Fold0/seed42、batch1×累积16、每轮67次更新及原损失/学习率不变。
- 新参数`--visual-ablation no_A|no_B|no_AB`必须与禁用开关逐项一致，仅显式授权三种变体；普通视觉迁移仍禁止无声明关闭桥。保留各模块构造以保持共同初始张量不受开关影响；去B为零值软前缀占位，长度不变，仍保留图像摘要和视觉Tag支路。不能称为完全无视觉Qwen或纯SGIN。
- 每组结束核对正常exit0、全部10轮268图/6700Tag指标/预测、逐轮完整权重、SGIN冻结和被禁用桥执行/哈希审计、SwanLab finished及完整last/best后，服务器队列自动启动下一组。任一失败/中断、其他训练插入、资源不足或审计不完整则停止剩余队列，不自动重跑。
- 主表`score_best_comparison.csv`在1—10中按平均QWK＋总分SROCC选轮，其他指标来自同一轮；并列取较早轮。`fixed_epoch10_comparison.csv`补充相同轮数的缺陷F1，`all_epoch_metrics.csv`保留全历史。每轮保存全部产物到/app/trained_models/description21，正常结束自动追加固定总账，旧总账不可改写。
- 此段记录本次授权和实现协议；未读取实际运行证据之前不得声称队列已开始或某组已完成。
- 已推送提交`bd78469ba33ab87c9081d152b6f4c228645bc0e0`，服务器实际通过GitHub pull建立上述独立快照；74项服务器CPU测试通过，完整参照R020和父视觉重放核对通过，部署时可用约214GiB。仅升级结果采集进程至新快照PID52226，旧总账逐字节保持不变。
- 已通过专用Notebook正式单元5实际激活，工作区`auto-w`；配置单元execution1、计划单元execution2、正式运行单元busy。首组去A于2026-12-22 23:40:30北京时间启动，运行`/app/trained_models/description21/visual4_ablation_no_A_f0_s42_joint1_20261222_234030_5ca591`，PID52835，execution_mode=notebook；SwanLab在线`https://swanlab.cn/@Wood_in_the_forest/two_pass_collaborative/runs/39tjk5x9`。日志已进入epoch1并处理训练图片，无新增epoch验证结果；no_B和no_AB仍pending，不得误称三组已完成。
- 实际日志确认迁移443个视觉张量、59项视觉Adam状态、查询词向量一致、A投影零初始化；SGIN可训练0、完整起始哈希`664c893985b444713dd1e6d85f2be72ae08955783364ea9fe5a5e4605698c186`，A关闭/B开启。队列阶段的run_dir在同步子进程返回前可能为空，读取active_run定位实际PID和日志。

## 消融比较口径确认（2026-12-22）

- 用户明确要求后续比较从epoch1—10中选择指标最好的轮次。唯一主指标仍为五属性平均QWK＋总分SROCC；主表中QWK、SROCC、PLCC、RMSE、MAE及Tag指标必须来自同一个选中epoch，不把epoch5的评分和epoch10的F1拼成一个模型结果。并列时保留较早轮次；固定epoch10可另列辅助表。
- 当前视觉epoch4来源联合阶段已完成至epoch10：运行`/app/trained_models/description21/visual_epoch4_qwen_joint_resume_to_e10_f0_s42_20261222_004424_5eb14a`，checkpoint根`checkpoints/grounded_fold0_20261222_004446`，completed/exit0，2026-12-22 14:45:50北京时间结束。控制记录completed，SwanLab finished，总账R020，归档报告errors为空；新增epoch6—10每轮268图/6700Tag预测及独立完整模型/LoRA/训练器均核实，SGIN冻结哈希均未改变。
- 此主线联合最佳仍为epoch5：QWK0.802520686267、SROCC0.900841997391、联合1.703362683659、Tag F1 0.788534157226。epoch10：QWK0.796474178532、SROCC0.900462800013、联合1.696936978546、Tag F1 0.805622341409。不能按F1将epoch10改称评分联合最佳。
- 现有`run_ablation_experiments.ipynb`/`ablation_experiments.py`使用旧专家起训及第1轮训练SGIN的方案，与当前共享视觉epoch4、联合阶段始终冻结SGIN不同。当前`visual_to_qwen.py`也明确禁止去A/B，因此不能直接套用旧Notebook或只切参数就声称已适配当前方案。
- 第一批建议模块对照为去A、去B、去A/B，均从相同视觉epoch4断点独立开始联合epoch1—10，不从已联合训练的epoch5或epoch10删模块后续训。完整模型可复用R020完整1—10历史。所有共同优化、冻结、数据、验证和归档条件保持一致；预热四轮与联合十轮分别记数。细则见`description21/ABLATION_PROTOCOL_visual4.md`。本次确认比较规则及讨论实验设计，不等同已实际启动新训练。

## 联合阶段累计epoch10续训（2026-12-22，最新明确授权）

- 用户明确要求“继续跑，跑到epoch10”。本次只从刚完成的视觉epoch4来源联合epoch5完整last续训，新增联合epoch6—10五轮；覆盖此前累计5轮上限，不重跑视觉预热和联合epoch1—5，不追加epoch11。
- 父运行`/app/trained_models/description21/visual_epoch4_qwen_joint_resume_to_e5_f0_s42_20261221_110857_8bab82`，父断点`checkpoints/grounded_fold0_20261221_110917/last`。已确认completed/exit0、队列completed，epoch5为best：平均QWK0.802520686267、SROCC0.900841997391、联合1.703362683659、Tag F1 0.788534157226；总账R019。
- 新入口`description21/run_visual_qwen_to_epoch10.ipynb`，执行器`joint_to_epoch10.py`；独立快照`/workspace/experiment_versions/visual_qwen_joint_to10_v1_20261222/description21`。推送GitHub、服务器pull后，通过Notebook正式单元同步启动，SwanLab在线；不得修改任何历史快照或权重。
- 完整恢复父epoch5模型、LoRA、全部816项Adam状态及两组参数顺序、constant调度total_steps67/warmup0、Python/NumPy/Torch CPU/CUDA RNG与加载器状态；期望completed5/next6/target10/global_step335、option_changes空。不重新执行视觉迁移、不重新初始化A/B桥、Tag头或LoRA。
- 保持SGIN全部冻结、训练Dropout、first_point增强、固定BN，Tag/A/B桥/LoRA训练；原002、Fold0/seed42、batch1×累积16、每轮67次更新、全部学习率/衰减及损失系数不变，分数仍由原SGIN头输出。best只按五属性平均QWK＋总分SROCC。
- 父epoch1—5完整归档保留在原运行；新运行继承1—5指标、预测及epoch5完整权重，新增6—10每轮独立完整模型/LoRA/训练器和全量268图/6700Tag验证。逐轮更新`joint_epochs1_10_metrics.csv`，结束自动追加固定总账。
- 一次性控制目录`/app/trained_models/description21/joint_continuation_queues/visual_epoch4_joint_to10_20261222/`。只有读取真实Notebook、active_run及日志后才能声称已启动；仅有本授权和代码不表示训练已经运行。失败/中断或其他任务插入均停止，不自动重跑。

## 联合阶段累计epoch5条件续训（2026-12-20，最新授权）

- 用户要求当前一轮跑完后自动继续，累计跑完5个epoch。本次将当前Qwen联合阶段epoch1算作第1轮，成功后追加联合epoch2—5四轮；不重跑视觉预热、不追加联合epoch6。覆盖此前只授权一个联合epoch的上限。
- 当前联合epoch1已通过专用Notebook实际启动，运行目录`/app/trained_models/description21/visual_epoch4_qwen_joint_stage1_f0_s42_20261220_205337_b5bf6b`，checkpoint根`checkpoints/grounded_fold0_20261220_205357`，SwanLab `https://swanlab.cn/@Wood_in_the_forest/two_pass_collaborative/runs/qwgoknc0`，来源`d277a00`独立快照。已确认迁移443个视觉状态张量、59项视觉Adam状态，SGIN可训练0、固定查询一致、新反馈投影零初始化；这只是启动记录，不代表epoch1已结束。
- 新入口`run_visual_qwen_to_epoch5_queue.ipynb`，执行器`joint_to_epoch5_queue.py`，独立新快照`/workspace/experiment_versions/visual_qwen_joint_to5_v1_20261220/description21`；不得热更新当前d277a00快照或其训练结束才导入的模块。Notebook正式单元同步等待和续训，服务器持有等待逻辑，不依赖本地电脑保持开机。
- 条件触发：当前result completed/exit0、原Notebook控制记录completed、268图/6700Tag完整验证和预测文件、冻结审计、完整last（含LoRA/训练器）、比较CSV和在线SwanLab证据齐全后启动。失败、中断、插入其他训练、前置文件不完整均停止，不自动重跑。一次性队列目录`/app/trained_models/description21/joint_continuation_queues/visual_epoch4_joint_to5_20261220/queue.json`，实际是否激活以Notebook和该状态文件为准。
- 仅从当前联合epoch1的完整last连续恢复模型/LoRA/全部Adam状态/constant调度/RNG/加载器；不再执行视觉epoch4的Tag迁移和59状态注入，不重新初始化交互模块。期望completed1/next2/target5/global_step67、option_changes空、RNG完整。模型保留视觉epoch4来源标记，迁移审计继承而非冒称重新迁移。
- 保持当前冻结SGIN、训练Dropout、first_point增强和固定BN，Tag/A/B桥/LoRA训练，原002、Fold0/seed42、batch1×累积16、每轮67更新和全部损失/学习率。仍由SGIN原头最终评分，best仅按五属性平均QWK＋总分SROCC；不在此队列同时改架构、门控、文本系数或训练范围。
- 每轮完整验证并保存评分、Tag指标和预测；`--archive-each-epoch`额外独立保存联合epoch1继承档及新epoch2—5完整权重/LoRA/训练器，保留best/last。`joint_epochs1_5_metrics.csv`和逐轮JSON同步更新；结束自动追加固定总账，继承epoch1不能冒充本次新训练。此节为授权协议，未读取真实状态前不能声称队列已运行或训练已完成。


## 视觉epoch4接入Qwen单轮（2026-12-20，最新明确授权）

- 用户明确要求从本次视觉预热epoch4接入Qwen，只新增1轮；推送GitHub、服务器pull、Jupyter正式单元同步、SwanLab在线、完整指标并追加固定总账。不追加第2个联合epoch，不从旧联合epoch1或视觉epoch10续接。
- 父断点为`/app/trained_models/description21/sgin_tag_visual_resume_f0_s42_to_e10_20261220_200623_df64ee/checkpoints/grounded_fold0_20261220_200634/epoch4`。该视觉运行已completed/exit0；联合最佳为epoch4，平均QWK0.800576565268、SROCC0.901168805658、联合1.701745370926、Tag F1 0.722107243650；F1最高另为epoch8（0.762105263158）。所有epoch1—10完整权重保留，总账17项，无冲突。
- 新入口`run_visual_epoch4_qwen_epoch1.ipynb`，执行器`visual_qwen_stage.py`；独立快照`/workspace/experiment_versions/visual_epoch4_qwen_stage1_v1_20261220/description21`，不修改任何历史运行源码。一次性控制`visual_qwen_stages/visual_epoch4_joint1_20261220/control.json`，必须核对真实Notebook、active_run和日志才确认启动。
- 显式迁移完整SGIN、49patch投影/位置编码、Set Transformer、Tag路由及分类头；完整键名/形状严格核对，原固定查询词向量与新Qwen嵌入逐值一致。`initial_sgin`必须也来自选定视觉epoch4，新A桥输出投影严格零初始化，初始评分函数保持父模型。
- 本轮冻结全部SGIN（保留训练Dropout、first_point增强、固定BN）；Tag、原A/B桥和Qwen LoRA训练，不新增语义头或门控。分数始终出自原SGIN评分头。保留原联合目标：原评分损失＋0.2未交互评分锚定＋0.001反馈残差惩罚＋文本CE1＋视觉Tag BCE0.3；冻结SGIN时锚定项对训练参数无梯度。这是阶段切换，不宣称严格单变量对照。
- 原59项视觉AdamW状态按参数名完整迁移（51项Tag活跃、8项图网络冻结但状态保留），新桥及LoRA独立初始化。新联合阶段seed42和加载器重新播种、constant 67步/warmup0；不是视觉RNG/调度连续续训。Fold0、原002、batch1×累积16、67次更新，SGIN lr1e-5/WD2e-5、Tag/桥/LoRA lr8e-5/WD.01。
- 新阶段epoch1对应视觉4轮之后新增的第1个联合轮；不把视觉1—4计为联合历史。完整268图/6700Tag验证及所有评分/分类指标、best/last模型/LoRA/训练器/RNG/加载器、迁移记录、冻结哈希、反馈诊断全部保存到/app/trained_models/description21；best仍仅用平均QWK＋总分SROCC。原总账历史保持不变，新增记录带实际父视觉断点。


## SGIN＋Tag累计epoch10续训（2026-12-20，最新明确授权）

- 用户已明确选择累计到epoch10、追加9轮，并再次要求每轮计算指标、现在启动。此授权覆盖旧的只跑一个视觉epoch限制；仅接续该视觉预热epoch1，不接Qwen，不重训epoch1、不追加epoch11。
- 入口`run_sgin_tag_to_epoch10.ipynb`，执行器`visual_warmup_continuation.py`、训练`train_sgin_tag_resume.py`及严格恢复助手`visual_warmup_resume.py`。源代码用新的独立快照`/workspace/experiment_versions/visual_warmup_resume_v1_20261220/description21`，保持旧快照和历史权重不变。
- 父断点为`/app/trained_models/description21/sgin_tag_visual_warmup_graph_only_f0_s42_e1_20261219_173413_1257bf/checkpoints/grounded_fold0_20261219_173423/last`，已只读确认epoch1/step67、59项AdamW状态、原两组51/8项参数、完整RNG和加载器状态；空间216GiB。恢复原constant调度的total_steps67/warmup0，仅延长累计目标，不重置优化器。
- 保持SGIN只训练aag、Tag分支训练，其余SGIN含原评分头冻结；FP32、原002数据、Fold0/seed42、first_point增强及训练Dropout、固定BN、batch1×累积16、每轮67次更新、原评分损失＋0.3 Tag BCE。固定查询词向量恢复自父断点，不运行Qwen Transformer，无A/B桥和LoRA。
- Jupyter正式单元同步运行、SwanLab在线。每一轮均完整验证268图/6700Tag，保存所有评分指标及F1/Macro_F1/AP、逐图/Tag预测和冻结审计。保留epoch1继承行，每轮新增独立完整epochN权重和训练状态；last/best为同运行目录内原子更新的链接，旧epoch归档不被覆盖。best只按五属性平均QWK＋总分SROCC。
- epoch_metrics.json及epochs1_10_metrics.csv逐轮更新，完整完成后自动追加固定总账。正式启动前必须核验父模型重放、参数名及分组、59项优化器状态、数据/静态查询和RNG，实际是否启动以Notebook、active_run.json及日志为准，不能仅凭本协议或代码文件冒称已运行。

## 第一点评分基线复现补充（2026-12-20，只读核对）

- 已重新读取第一点原始150轮日志和268图历史预测，核实联合指标最大为epoch30（限制2—80及全150轮均选30）；总分SROCC最大为epoch66。原SGIN/train_eval.py的best_expert按总分SROCC保存，SGIN/metrics-80qwk-srocc.py按QWK＋SROCC汇总，这是两套基线不一致的主要证据。
- 论文epoch30：五属性平均QWK0.808442986224、SROCC0.894827852134、联合1.703270838358、RMSE3.952766375902。历史预测重算的五项QWK逐项与epoch30吻合。
- 当前指定完整权重的预热前实测：平均QWK0.798290458192、SROCC0.901703923010、联合1.699994381202、RMSE4.525467392471。其五项QWK逐项与原日志epoch66一致，SROCC非常接近；checkpoint仅有state_dict无epoch元数据，不能宣称直接读出第66轮，也不再索要其他“6月权重”。保留用户指定专家文件，论文历史结果与权重实测分列。
- 原Fold0/seed42名单及268图标签核对通过；总分标签按原代码float32转换后逐图相等，原十进制表示最大差约3.052e-6。原生序数阈值解码规则一致；连续分四舍五入是另一算法，不用来凑指标。4张固定CPU图原单体/拆分实现的全部logits及总分逐值相同，预处理也逐值相同；当前268图字节指纹已保存，但旧预测无图像字节哈希，不能证明旧图字节身份。
- 可复用核对脚本`description21/audit_baseline_reproduction.py`只重算既有预测及可选CPU功能回放，不训练。报告与JSON/CSV在`/app/trained_models/description21/experiment_results/baseline_reproduction_20261220/`。本审计单独归档，不伪造新训练或覆盖不可变总账。

## 无Qwen前向的SGIN＋Tag单轮预热（2026-12-19，最新授权）

- 用户明确同意：等当前属性门控、SGIN图网络两项对照都完整结束后，先不接Qwen，训练SGIN＋Tag一个epoch；推送GitHub并在服务器pull，在Jupyter正式单元同步运行，SwanLab在线，结果追加固定总账。本次只授权此视觉阶段1轮，不自动进入后续Qwen阶段。
- 入口`description21/run_sgin_tag_warmup_epoch1.ipynb`；等待执行器`visual_warmup_queue.py`，训练入口`train_sgin_tag_warmup.py`，模型`visual_warmup.py`。必须独立快照`/workspace/experiment_versions/visual_warmup_v1_20261219/description21`，不得热更新当前4cbac9b队列快照或覆盖其运行中的源码。
- 等`/app/trained_models/description21/followup_queues/semantic_followups_20261218/queue.json`两项completed、各exit_code0、268图/6700Tag验证、冻结审计、完整last和五行比较表导出后才启动；前置失败/中断或插入其他训练均停止。同名新队列只能创建一次，不自动重跑。
- 本次从`/workspace/ckpt/_model_tavar_geye37_nossl_Fold020260308_133317_best_expert.pth`完整专家初始化，新Tag模块随机初始化，fresh epoch1/67次更新，不恢复旧联合epoch1或两项对照的epoch2；新AdamW两组并保存完整状态。SGIN只训练aag，其余SGIN含原评分头冻结；Tag证据模块及分类头训练。保留first_point增强、训练Dropout、固定BN，Fold0/seed42、batch1×累积16、原002标注、SGIN lr1e-5/Tag lr8e-5及对应WD2e-5/.01；constant调度warmup0。
- 完整复用49patch投影、Set Transformer、Tag条件图/patch路由及tag_defect_head。固定Tag查询与原字符串一致，仅从Qwen本地safetensors读取所需词嵌入行，不实例化7B Transformer、不执行Qwen前向、不训练LoRA，没有A/B桥或文本CE。须如实注明仍复用Qwen固定词向量，不能声称完全不使用任何Qwen预训练信息。
- 真实Tag BCE直接回传SGIN图网络（不能保留旧detach阻断）；总目标为原五属性序数SUM＋0.02总分MSE＋0.3 Tag BCE，每张图评分只算一次，没有重复的0.2未交互评分锚定。原SGIN头始终输出分数，best仍只按五属性平均QWK＋总分SROCC。SGIN/Tag路径FP32；新Tag初始化的随机序列不同于先装配Qwen，属于新训练策略，不冒称严格单因素消融。
- 运行前单独验证原专家和新Tag初始状态，initial不是已训练epoch，不参与本次best；训练后保留268图评分、6700Tag预测、全部指标、原生SGIN冻结补集哈希、Tag BCE到aag梯度证据和训练时间。完整last/best用`sgin_tag_warmup.pt`，包含完整模型、静态查询、训练器/RNG/加载器状态及迁移说明；没有Qwen/桥/LoRA权重，后续需显式迁移。
- 新产物仍在`/app/trained_models/description21`；等待状态在`visual_warmup_queues/sgin_tag_epoch1_20261219/queue.json`。采集器须兼容新阶段且保持全部既有总账条目不变；旧6ba9777采集进程升级前先核对自身PID、脚本和哈希，不能误停训练进程。实际是否排队以Notebook正式单元及queue.json为准，仅有本协议和源码不代表已运行。

## 实验结果持续归档（2026-12-19，用户明确要求）

- 每次实验正常完成后自动追加到固定总账，不能只在聊天中给结果。固定目录为`/app/trained_models/description21/experiment_results/`，阅读入口`EXPERIMENT_RESULTS.md`，实验末轮对照`experiments.csv`，各轮全部指标`epoch_metrics.csv`；不可变历史追加到`results.jsonl`。
- 采集器`description21/experiment_results.py`同时扫描历史`/workspace/runs/description21`和新产物根目录；只根据completed/exit_code0及实际epoch_metrics归档。原文件、父断点、划分/配置哈希、SwanLab与实际保留的best/last路径一起记录。无结束记录、失败、smoke或只读诊断须单独标注，不能冒充完整验证结果。
- 续训必须依据resume_manifest标识继承轮次和本次新增轮次；表格统一展示本次最后一轮，另列本次联合最佳和历史best是否继承。best仍只按五属性平均QWK＋总分SROCC。视觉与语义F1分别记录，缺失留空，不能当成文字质量。相同划分不等同严格单变量实验。
- 同一运行幂等归档，不重复追加；若已归档来源变化则保留旧值并报告冲突，不静默重写。CSV和Markdown可从总账重建；原始指标及权重不搬动。
- 已在新的experiment_runner中接入结束回调。当前运行的4cbac9b隔离快照不得热更新，须通过独立的轻量结果采集进程覆盖当前队列和旧Notebook；该进程只扫描结果，不提交训练任务。实际部署与进程存活应查report_status.json与watcher.json，不能仅凭代码存在冒称自动采集已启动。

## 两项后续epoch2串行队列（2026-12-18，最新明确授权）

- 用户已明确要求当前实验结束后自动运行两个方案：先“按属性选择与门控的A桥反馈”，再“SGIN内部只训练图网络”。两项都独立从原sgin_aligned_v2 epoch1完整last开始，累计目标2，各只新增一轮；不从当前语义实验的epoch2或上一方案续接，不追加epoch3。
- 入口为`description21/run_followup_epoch2_queue.ipynb`，执行器`followup_epoch2_queue.py`。在Notebook正式单元同步等待并运行；等待当前语义实验`..._20261218_195835_9f6db7/run.json`完成、exit_code0、完整last/epoch_metrics以及Notebook比较CSV、协议和parent_audit全部导出后才启动。前置失败、其他任务插入、后续任一方案失败/中断均停止剩余队列，不自动重跑。
- 新源码放独立快照目录`/workspace/experiment_versions/followup_epoch2_v1_20261218/description21`，不能覆盖当前PID34745使用的`/workspace/description21`源码，包括其结束时才导入的诊断模块。新Notebook可放原运行目录供Jupyter打开，实际子进程使用独立快照；部署前后核对当前split_manifest内全部源码哈希不变。
- 属性门控方案在原epoch1独立分叉，SGIN全部冻结、语义BCE0.15＋视觉BCE0.15、文本CE1。保留原六节点完整Q-Former自注意力，cross-attention使用按Tag维度的[B,6,T]掩码：global读全部，构图/质感/明暗/结构对应节点直接读各自维度；艺术感染力及无对应Tag节点残差严格为0。保留间接跨节点信息，不能宣称严格属性隔离。sigmoid门控以0.5初始化，父epoch1的反馈投影已非零，初始函数会改变；这是显式结构分叉。
- 使用`--attribute-gated-feedback --fork-attribute-feedback --freeze-sgin --lambda-tag 0.15 --lambda-semantic-tag 0.15`。架构`sgin_qwen_qformer_v2_semantic_defect_v1_attr_gated_v1`；只新增语义头和门控八个参数张量，全部1023项原AdamW状态按名迁移，其余模型、调度、RNG及加载器完整恢复。不得静默容忍其他缺失。
- 图网络方案保持原视觉BCE0.3、文本CE1，不加语义头或门控；`--sgin-graph-only --fork-sgin-graph-only`，仅sgin.aag可训练（实际完整SGIN约656640参数），SGIN其他部分含融合、属性模块和原评分头全部冻结。A/B桥、LoRA和视觉分类头继续训练；保留原两组AdamW及全部状态。每步检查aag梯度存在、冻结部分无梯度，逐轮审计非aag所有参数和缓冲区哈希不变。
- 两项保持原002数据、Fold0/seed42、batch1×累积16、67次更新、first_point增强、训练Dropout、固定BN统计，warmup_ratio0.01并恢复实际warmup_steps0/total_steps67。最终评分仍由原SGIN头输出，best唯一规则仍为五属性平均QWK＋总分SROCC。继承epoch1仍是原架构历史best，新模型完整权重始终保存在各自last。
- 每项保留逐轮指标、268张图评分、6700条Tag预测、反馈错配诊断和SwanLab在线日志；额外记录门控有效值及冻结范围审计。序列状态与比较表位于`/app/trained_models/description21/followup_queues/semantic_followups_20261218/`，包括原epoch1、旧全冻结epoch2、当前语义监督epoch2及两项新结果；不能将缺少的语义F1填为0或代表文本质量。
- 目前此节为授权和实现协议；是否已实际排队必须查看该queue.json及Notebook，不根据文件存在就冒称已运行。禁止重复创建同名队列或同时启动13组消融。
- 后续变体与队列已在隔离候选目录通过86项服务器CPU单元/回归测试，含属性掩码、门控梯度、艺术感染力零残差、Tag排列不变性、八项新参数迁移、GCN冻结补集审计、诊断重放和串行成功/失败路径；12个队列Notebook单元已编译。这不代表两个真实7B训练已经开始。
- 2026-12-18已完成代码推送、服务器pull和独立快照部署（代码提交`4cbac9b`），但当晚网络断连，队列未实际激活。2026-12-19恢复平台Notebook入口后，已通过专用Notebook正式单元9实际激活队列；Jupyter工作区为`followup-epoch2-20261218`，内核`dc709276-88d4-46e9-b788-6f1aa895cdc1`处于busy。该状态不是仅保存了Notebook文件。
- 属性门控方案已于2026-12-19 11:17:04（北京时间）实际启动，运行目录`/app/trained_models/description21/followup_attribute_gated_f0_s42_to_e2_20261219_111704_9b466d`，PID36822，execution_mode=notebook；SwanLab在线`https://swanlab.cn/@Wood_in_the_forest/two_pass_collaborative/runs/h660qjn7`。实际恢复1518个原自定义张量、1023项原AdamW状态和完整RNG；仅语义头及门控八项新参数独立初始化，SGIN可训练参数0、哈希仍为e2fe15ff6c899d5fc4c3d81d7cb03a4900ed9260f5c8f30a0c72392a352b06fc。
- 当前队列state=running，attribute_gated=running、sgin_graph_only=pending。执行器在start_training同步返回后才写stage.run_dir，因此运行阶段该字段可能暂为空，应同时读active_run.json定位实际PID和日志，不能据空字段误判未启动。后续第二项只在第一项完整成功、验证和审计通过后自动启动；此处不表示两个新增epoch2已完成。

## 2026-12-19连接与代理绕过恢复

- Windows当前ProxyOverride与Clash Verge持久system_proxy_bypass是两层设置。已通过Clash Verge 1.7.7的“系统代理设置”界面保存精确域名`lab-jupyter-31007.tail487e12.ts.net`，核实verge.yaml已持久包含该域名、use_default_bypass=true、enable_system_proxy=true，Windows有效列表也包含该域名。配置路径为用户Roaming目录下`io.github.clash-verge-rev.clash-verge-rev/verge.yaml`；不存储或打印控制接口secret。
- 直接访问Jupyter路径可能被平台跳转至/notebooks；平台登录有效不等于Notebook网关入口已激活。已在工作台仅点击用户“李晓慧_测试”、端口31007这一行的“打开”，恢复Jupyter会话；没有停止、重启或重新分配容器。

## Qwen反馈表征缺陷监督单轮分叉（2026-12-18，最新授权）

- 用户已明确要求实施第一个方案、跑一个新增epoch、推送GitHub并在服务器pull，通过Jupyter正式单元同步运行并保留指标。本次只从原sgin_aligned_v2 epoch1完整last分叉到累计epoch2，不接续旧epoch10，不追加epoch3。
- 专用入口为`description21/run_semantic_feedback_epoch2.ipynb`。父断点仍为`/workspace/runs/description21/sgin_qwen_qformer_full_sgin_aligned_v2_f0_s42_20261206_232148_f6d977/checkpoints/grounded_fold0_20261206_232207/last`。SGIN全部冻结、训练Dropout和first_point增强保留、BN统计固定；A/B桥和LoRA继续训练。
- 新增`semantic_defect_head`（LayerNorm＋Linear），直接读取A桥实际使用的答案前上下文均值`tag_feature`，用原25类真实has_defect监督。保持原池化、A/B结构、文本CE=1和原SGIN最终评分头；不同时加入属性门控、原生Qwen视觉或其他冻结方案。
- 分类总预算固定0.3：原视觉BCE0.3改为视觉0.15＋语义BCE0.15。这是监督分配策略对照，不能声称视觉损失系数完全不变。使用`--lambda-tag 0.15 --lambda-semantic-tag 0.15 --freeze-sgin --fork-semantic-defect`；唯一声明配置变化为上述两个系数及freeze_sgin False→True。
- 方法版本为`sgin_qwen_qformer_v2_semantic_defect_v1`；新增四个参数张量，父模型自定义状态只能缺少这四项。按保存的参数名恢复全部1023项原AdamW状态和原两组顺序，新头独立初始化；恢复constant调度、RNG和加载器状态。保留warmup_ratio0.01，实际恢复warmup_steps0/total_steps67，不重置优化器或静默容忍其他缺失。
- 保留历史Val_Tag_F1作为视觉头指标，新增Val_Semantic_Tag_F1/Macro_F1/AP和仅训练集统计的Val_TrainPrior_Tag指标。所有25类参与指标，保存6700条验证Tag概率和268张图评分；语义分类F1仍不等于生成文字质量。训练先验不得使用验证标签，标签与参考描述不得进入反馈推理输入。
- 新产物仍放`/app/trained_models/description21`，Notebook同步、SwanLab在线、逐轮指标和SGIN冻结哈希审计不变；best仍只按五属性平均QWK＋总分SROCC。继承epoch1的best没有语义头，保留其原架构，不冒称为新方法；本次新语义模型无论优劣均保存在last。完成后导出单轮JSON、比较CSV与上下文错配诊断。
- 启动与完成必须读取active_run.json、实际日志与该Notebook；仅有实现协议不能当作完成证据，避免重复启动。
- 实现已在隔离候选目录通过服务器71项CPU单元/回归测试，含反馈表征的参考答案不变性、语义监督到Qwen/B桥的梯度、全部原AdamW状态按名迁移与下一步更新等价、原SGIN前向及冻结回放；16个Notebook单元已完成语法检查。这些不等同真实7B训练已经启动或一轮完成。
- 已于2026-12-18 19:58:35（北京时间）通过上述专用Notebook正式单元13实际启动，运行目录`/app/trained_models/description21/sgin_qwen_qformer_semantic_defect_frozen_sgin_full_sgin_aligned_v2_f0_s42_resume_to_e2_20261218_195835_9f6db7`，PID34745，execution_mode=notebook，日志train.log；SwanLab在线`https://swanlab.cn/@Wood_in_the_forest/two_pass_collaborative/runs/bclkmflq`，实际训练代码提交`63d73d0`。先查该目录与active_run.json，不重复启动，不把旧ResNet试验completed误认成本轮已结束。
- 实际7B启动日志核实恢复1518个原自定义状态张量，仅新增语义头四个参数；按名恢复全部1023项原AdamW状态及原两组，rng_restored=true，completed_epoch1/next_epoch2/target_epoch2/global_step67。SGIN可训练参数0，起始完整哈希仍为`e2fe15ff6c899d5fc4c3d81d7cb03a4900ed9260f5c8f30a0c72392a352b06fc`；新语义头初始SHA256为`72687dbc7b5447e6e834129c66a7e2f809272526dd1ab9e7951f5580c925d242`。已处理首批训练图片，此处只是启动证据，尚无新增epoch2验证结果。
- 该语义监督单轮实验后来已于2026-12-18 23:05:59（北京时间）正常结束，result.json为completed/exit_code0；2026-12-19队列已核验完整last、epoch_metrics及Notebook比较CSV/协议/parent_audit导出齐全。其指标以原目录epoch2_semantic_defect_metrics.json和比较CSV为准，不把这条完成记录当作两项后续方案已经完成。

## 仅冻结ResNet十轮完成核实（2026-12-18）

- `sgin_qwen_qformer_resnet_frozen_full_sgin_aligned_v2_f0_s42_resume_to_e10_20261217_091228_b77deb`已于2026-12-18 13:13:05北京时间正常完成，result为completed/exit_code0；新增epoch2—10九轮骨干哈希审计均通过。
- best仍继承原epoch1。新增轮次中联合指标最高为epoch8：平均QWK0.8009032472、总分SROCC0.8987414435、联合1.6996446907、RMSE3.9049742222、Tag F1 0.7406162465；不能据此假称另外保存了epoch8完整模型。
- last epoch10：平均QWK0.7978661646、总分SROCC0.8958943448、联合1.6937605094、RMSE3.8943779469、Tag F1 0.7536285821。没有超过旧全冻结SGIN主线的联合最佳结果，不将本分支覆盖为新的默认主模型。

## 仅冻结ResNet续训（2026-12-17，已实际启动）

- 用户明确要求试验“冻结ResNet、图卷积继续训练”，接续此前同一epoch1断点对照的讨论，累计目标采用epoch10：继承旧专家主线已完成的epoch1，新训练epoch2—10共9轮，不重训epoch1、不追加epoch11。用户末句“如果”未写完，已异步询问是否有补充限制；在等待期间准备代码，若有补充及时遵循。
- 专用Notebook为`description21/run_frozen_resnet_to_epoch10.ipynb`。父断点是`/workspace/runs/description21/sgin_qwen_qformer_full_sgin_aligned_v2_f0_s42_20261206_232148_f6d977/checkpoints/grounded_fold0_20261206_232207/last`，不是SketchSiam起训分支，也不从旧冻结SGIN的epoch10续接。
- 使用`--freeze-sgin-backbone --fork-freeze-sgin-backbone`，仅将`freeze_sgin_backbone`从False改成True；`freeze_sgin=False`、`sgin_frozen_eval=False`。只冻结`sgin.backbone`的所有参数，SGIN特征融合、属性模块、GCN、五属性头和总分头保持可训练；A/B桥、Qwen LoRA与Tag分类头继续更新。保留SGIN训练Dropout及first_point增强，全部BN运行统计继续固定。
- 保持完整专家初始化、原002标注、Fold0/seed42、batch1×累积16、每轮67次更新、SGIN非骨干lr1e-5/桥lr8e-5、文本CE系数1及其余损失。完整恢复模型、原两组AdamW所有状态和参数顺序、constant调度、RNG及加载器状态；预检应确认epoch1/step67、1023项AdamW状态，唯一声明配置变化为骨干冻结。
- 已核实父断点保存的原始`warmup_ratio=0.01`，实际`scheduler_warmup_steps=0`、`scheduler_total_steps=67`。新Notebook必须保留原始ratio0.01并恢复实际调度状态，不能因为实际warmup为0步就把ratio改成0而冒充唯一配置变化。首次只读预检因通用模板ratio0触发保护，未启动训练；已据实际父参数修正。
- 所有训练必须在专用Notebook正式单元同步执行、SwanLab在线；产物放`/app/trained_models/description21`，每轮保留指标、逐图评分及反馈诊断，best唯一规则仍为五属性平均QWK＋总分SROCC。`sgin_backbone_freeze_audit.json`核验ResNet参数及缓冲区哈希不变，记录GCN与评分头哈希变化；每步要求骨干梯度张量0、图卷积与原评分头收到梯度。新试验不同时启动13组消融队列。
- 已于2026-12-17 09:12:28（北京时间）通过专用Notebook正式单元13实际启动，运行目录`/app/trained_models/description21/sgin_qwen_qformer_resnet_frozen_full_sgin_aligned_v2_f0_s42_resume_to_e10_20261217_091228_b77deb`，PID31661，execution_mode=notebook，日志train.log；checkpoint目录`checkpoints/grounded_fold0_20261217_091248`。SwanLab在线`https://swanlab.cn/@Wood_in_the_forest/two_pass_collaborative/runs/nvhzby5j`，实际实现提交`976a7c4`。后续先读该目录及active_run.json，不重复启动。
- 启动日志确认completed_epoch1、next_epoch2、target_epoch10、global_step67，恢复1023项AdamW状态、rng_restored=true，唯一option_changes为freeze_sgin_backbone False→True。SGIN可训练参数14043157，ResNet可训练参数0，GCN可训练参数656640，原评分头可训练参数793365。SGIN训练Dropout保留，BN运行统计固定；原SGIN完整起始SHA256仍为`e2fe15ff6c899d5fc4c3d81d7cb03a4900ed9260f5c8f30a0c72392a352b06fc`，ResNet起始SHA256为`1c95071a26ab254507fc164ac0a8bd45cb7e9a3892871a34d54a13084e645600`。
- 此处只记录启动与进入epoch2的证据，不表示新增9轮已完成或已有新验证结果。新的逐轮指标以本次epoch_metrics.json为准；继承的epoch1属于原配方。

## SketchSiam十轮完成核实（2026-12-17 08:32只读查询）

- 2026-12-15起训的SketchSiam分支已正常完成全部epoch1—10，result.json为completed/exit_code0，北京时间2026-12-17 05:48:51结束，SwanLab为finished。
- 按联合指标best为epoch9：平均QWK0.6126370197、总分SROCC0.8659511610、联合1.4785881807、RMSE6.2014861107、Tag F1 0.4956011730。last为epoch10：平均QWK0.5182018567、总分SROCC0.8484057981、联合1.3666076549、RMSE12.3712701797、Tag F1 0.5195303139。不能继续沿用“best为epoch6”的中途记录，也不能把epoch10误认为best。
- 已核实旧专家冻结主线epoch10：QWK0.8004858014、SROCC0.8984567336、联合1.6989425351、RMSE3.9622466564、Tag F1 0.7535811423。两条主线同时存在初始化、学习率和冻结日程差异，不能据此只归因于初始化。

## 消融Notebook准备（2026-12-17；尚未启动）

- 用户要求在现有试验运行期间准备后续消融Notebook，尽量写齐可用变体，每个实验累计最多10轮。此请求授权代码准备，不授权立即启动消融队列，不中断或重复启动当前SketchSiam试验。
- 新入口为`description21/run_ablation_experiments.ipynb`，计划和同步串行执行器为`ablation_experiments.py`；提供13种方案，默认full、去A、去B、去A/B四组，其余为patch关系、评分梯度回传、三个损失项、残差结构替换与三种冻结日程比较。区分模块消融、结构替换和训练策略比较，不能称全部为严格单模块删除。
- 默认公平主线采用完整SGIN专家初始化、SGIN lr1e-5，第1轮SGIN可训练，第2—10轮冻结（不是后续解冻），固定BN统计但保留训练Dropout；每个变体从同一专家独立开始，第2阶段只恢复本变体自己的epoch1完整last并声明冻结分叉，保留模型/AdamW/constant调度/RNG/加载器状态。当前SketchSiam分支则全10轮可训练、lr5e-5，不能混为同一冻结日程或只初始化不同的消融。
- Notebook中明确选择SELECTED与累计EPOCHS（1—10）；默认4组各10轮共40轮。只在用户执行正式训练单元后运行，必须SwanLab在线、Notebook同步、全量验证、每阶段核查资源哈希/划分/可写目录/可用空间，并拒绝与当前或历史根目录内未结束任务并行。任一阶段失败/中断即停止；同名历史序列不静默覆盖、失败不自动从头重跑。
- 新产物仍放`/app/trained_models/description21`，序列汇总在`ablation_suites/<SUITE_NAME>`。保留逐轮指标/逐图预测/日志/best/last，额外导出固定累计目标轮与评分联合best两种表；best唯一规则不变。去掉B仍有图像摘要和分类视觉证据，去掉A/B不是纯SGIN；去掉Tag BCE的分类头没有直接标签监督，须如实解释F1；Tag F1不能当成生成文字质量。

## SketchSiam起训10轮与产物目录（2026-12-15，最新授权）

- 用户明确要求用resnet50_sketch_epoch100.pth开展独立10轮试验，并保留每个epoch的指标。本次使用description21/run_sketchsiam_to_epoch10.ipynb，从epoch1新起训到epoch10，不恢复任何完整SGIN专家或旧best/last，不追加epoch11。
- 用户明确要求今后训练产物放在/app/trained_models；本项目新运行根目录为/app/trained_models/description21。已有/workspace/runs/description21历史实验及其只读查询路径保留，不迁移、不覆盖。每次先核对新目录可写与实际可用空间，逐轮保留指标、逐图预测、日志和完整best/last断点。
- 本次实现选择：仅SSL骨干初始化，图网络及原评分头从构造初始化学习，SGIN全10轮可训练，lr=5e-5（原第一点从骨干起训设置），桥/LoRA lr=8e-5；BN运行统计固定，保留first_point增强。该设置已向用户说明；相较旧专家主线还改变冻结日程和SGIN学习率，不能称为只改变初始化的严格单变量消融。
- 保持Fold0/seed42、原002标注、图片划分、完整A/B桥、原评分与分类损失、lambda_text=1、物理图片batch1和累积16；每轮67次更新，constant调度、warmup=0，最终评分仍由原SGIN头输出。Notebook同步运行，SwanLab在线，best仍按五属性平均QWK＋总分SROCC选择。
- audit_sketchsiam_initialization.py只读检查SSL实际匹配、非骨干状态不被加载覆盖、图网络和评分头来自构造初始化，并核对原Fold0图片名单与CSV哈希。预检随机种子顺序不等同完整Qwen装配时的顺序，不据预检哈希冒称实际新评分头张量完全相同。
- 实际运行状态以/app/trained_models/description21/active_run.json及Notebook为准；先核实状态，不重复启动，不把启动记录等同已完成或已收敛。
- 已于2026-12-15 20:43:45（北京时间）通过专用Notebook第13单元实际启动，运行目录/app/trained_models/description21/sgin_qwen_qformer_sketchsiam_full_train10_full_sgin_aligned_v2_f0_s42_20261215_204345_443809，PID28209，execution_mode=notebook，日志train.log。checkpoint目录checkpoints/grounded_fold0_20261215_204404；SwanLab在线https://swanlab.cn/@Wood_in_the_forest/two_pass_collaborative/runs/gbyb6p9j，实际实现提交6adee28。
- 启动预检通过：SSL SHA256=c7a591ae959a69bf28a5e2aee2169a8f0b85d61837b3d78a071cfd75b83c0d9b，318/320张量加载一致；缺失fc.weight/fc.bias是未参与SGIN前向的ResNet分类器，实际使用的骨干参数无缺失；本文件已为灰度首层，无需本次RGB均值转换。非骨干状态未被加载覆盖，训练／验证名单和CSV哈希与旧主线相同。
- 实际启动日志确认SGIN可训练参数39593917、freeze_sgin=False、lr5e-5／桥8e-5、每轮67次更新、constant调度warmup0，已进入epoch1。此条仅是启动证据，不代表整轮或10轮已完成；后续先查新根目录的active_run.json、result.json与epoch_metrics.json。原始预检和启动协议已复制到运行目录；/workspace/trained_models为/app/trained_models的Jupyter查看快捷链接，并非把产物写回/workspace。

## 第二点定位与描述监督澄清（2026-12-15，用户最新确认）

- 第二点保留SGIN最终评分，新增“缺陷识别与辅助文字描述”。可信缺陷标注为25类逐图有／无标签，没有位置、程度等细节标注；target_text是依据标签生成的训练目标，不能当作逐图专家标准描述。
- Tag classifier (aux.) 对应tag_defect_head，输入融合视觉证据。其F1、Macro F1和AP支撑缺陷识别效果，不直接证明Qwen自由生成文字正确。Qwen描述作为辅助说明，不强制以ROUGE／BERTScore与合成参考文本相似度作为描述质量主证据。
- 用户选择展示时仅保留分类头预测有缺陷的Tag及对应文字；以预测值筛选，不用真实标签。完全重复句可以合并展示，但保留Tag对应关系和未处理原文。全部25类仍参与分类指标计算，不能删除预测负例后丢失漏检。
- 分类筛选、加Tag标题或去重不能保证描述与Tag一致；保留矛盾和泛泛输出的失败案例，不擅自改写成正确解释，也不对无标注的细节作准确性结论。
- epoch10已完成10张随机验证图、250条原始生成，分数逐图回放一致，SGIN哈希不变；目录/workspace/runs/description21/epoch10_cases_20261215。当前原始PDF展示全部Tag；仅预测缺陷的筛选展示是已确定的后处理方案，尚未实现。后续修改展示无需因此重训。两次语义评价因模型下载失败而结束，没有可报告的语义F1结果；用户随后改用上述任务定位，不能冒称语义评价已完成。

## 用户确认的研究目标（2026-12-06）

### 累计10轮续训授权（2026-12-12，最新用户明确说明）

- 用户明确要求继续实验，可多跑几个epoch，例如10轮或更多。本次采用有边界的累计epoch10目标，从已有联合指标最高的“冻结SGIN且保留训练Dropout”分支epoch2完整last连续续训epoch3—10，追加8轮；不同时重跑所有分支，也不自动扩展到epoch11以上。此最新授权覆盖旧的“只追加一轮、不得自动追加训练”范围。
- 专用Notebook为 `description21/run_frozen_sgin_to_epoch10.ipynb`，累计EPOCHS=10，断点 `/workspace/runs/description21/sgin_qwen_qformer_frozen_sgin_full_sgin_aligned_v2_f0_s42_resume_to_e2_20261212_084235_566b78/checkpoints/grounded_fold0_20261212_084255/last`。这是普通续训：freeze_sgin=True、sgin_frozen_eval=False，所有fork选项False，原002标注和lambda_text=1.0保持不变；不从固定eval或文本范围修正分支续接。
- 恢复全部模型、1023项AdamW状态、constant调度、RNG和加载器状态。只延长累计目标，期望completed_epoch=2、next_epoch=3、global_step=134、option_changes={}。SGIN仍全部冻结，SGIN训练Dropout及first_point增强保留，BN运行统计固定；保持原分组、lr、损失、Fold0/seed42及有效batch16，每轮67次更新。不得重置优化器或重新从epoch1起训冒称连续训练。
- Notebook正式单元同步执行、SwanLab在线。每轮保存完整验证指标、逐图评分和反馈诊断，校验SGIN参数及缓冲区哈希不变；best仅按五属性平均QWK＋总分SROCC更新，继承原epoch2的1.7015415183。历史权重和旧Notebook保留；完整结束导出epoch3—10各轮JSON、epochs1_10_metrics.csv和epochs3_10_metrics.csv。继承的epoch1/2不能标为本次新训练结果。
- 延长训练只是测试更多优化步数是否有益，不保证指标上升，也不能据此自动声称图片对应语言语义有效。已知原配方epoch2—4下降，两个最新单轮对照也未改善评分；当前暂不修改架构、损失或数据来混淆时长对照。按以往实测每轮约3小时，追加8轮约一天，最终以实际日志为准。
- 上个三阶段序列已于2026-12-12 19:39全部结束，最后阶段exit_code=0。固定eval分支epoch2平均QWK=0.7999929838、总分SROCC=0.8987657670、联合=1.6987587508、RMSE=3.9245119095、Tag F1=0.6248689453；其SGIN哈希训练前后完全一致。修正文案分支epoch2平均QWK=0.7980379952、总分SROCC=0.8915778562、联合=1.6896158513、RMSE=4.2704834938、Tag F1=0.6667860340；目录 `/workspace/runs/description21/sgin_text_scope_v3_f0_s42_resume_to_e2_20261212_163125_2fdbd2`，SwanLab `https://swanlab.cn/@Wood_in_the_forest/two_pass_collaborative/runs/yspgob30`。两条新分支best均继承原epoch1，但更早的冻结Dropout保留分支best仍是其epoch2，不能把局部分支best等同全局best。
- 本次已于2026-12-12 19:48在专用Notebook正式单元实际启动，运行目录 `/workspace/runs/description21/sgin_qwen_qformer_frozen_sgin_long_full_sgin_aligned_v2_f0_s42_resume_to_e10_20261212_194859_158c0b`，日志train.log，`execution_mode=notebook`，checkpoint目录 `checkpoints/grounded_fold0_20261212_194919`。SwanLab在线实验 `https://swanlab.cn/@Wood_in_the_forest/two_pass_collaborative/runs/jyspjezs`，实现提交 `9f24524`。19:49启动日志确认completed_epoch=2、next_epoch=3、target_epoch=10、global_step=134、恢复1023项AdamW状态、rng_restored=true、option_changes={}、SGIN可训练参数0、Dropout保留、SGIN起始哈希e2fe15ff6c899d5fc4c3d81d7cb03a4900ed9260f5c8f30a0c72392a352b06fc。
- 此条仅是实际启动证据，epoch3—10是否完成必须读取该目录和active_run.json。旧active_control_series.json仍指向已完成的三阶段序列，不能据其completed误判本次长程训练已结束；不得重复启动或声称已提升。

### 监督范围及专家模式对照授权（2026-12-12，最新）

- 用户明确同意由助手继续安排此前诊断计划。本次范围为 `description21/run_supervision_mode_controls.ipynb` 内同步串行的三个阶段：现有冻结SGIN最佳epoch2的只读语言上下文错配诊断；原epoch1分叉、冻结SGIN并固定eval模式的一轮epoch2；同一原epoch1独立分叉、仅改负例描述范围的一轮epoch2。此授权覆盖旧记录的“不得自动追加其他消融”，但不授权更多轮次、权重扫描或直接重写架构。失败或中断即停止后续队列。
- 两个训练阶段都恢复原 `sgin_aligned_v2` epoch1完整last，不从冻结epoch2或文本0.2分支续接；累计EPOCHS=2，lambda_text=1.0。完整AdamW、调度器、随机及加载器状态恢复，保留Fold0/seed42、增强、batch与损失。Notebook同步、SwanLab在线及五属性平均QWK＋总分SROCC选模不变。
- `--freeze-sgin --sgin-frozen-eval --fork-frozen-eval` 相对原epoch1改变冻结策略和SGIN运行模式；相对已有冻结对照只改运行模式。只关闭SGIN内部训练Dropout，框架仍train，图像增强、LoRA及交互模块训练状态保留，固定BN统计，冻结审计继续启用。旧冻结保留Dropout是已记录的控制设定，不能称为已确认程序错误。
- `--fork-text-scope` 只允许CSV路径及经确定性审计的负例target_text变化。原002 SHA256为 `6c816f141f60ff964639a29efb96a58afbe7620e4685787e9c118c06ee5784d1`，新003为 `4b0434e6415cab7af8d4da15e36c7112b09c278869ba316d73dac98ceb288161`。`text_scope_revision.py`仅将19707条负例的否定范围限制到对应Tag；13768条正例、所有分数/标签/图片/列和行顺序不变，保留每Tag20种负例句式。规则修正不是新增专家标注，也不解决模板缺少图片细节的全部问题。原始数据保留，生成文件不提交Git。
- 只读诊断 `--feedback-counterfactuals --eval-checkpoint .../grounded_fold0_20261212_084255/best`：同图语言上下文、固定seed42无自配的跨图错配、逐Tag无标签平均上下文、无反馈。只缓存一次验证上下文，图节点与原SGIN头固定；先核验matched重放一致和SGIN哈希不变。交换的是含视觉提示和SGIN先验的答案前Qwen上下文，不能将结果单独归因于生成文字语义。平均上下文仅为验证诊断，不参与选模或部署。所有结论须等待实际结果。
- 队列状态为 `/workspace/runs/description21/active_control_series.json` 指向的series.json；每阶段独立目录。逐图分数、冻结审计、反事实诊断及对照CSV保留。继承epoch1不是新方案训练结果；不同文本版本的CE或文本重叠指标不能直接作为提升证据。
- 三阶段已于2026-12-12 13:16在新Notebook正式单元实际启动，序列目录 `/workspace/runs/description21/control_series/20261212_131625_8e457d`，实现提交 `57e0267`。服务器30项测试及本地数据审计通过；两个训练分支的只读恢复检查确认完整epoch1/step67、无缺失RNG、唯一声明配置变化。此后先读取series.json，不要重复启动。
- 只读诊断已完成（exit_code=0），目录 `/workspace/runs/description21/sgin_context_counterfactual_f0_s42_20261212_131625_894718/checkpoints/eval_fold0_20261212_131645`；缓存matched重放和SGIN哈希均通过。SwanLab `https://swanlab.cn/@Wood_in_the_forest/two_pass_collaborative/runs/cnp9fh3x` 已完成1076条记录上传。matched/cross-image/mean-language/no-feedback的总分SROCC分别为0.8998715515/0.8998123019/0.8998126137/0.8996672963，平均QWK分别为0.8016699668/0.8016699668/0.8016699668/0.8015287195，RMSE为3.9223726434/3.9207894669/3.9207776056/3.8089457509。跨图与均值干预均未改变268张图片的任一属性整数等级；相对matched总分平均绝对变动仅0.010244/0.007096分。提示当前反馈对图片对应上下文的依赖较弱，不足以证明语言语义起到评分作用，也不能直接等同文字描述无效。仅一个固定错配seed，不能作统计显著性结论。
- 第二阶段已于2026-12-12 13:24进入实际epoch2训练，运行目录 `/workspace/runs/description21/sgin_frozen_eval_f0_s42_resume_to_e2_20261212_132423_ed2ba2`，`execution_mode=notebook`，日志train.log，SwanLab `https://swanlab.cn/@Wood_in_the_forest/two_pass_collaborative/runs/vwnkcpl7`。启动记录确认SGIN可训练参数0、内部Dropout禁用但first_point增强保留、恢复1023项AdamW状态、rng_restored=true、仅freeze_sgin与sgin_frozen_eval变化、SGIN起始哈希仍为e2fe15ff6c899d5fc4c3d81d7cb03a4900ed9260f5c8f30a0c72392a352b06fc。此条仅是实际启动证据，不能冒称本轮已完成或已改善；第三阶段文本范围修正当时仍排队，完成第二阶段后自动独立从原epoch1恢复。

### 冻结SGIN对照授权（2026-12-12，最新用户明确说明）

- 用户已授权继续做保护SGIN评分能力的对照及语言反馈差异诊断。本次先做独立单变量实验：从原配方epoch1的完整last分叉，冻结全部SGIN参数（骨干、图网络、原评分头），只追加一轮epoch2。Qwen LoRA、双向桥、视觉提示及描述/分类模块继续训练，最终分数仍由原SGIN头输出。
- 专用 Notebook 为 `description21/run_frozen_sgin.ipynb`，累计EPOCHS=2，`--freeze-sgin --fork-freeze-sgin`。文本CE保持原配方1.0，不从文本0.2分支续接；其他损失、优化超参数、Fold0/seed42、图片划分、增强和训练Dropout不变，BN统计继续固定。原AdamW分组及其全部状态保留，冻结参数grad=None，因此不会被AdamW或weight decay更新；不能重置交互模块的优化器状态。
- 父断点仍为 `/workspace/runs/description21/sgin_qwen_qformer_full_sgin_aligned_v2_f0_s42_20261206_232148_f6d977/checkpoints/grounded_fold0_20261206_232207/last`；原epoch1 best及所有历史结果保留。继续Notebook同步训练和SwanLab在线，best仍按五属性平均QWK＋总分SROCC选择。
- 每轮记录SGIN参数与缓冲区哈希（`sgin_freeze_audit.json`），变动即报错；step记录冻结标志和SGIN梯度张量数。验证保存逐图原始SGIN/交互后总分、属性及等级，并导出 `feedback_diagnostics_epoch2.json`（反馈修正分布、属性等级变化率、不同图片的答案前Tag上下文平均表征余弦统计）。这些统计不能单独证明语言语义有效或无效。
- Notebook结束后导出 `epoch2_frozen_sgin_metrics.json`、`epoch2_frozen_sgin_comparison.csv`、冻结审计和反馈诊断。对照包括原epoch1、原配方epoch2；继承epoch1不属于冻结训练结果。不自动追加多轮或其他消融。
- 上一次文本0.2分支已正常结束：epoch2平均QWK=0.8017260548、总分SROCC=0.8968727265、联合=1.6985987812、RMSE=3.9920918941，best仍为原epoch1（1.7012072994）。相较原epoch2仅轻微改善属性，未挽回总分；不能把文本权重过大当作已确认主因。
- 冻结SGIN对照已于2026-12-12 08:42在 `run_frozen_sgin.ipynb` 正式训练单元启动。运行目录 `/workspace/runs/description21/sgin_qwen_qformer_frozen_sgin_full_sgin_aligned_v2_f0_s42_resume_to_e2_20261212_084235_566b78`，日志为该目录 `train.log`，`execution_mode=notebook`。SGIN可训练参数=0、恢复1023项优化器状态、rng_restored=true；唯一option_changes为freeze_sgin False→True。SwanLab在线实验 `https://swanlab.cn/@Wood_in_the_forest/two_pass_collaborative/runs/wzj4kiqx`，实现提交 `3bef28d`。启动时SGIN状态SHA256为 `e2fe15ff6c899d5fc4c3d81d7cb03a4900ed9260f5c8f30a0c72392a352b06fc`。此条仅记录启动证据，先读取该目录状态，不要重复启动或冒称本轮已完成/已提升。
- 已于2026-12-12 11:49:58正常完成（exit_code=0），完整67次更新的SGIN梯度张量数均为0，SGIN全部参数及缓冲区训练前后SHA256完全一致；SwanLab日志确认上传15444条记录完成，Notebook对照CSV、完整指标JSON、冻结审计及反馈诊断均已导出。本轮epoch2：平均QWK=0.8016699668、总分SROCC=0.8998715515、联合=1.7015415183、RMSE=3.9223725796、Tag F1=0.6084142395。按唯一联合选模规则，该分支best已更新为epoch2（`checkpoints/grounded_fold0_20261212_084255/best`）；原epoch1独立权重继续保留。联合仅比原epoch1高0.0003342189，RMSE和Tag F1退化，不能宣称全面更优或超过第一点论文联合指标。
- 本轮冻结SGIN不加语言反馈的总分SROCC/RMSE仍为0.8996672963/3.8089456558；反馈后总分修正均为负，平均-1.367262分、标准差0.130042分，属性等级变化率0.0358209；图片间答案前Tag上下文平均表征余弦均值0.967537、标准差0.039770。这些是描述性统计，尚不能证明修正源于相关语言语义。不得自动追加训练或其他消融。

### 文本权重分叉对照授权（2026-12-11，最新用户明确说明）

- 用户已授权立即从 `sgin_aligned_v2` epoch1 的原 `last` 分叉，仅将文本生成 CE 系数从1.0改为0.2，只追加一次 epoch2，与已有原配方 epoch2 比较。此实验不能从 epoch4 接着跑，也不重训 epoch1。
- 专用 Notebook 为 `description21/run_text_loss_02.ipynb`，累计 `EPOCHS=2`，`--lambda-text 0.2 --fork-text-loss`；模型、评分/分类损失、学习率、Fold0/seed42、数据、增强、有效batch16和调度均保持原值。普通续训仍禁止改损失系数，分叉选项也只允许 `lambda_text` 一项变化。
- 父断点为 `/workspace/runs/description21/sgin_qwen_qformer_full_sgin_aligned_v2_f0_s42_20261206_232148_f6d977/checkpoints/grounded_fold0_20261206_232207/last`。已读回确认 epoch=1、global_step=67、完整 RNG 和数据加载器状态均存在；原配方 epoch2 的恢复记录也确认 RNG 完整恢复。新分支同样恢复模型、优化器、调度和随机状态，不能重置优化器冒称单变量对照。
- 继续 Notebook 同步运行、SwanLab 在线及原联合选模规则。原四轮已完整结束、exit_code=0，best仍为epoch1。保留原四轮结果和Notebook，新分支另存；继承的epoch1结果属于文本系数1.0，不能标成0.2训练得到。
- 新分支训练结束自动导出 `epoch2_text02_metrics.json`、`epoch2_text_loss_comparison.csv`、`comparison_sources.json`，对照来源为原配方epoch2的 `epoch_metrics.json`。新增 `loss_text_weighted` 记录加权文本损失，`loss_text` 仍记录原始CE；不以总训练损失数值直接比较两个配方的优劣。
- 已于2026-12-11 23:22（北京时间）在专用Notebook正式单元启动，运行目录 `/workspace/runs/description21/sgin_qwen_qformer_text02_full_sgin_aligned_v2_f0_s42_resume_to_e2_20261211_232239_44ed09`，脚本 `/workspace/description21/train_two_pass.py`，日志为运行目录的 `train.log`，`execution_mode=notebook`。启动记录确认从epoch1/step67恢复1023项优化器状态、rng_restored=true，唯一option_changes为lambda_text 1.0→0.2。SwanLab在线链接 `https://swanlab.cn/@Wood_in_the_forest/two_pass_collaborative/runs/soug1a32`；实现提交为 `b983399`。此条仅是启动证据，后续应先读取该目录状态，不要重复启动，也不能当作该轮已完成或已改善评分。

### 续训授权更新（2026-12-11，最新用户明确说明）

- 用户已明确要求按此前方式在原 Jupyter Notebook 中从新协议 epoch2 的 `last` 续训 epoch3、epoch4，并保留两轮各自指标。此授权更新覆盖下文旧的“仅追加 epoch2”记录；本次累计目标为 `EPOCHS=4`，不追加 epoch5、epoch6。
- 使用 `/workspace/runs/description21/sgin_qwen_qformer_full_sgin_aligned_v2_f0_s42_resume_to_e2_20261207_052852_272298/checkpoints/grounded_fold0_20261207_052911/last`，恢复完整模型、优化器、调度器和随机状态。保持 `sgin_aligned_v2`、Fold0、seed42、模型、损失及全部优化参数不变。
- 保持 Notebook 正式训练单元同步执行和 SwanLab 在线；按五属性平均 QWK＋总分 SROCC 选择 best，继承 epoch1 的历史 best，不能从 epoch1 best 重新开始冒充连续训练。
- 每轮完整指标持续保存在新运行的 `epoch_metrics.json`，逐图评分按 `val_scores_epoch3.jsonl`、`val_scores_epoch4.jsonl` 分开保留；训练单元结束后另外导出 `epoch3_metrics.json`、`epoch4_metrics.json` 和 `epoch3_4_metrics.csv`，便于查看全部指标。
- 2026-12-11 14:40（北京时间）已通过原 Notebook 的正式训练单元实际启动本次续训，运行目录 `/workspace/runs/description21/sgin_qwen_qformer_full_sgin_aligned_v2_f0_s42_resume_to_e4_20261211_144059_ac8f5c`，日志为该目录 `train.log`，`run.json` 的 `execution_mode=notebook`。启动日志确认 completed_epoch=2、next_epoch=3、target_epoch=4、global_step=134、恢复1023项优化器状态、rng_restored=true；SGIN/桥学习率分别1e-5/8e-5。SwanLab 在线实验为 `https://swanlab.cn/@Wood_in_the_forest/two_pass_collaborative/runs/tl01uale`。此条仅记录启动证据，不能当作 epoch3、epoch4 已完成或已有验证结果；后续先读取该目录状态，不要重复启动。

### 学位论文定位更新（2026-12-07，最新用户明确说明）

- 用户当前目标是完成学位论文的第二个研究点，不是期刊投稿。第二点可以围绕“SGIN评分＋Qwen缺陷描述”的联合任务与大小模型协同展开；评分提高仍是优化愿望，但不能把所有评分指标超过第一点当作第二点成立的唯一门槛。
- 当前sgin_aligned_v2第1轮best可保留为候选主模型。应说明第二点与第一点的研究问题差异、方法设计、图文交互，以及新增文字输出的实际用途；不能仅凭存在文字输出就宣称描述可靠或交互提升评分。
- 优先完成真实评分对照、同一checkpoint的代表性文本展示与基本正确性评估，包含成功和失败案例。现有2条生成评估不足以支撑完整描述质量结论，Tag分类F1不能替代生成质量。
- 完整五折、多seed及大量消融属于增强论证的后续选择，不得再次作为“现在能否开始写第二点”的统一硬性前提；报告单折时如实标明Fold0，不冒称五折平均。学位论文定位不意味着可隐瞒退化、编造效果或把现成模块组合自动称为创新。
- 本次只是明确论文定位，不授权新的训练、模型修改或验证集调参。继续保持SGIN最终评分、Qwen缺陷描述、Notebook同步训练和SwanLab在线等已有约束。


本节记录用户明确纠正过的设计意图，适用于 `description21/` 的实现、Notebook、实验和结果解释。后续用户明确修改目标时再更新本文件；不要根据旧 README 或当前代码反过来推断用户需求。

- 大论文第一个研究点是 SGIN 小模型的素描评分。
- 第二个研究点在第一点基础上增加缺陷描述与大小模型交互，评分目标是尽量超过第一点的 SGIN 基线。性能提升是待实验验证的目标，不能预先保证。
- **最佳 epoch 的唯一主选模指标：五个属性平均 QWK + 总分 SROCC，取最大值。** 对当前入口对应 `Val_Avg_Attr_QWK + Val_Image_Total_SROCC`，记录为 `Val_Selection_Score`。五属性包括艺术感染力；QWK 必须使用 SGIN 原累计阈值解码得到的 1..5 整数评分，与第一点口径一致。不能用属性 SROCC 替代第二项，也不能自行改成总分 SROCC 单独最高或 RMSE 最低。最新用户已明确纠正，覆盖旧文档和 skill 中不同的选模描述。
- **SGIN 评分分支负责最终五属性分和总分；Qwen 负责缺陷判断与文字描述。** 用户选择这一分工，是因为小数据条件下大模型直接评分表现不理想。
- 两者需要有实质的交互、融合或信息交流：SGIN 的视觉/图证据与评分先验可以帮助 Qwen 描述，Qwen 的语言语义或缺陷证据可以帮助 SGIN 的评分表征。交互的具体模块仍需结合实现评估，不要把任何候选模块写成用户已经选定的方案。
- 最终评分应能追溯到 SGIN 评分分支。不能悄悄换成“冻结 SGIN 缓存当教师，Qwen 隐藏表征接新的独立评分头”并称其为 SGIN 评分。
- 若保留 Qwen 评分辅助头、蒸馏项或分数残差校准，必须明确其辅助作用，以及是否改变最终分数来源；不能把独立 Qwen 评分或头后分数融合冒充 SGIN 原评分头输出。

## 初始化和公平比较

- `resnet50_sketch_epoch100.pth` 是 SketchSiam 的 ResNet50 骨干预训练权重，不是完整 SGIN 评分模型的训练结果。将文件放上服务器不代表运行入口实际加载了它。
- 第一研究点训练好的完整 SGIN checkpoint 与该骨干权重必须区分。初始化选择需要明确记录，不要默默重置已训练的评分头。
- 用户于 2026-12-06 确认：`/workspace/ckpt/_model_tavar_geye37_nossl_Fold020260308_133317_best_expert.pth` 的来源是先无标注预训练 100 epoch，再在有标注数据上训练 65 epoch，属于完整 SGIN 评分权重。用户决定先沿用它，因此保持 `SGIN_INIT="checkpoint"`，保留已训练评分头。不要再仅根据文件名的 `nossl` 推断未使用预训练。此确认说明训练阶段，不等同已核对原始 Fold/seed/图片切分。
- 用户进一步确认：上述 `20260308_133317_best_expert.pth` 正是第一点 Fold 0、SROCC 约 0.8948 对应的完整权重。不能根据历史预测 CSV 的 6 月文件日期反推用户指定了另一份权重，也不要继续要求另一份“6 月权重”。当前同权重初始化评估与历史预测不同，应排查前向实现、图像实际内容、预处理及数值精度。
- 已核实：本次实际运行 seed=42、fold=0（五折中的第一折），1,071/268 张训练/验证图片；原 SGIN 规则重放与本次保存名单完全相同。第一点五份历史预测也分别匹配 seed42 的全部五折，CSV 哈希一致。历史 0.8841/4.1337 是五折 SROCC/RMSE 平均，第一折为 0.8948278521/3.9527666311；后续不得把五折均值直接当作第一折对照。
- 进一步核查已找到历史日志 `_model_tavar_geye37_Fold020260307_230546_training_log.csv`：第 30 轮为 SROCC=0.8948278521、RMSE=3.9527663759，与论文 Fold0 预测相符；本地汇总脚本在 epoch<=80 内按“属性 QWK + 总分 SROCC”联合选中该轮。第 66 轮总分 SROCC 最高（0.9017036112、RMSE=4.5259662861）。当前指定权重独立 FP32 评估为 0.9017039230/4.5252344355，更接近第 66 轮；文件不含 epoch 元数据，不能把这种对应写成从 checkpoint 直接读出的轮次。用户确认的权重选择继续保留，后续必须分别记录“论文联合筛选结果”和“所用 checkpoint 实测基线”。
- 独立评估已确认：当前权重与第一轮冻结初始化快照的所有张量逐一相同；原研究目录 SGIN 前向与当前拆分前向在抽查的相同 CPU 输入上输出完全一致。当前初始化预测与论文预测的差异不能直接归咎于新增交互模块。此前核查阶段的“先不训练”已被用户最新明确授权更新：在原 Notebook 中从第1轮 last 续训第2轮。
- 比较独立 SGIN 基线和交互模型时，保持图片级 train/val 划分、Fold、seed、评分范围和指标口径一致，核对原教师/基线的训练来源。同一图片的多个 Tag 不得跨 train/val，也不能把 Tag 行数当独立图片数。
- 分别报告 SGIN 基线、交互后 SGIN 和文本/缺陷指标；Qwen 辅助指标不得代替最终评分指标。不得让真实验证分数或参考描述进入推理输入。
- 实际训练验证必须检查最终输出张量来自哪个模块、评分损失是否更新相应评分分支。仅两步训练无报错，不足以证明架构符合用户目标或优于基线。
- 历史第1/2轮均已完成，第2轮联合指标1.659086低于第1轮1.679856，best保留第1轮，last为第2轮。两轮原始文件均保留。完整一轮包含训练、验证和模型保存，不能用两步冒烟时间冒充整轮耗时。
- 用户最新提供根目录 `SGIN/` 第一研究点源码，授权对照修正、推送GitHub并同步服务器。该目录作为原始参考保留，`description21/SGIN_REFERENCE.json` 记录来源、参数及跨平台规范化SHA256；样例数据不提交。原网络与嵌入版仅有前向接口拆分差异，不能声称两者层结构不同。
- 当前Notebook默认独立协议 `sgin_aligned_v2`：物理图片batch1、梯度累积16（有效16，每轮67次更新）、SGIN原水平翻转及亮度/对比度增强、SGIN weight decay=2e-5。SGIN lr=1e-5、桥/LoRA lr=8e-5，原评分损失及双向Q-Former结构保持不变；不能把从SSL起训的原5e-5机械等同于已训练专家的微调最优lr。BatchNorm仍固定运行统计，所以梯度累积不等同物理batch16。参数效果需新实验验证。
- 关于左右用语的已核实纠正：`csv_data/005sketch_stage1_per_defect_train_002.csv` 的273行关键词命中全部来自 `target_text` 同一句“构图比例拿捏得当，画面上下左右的空间分配较为均衡。”，并非273条左侧/右侧缺陷标注。该句左右对称，不能作为禁用水平翻转或必须重映射文本的证据。此前基于字符计数的语义推断错误，不得沿用。用户现已同意恢复原水平翻转，当前使用first_point完整增强；photometric选项保留供旧配置复核。
- 新协议sgin_aligned_v2第1轮已完成（2026-12-07 02:29），五属性平均QWK=0.8015400031、总分SROCC=0.8996672963、联合=1.7012072994、RMSE=3.8055069447；67次优化器更新。用户最新“行听你的，你继续”授权从该轮last续训，只追加epoch2，保持全部超参数；Notebook累计EPOCHS=2，RESUME_CHECKPOINT指向 `/workspace/runs/description21/sgin_qwen_qformer_full_sgin_aligned_v2_f0_s42_20261206_232148_f6d977/checkpoints/grounded_fold0_20261206_232207/last`。必须保持TRAINING_PROTOCOL=sgin_aligned_v2，不能误换legacy_epoch12或旧实验断点；保留第1轮best，新结果独立记录，继续Notebook同步执行和SwanLab在线。

## SwanLab 凭据与日志

- 用户于 2026-12-06 要求：**以后所有训练均使用 SwanLab**，包括两步训练检查。默认在线上传；缺 SDK、认证失败或初始化无法联网时明确报错，不得为了先跑起来自行添加 `--no-swanlab` 或关闭 Notebook 开关。只有用户之后明确要求时才能例外。
- 后台启动后必须告知实际服务器脚本、运行目录、日志和可查看进度的 Notebook；不能把“后台进程启动”当成用户已经在 Notebook 里看见训练。
- 用户进一步要求默认直接在 Jupyter Notebook 的训练单元中同步运行，实时显示进度与日志；单元在训练、验证和保存结束后才返回。不要再次自行切换成不可见的独立后台任务。
- 用户已提供并要求保存 SwanLab API Key。密钥已保存于本机 Windows 凭据管理器的 Generic 条目 `Codex/SwanLab/sketch-score-fusion`，用户名为 `SWANLAB_API_KEY`，已核对读回结果。此处只记录存储位置，不记录密钥值。
- 需要 SwanLab 认证时，通过 Windows 凭据 API 读取该条目，仅向认证子进程的环境或标准输入传递；不写入代码、Notebook、Git、通用记忆或命令行参数，不在输出中显示。pywin32 的字符串凭据读回可能是 UTF-16LE 字节，需按实际类型解码。
- 不要仅因启动 shell 缺少 `SWANLAB_API_KEY` 就再次忽略此安全存储而关闭上传。明确区分“凭据已保存”“认证成功”“指标已上传”，每项都要有实际证据。
- 服务器已于 2026-12-06 使用现有凭据完成 SDK 标准登录（凭据文件位于代码目录之外），专用 Python 为 `/workspace/.venvs/swanlab-tracking/bin/python`，SwanLab 0.10.6，继承原 PyTorch/PPU 环境。Notebook 优先选用该 Python并复用登录；真实两步训练已确认云端上传完成。0.10 的实验链接使用 `Run.url`，不调用旧版 `get_url()`。
- 已经以 `--no-swanlab` 启动的训练不会因保存凭据或修改 Notebook 开关而自动上传；需单独处理可恢复的日志，不能声称完整的未保存 step 分项指标能够补回。

## 当前实现与历史偏差

本轮用户进一步要求按论文及作者 GitHub 完整代码改造，不接受把原方法缩成简化 attention/MLP 后冒称复现。当前默认已升级为 `sgin_qwen_qformer_v2`，使用 `third_party/lavis_qformer/Qformer.py` 的完整作者 BertModel/Encoder/Layer 构建两向查询桥；来源、许可证和 SHA256 见该目录 `UPSTREAM.json`。唯一原文件适配是 Transformers 工具函数导入位置，测试逆向核对原源码哈希。

SGIN→Qwen：Tag 条件查询读取 49 Patch、6 图节点和预测属性先验，形成 soft prefix。Qwen→SGIN：原 SGIN 六图节点查询同图全部 Tag 的答案前上下文，零初始化、有界投影在原评分头之前反馈。默认 12 层、cross-attention 每 2 层、hidden256/heads8 是本任务配置；不声称加载 BLIP-2 预训练桥或完整复现其两阶段预训练。旧投影桥仅为 `--interaction-mode residual` 对照。

当前评分主目标对齐第一点原函数：平滑 0.05 的五属性序数 BCE 求和 + 0.02×总分 MSE；新增无反馈辅助损失和图残差正则是第二点自己的适配。原目标数值及梯度有对照测试。当前设计和文献边界以 `description21/RESEARCH_DESIGN.md` 为准，旧 `RESEARCH_NOTES.md` 已标为历史。

论文对比仍需核对原始权重的训练切分。用户已确认当前完整 checkpoint 的“无标注100 epoch→有标注65 epoch”训练来源；Fold 名称和文件哈希检查不等同原始 Fold/seed/图片列表已一致。Notebook `EXPERIMENT_PRESET` 提供受控交互对照，每轮导出逐图评分记录；最终评分仍严格由原 SGIN 头输出。

提交 `ba98472` 的历史 Notebook `description21/run_experiments.ipynb` 默认运行：

`train_two_pass.py` → `train_two_pass_grounded.py` → `GroundedTwoPassCollaborativeFramework`。

该历史路径将 Qwen 的答案前上下文隐藏表征聚合后送入 `score_head` / `total_score_head`，SGIN 提供离线证据和蒸馏目标。这不是用户要求的最终 SGIN 评分路径。2026-12-06 早先约 74 秒的真实 7B 两步测试只证明该旧路径可运行。

第一轮修正版本 `sgin_qwen_interaction_v1` 将评分交回实时 SGIN，但采用集合聚合加投影反馈。当前 Q-Former 版本替换了两向桥，该 v1 描述仅供历史追溯。原 SGIN `attr_heads` / `total_head`、图片级损失、detached 微批次视觉证据、replay 和固定 BatchNorm 统计的训练原则继续保持。

最终 SGIN 原生评分头使用 FP32，即使 Qwen 和聚合路径开启 BF16 autocast。约 80 分处的 BF16 间隔为 0.5，不能让评分混合精度造成这种量化。

Notebook 默认恢复服务器已有的完整 Fold 0 SGIN checkpoint，保留已训练评分头；`SGIN_INIT = "sketchsiam"` 才使用 `resnet50_sketch_epoch100.pth` 初始化骨干并从头训练其余部分。初始化模型另存冻结快照用于相同验证图片的分数对照。该 checkpoint 的原始训练切分仍须核对；两步测试不能证明评分优于第一研究点。

旧路径必须显式 `--scoring-model qwen_legacy` 启用。新 checkpoint 有不同架构标识，不允许把旧 Qwen 评分头直接混入当前 SGIN 最终评分模型。

仓库另有 `train_fusion.py` / `fusion_framework.py`，包含在线 SGIN、SGIN→Qwen 软提示及语言→分数残差路由，方向更接近用户目标，但默认 `pred_total` 仍为路由校准后的分数，并含 Qwen 评分辅助头。必须核对输出归属和训练协议，不能未经审查直接认定它完全符合要求。

修正实现后，同步更新本节、README、Notebook 和真实运行验证证据，区分“目标设计”“当前实现”“已验证结果”。服务器实际运行目录是 `/workspace/description21`；仅更新 Git 克隆目录 `/workspace/sketch-score-fusion` 不会更新前者。
