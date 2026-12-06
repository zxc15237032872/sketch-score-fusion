# description21 项目长期约束

## 用户确认的研究目标（2026-12-06）

本节记录用户明确纠正过的设计意图，适用于 `description21/` 的实现、Notebook、实验和结果解释。后续用户明确修改目标时再更新本文件；不要根据旧 README 或当前代码反过来推断用户需求。

- 大论文第一个研究点是 SGIN 小模型的素描评分。
- 第二个研究点在第一点基础上增加缺陷描述与大小模型交互，评分目标是尽量超过第一点的 SGIN 基线。性能提升是待实验验证的目标，不能预先保证。
- **SGIN 评分分支负责最终五属性分和总分；Qwen 负责缺陷判断与文字描述。** 用户选择这一分工，是因为小数据条件下大模型直接评分表现不理想。
- 两者需要有实质的交互、融合或信息交流：SGIN 的视觉/图证据与评分先验可以帮助 Qwen 描述，Qwen 的语言语义或缺陷证据可以帮助 SGIN 的评分表征。交互的具体模块仍需结合实现评估，不要把任何候选模块写成用户已经选定的方案。
- 最终评分应能追溯到 SGIN 评分分支。不能悄悄换成“冻结 SGIN 缓存当教师，Qwen 隐藏表征接新的独立评分头”并称其为 SGIN 评分。
- 若保留 Qwen 评分辅助头、蒸馏项或分数残差校准，必须明确其辅助作用，以及是否改变最终分数来源；不能把独立 Qwen 评分或头后分数融合冒充 SGIN 原评分头输出。

## 初始化和公平比较

- `resnet50_sketch_epoch100.pth` 是 SketchSiam 的 ResNet50 骨干预训练权重，不是完整 SGIN 评分模型的训练结果。将文件放上服务器不代表运行入口实际加载了它。
- 第一研究点训练好的完整 SGIN checkpoint 与该骨干权重必须区分。初始化选择需要明确记录，不要默默重置已训练的评分头。
- 比较独立 SGIN 基线和交互模型时，保持图片级 train/val 划分、Fold、seed、评分范围和指标口径一致，核对原教师/基线的训练来源。同一图片的多个 Tag 不得跨 train/val，也不能把 Tag 行数当独立图片数。
- 分别报告 SGIN 基线、交互后 SGIN 和文本/缺陷指标；Qwen 辅助指标不得代替最终评分指标。不得让真实验证分数或参考描述进入推理输入。
- 实际训练验证必须检查最终输出张量来自哪个模块、评分损失是否更新相应评分分支。仅两步训练无报错，不足以证明架构符合用户目标或优于基线。

## 当前实现与历史偏差

提交 `ba98472` 的历史 Notebook `description21/run_experiments.ipynb` 默认运行：

`train_two_pass.py` → `train_two_pass_grounded.py` → `GroundedTwoPassCollaborativeFramework`。

该历史路径将 Qwen 的答案前上下文隐藏表征聚合后送入 `score_head` / `total_score_head`，SGIN 提供离线证据和蒸馏目标。这不是用户要求的最终 SGIN 评分路径。2026-12-06 早先约 74 秒的真实 7B 两步测试只证明该旧路径可运行。

修正后的默认入口仍为 `train_two_pass.py`，但默认 `--scoring-model sgin` 组装 `sgin_qwen_framework.py` 的 `SGINQwenCollaborativeFramework`（架构标识 `sgin_qwen_interaction_v1`）。SGIN 实时读取原图、计算骨干和图节点；Qwen 负责文字；集合聚合后的语言证据通过有界、零初始化反馈修改 SGIN 图节点；最后调用原 SGIN `attr_heads` 和 `total_head`。图片级评分损失更新实时 SGIN，微批次文本使用 detached 视觉证据、评分语言梯度通过 replay 回传。SGIN BatchNorm 使用固定统计量，以支持图片 batch=1。

最终 SGIN 原生评分头使用 FP32，即使 Qwen 和聚合路径开启 BF16 autocast。约 80 分处的 BF16 间隔为 0.5，不能让评分混合精度造成这种量化。

Notebook 默认恢复服务器已有的完整 Fold 0 SGIN checkpoint，保留已训练评分头；`SGIN_INIT = "sketchsiam"` 才使用 `resnet50_sketch_epoch100.pth` 初始化骨干并从头训练其余部分。初始化模型另存冻结快照用于相同验证图片的分数对照。该 checkpoint 的原始训练切分仍须核对；两步测试不能证明评分优于第一研究点。

旧路径必须显式 `--scoring-model qwen_legacy` 启用。新 checkpoint 有不同架构标识，不允许把旧 Qwen 评分头直接混入当前 SGIN 最终评分模型。

仓库另有 `train_fusion.py` / `fusion_framework.py`，包含在线 SGIN、SGIN→Qwen 软提示及语言→分数残差路由，方向更接近用户目标，但默认 `pred_total` 仍为路由校准后的分数，并含 Qwen 评分辅助头。必须核对输出归属和训练协议，不能未经审查直接认定它完全符合要求。

修正实现后，同步更新本节、README、Notebook 和真实运行验证证据，区分“目标设计”“当前实现”“已验证结果”。服务器实际运行目录是 `/workspace/description21`；仅更新 Git 克隆目录 `/workspace/sketch-score-fusion` 不会更新前者。
