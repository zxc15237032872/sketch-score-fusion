# 第二研究点实现核查与验证记录

日期：2026-12-06。被测代码提交：`99293f44f61ebac29b97555778ac929100de53e2`。方法与来源解释见 [RESEARCH_DESIGN.md](RESEARCH_DESIGN.md)。

## 已满足的实现要求

| 检查项 | 证据 |
|---|---|
| 1. 最终分数归属 SGIN | 运行时逐次核对原 `attr_heads` / `total_head` 输出，与最终分数一致，共 3 次检查 |
| 2. Qwen 负责文字、视觉编码器冻结 | 当前正式入口 LoRA 配置与冻结代码；真实 7B 文字损失、生成通过 |
| 3. SGIN 实时训练 | 原图经过骨干和属性图，实际骨干/评分头梯度非零，训练后评分头参数改变 |
| 4. 复用作者完整查询模块 | 两向都运行 LAVIS 完整 BertModel/Encoder/Layer，真实测试各 12 层 |
| 5. 许可证与版本可追溯 | BSD 许可证、固定 commit、上游/本地 SHA256；逆向导入适配后核对原文件哈希通过 |
| 6. 原评分目标对齐 | 从第一点源码提取累计阈值损失，当前主目标值与梯度一致 |
| 7. 五属性与四描述维度匹配 | SGIN 保留艺术感染力头，无新增对应缺陷 Tag |
| 8. 图片级评分监督 | 同图 Tag 集中处理，全局评分每图一次 |
| 9. 切分协议不变 | 本地实际 CSV 检查：1,071 训练图/268 验证图，26,775/6,700 Tag 行 |
| 10. 答案隔离 | 修改/移除参考答案不改变评分上下文与最终评分；真实 Qwen 小模型接口测试通过 |
| 11. Tag 排列与图间隔离 | 可变 Tag 数 attention mask、同图排列不变性和跨图扰动隔离测试通过 |
| 12. 微批次梯度重放 | 两向查询桥与 SGIN 的真实训练循环通过；启用 dropout 时核对重放表征 |
| 13. 总分精度 | 混合精度下原生评分头仍 FP32，80.12345 分精度回归测试及真实设备检查通过 |
| 14. checkpoint 完整性 | 小型真实 Qwen/LoRA + SGIN + 双向查询桥完整保存/恢复状态与配置检查通过 |
| 15. 远程依赖与路径 | 无新权重下载，复用已有依赖；Linux/PPU 上运行实际权重，路径可由 CLI/Notebook 配置 |
| 16. 可复核的验证输出 | 初始化/当前无反馈/最终分数使用同图对照；离散属性指标和逐图评分记录已实现并测试 |
| 17. 真实模型链路 | 完成两步 7B 训练、验证与生成；SGIN、两向查询桥、Qwen LoRA 均有非零梯度 |

## 未满足的实现要求

本次列出的 17 项实现核查没有发现未满足项。检查范围不等同完整论文实验，也不包含全部可能的训练配置或所有硬件。

## 仍存在的实验风险与未完成结论

1. 来源补充：用户于 2026-12-06 已确认现有完整 SGIN checkpoint 经无标注预训练 100 epoch，再有标注训练 65 epoch，并决定先沿用。训练阶段来源疑问据此更新；原始 Fold/seed/图片切分仍须与当前实验核对，文件名和哈希不独自证明切分一致。
2. 尚未完成五折训练、完整文本评估、专家盲评及统计分析。因此不能从两步结果判断超过第一点、证明定位正确或认定论文创新已成立。当前查询桥随机初始化，也未复现 BLIP-2 的大规模两阶段预训练。

## 统计与测试范围

- 实现核查：17 项，满足 17，未满足 0，通过率 100%；这个比例仅指上表，不是论文完成度或性能保证。
- 本地：29 项测试通过，包含完整作者源码校验、原损失梯度比对、小型真实 Qwen/LoRA 的保存恢复。
- 实际数据：CSV/Fold 检查通过，没有修改标注文件。
- 服务器：Qwen2.5-VL-7B + 已有完整 SGIN 权重，2 个训练 step，验证 1 张图/25 Tag，生成 2 条文本；总耗时约 69.9 秒。样本数过少，不作为性能基准。
- 实际设备：PPU-ZW810E，服务器既有 PyTorch `2.9.0+ali`、Transformers `4.57.6+ali` 环境。无新增第三方模型权重下载。
- 测试使用独立目录 `/workspace/.codex-verification/description21-qformer-20261206_110057_fe415333`；源码包 SHA256 为 `e75663f54965726779afe20a5b238e5c49c155677208436ad8c629e098305581`，65 个源码文件核对通过。
- 日志和状态目录：`/workspace/runs/description21/qformer_review_checks/20261206_110057_fe415333`，`status.json` 为 `complete/verified`，`score_path_checks.json` 为 `passed`。
- 本次未保存服务器正式模型权重，未启用 SwanLab 云端日志，没有启动完整训练。

## 同步与正式实验

将完整 `description21/` 上传或同步到服务器，包括 `third_party/lavis_qformer/`、`third_party/set_transformer/` 和两个许可证目录。服务器原有数据与权重路径见 Notebook。已运行进程不会热更新，实验必须从更新后的入口启动。

新架构标识为 `sgin_qwen_qformer_v2`，拒绝旧架构自定义头。先执行 Notebook 两步测试，再按同一 Fold/seed/初始化/预算运行预设对照。论文完整文本评估使用最佳 checkpoint 的 `--gen-eval-batches -1`，不能把训练期间有限生成的 ROUGE-L 当作全验证集结果。

## Notebook 与 SwanLab 运行方式补充（2026-12-06）

正式训练默认在 Notebook 单元同步运行并实时输出，支持中断停止、重复启动拦截、日志与退出状态落盘。所有训练（含两步检查）默认在线 SwanLab；安装或认证失败时不能自行关闭。SDK 初始化使用 online 和 on_online_error=raise，完整标量先写入本地 journal。

本地 14 项启动器/日志恢复测试和原有 29 项模型测试全部通过（共 43 项）。服务器 SwanLab 0.10.6 登录已验证，专用 Python 继承原 PPU 训练依赖。

服务器已直接在 Jupyter 页面执行 Notebook 初始化、配置、环境/数据检查和登录，然后在第 5 节完成真实 7B 的 2 个训练 step、1 个验证 batch 与有限生成。2026-12-06 16:08:34 正常结束，Notebook 显示 `completed`，SwanLab 明确确认 `Upload complete: 358 records`。本次使用 0.10 的 `Run.url` 属性，修正提交为 `9764249`。结果目录：`/workspace/runs/description21/smoke_checks/sgin_qwen_qformer_full_f0_s42_smoke_20261206_160737_f0dc8b`。云端实验：[Notebook 两步检查](https://swanlab.cn/@Wood_in_the_forest/two_pass_collaborative/runs/vstxxh4b)。未保存模型，也未重新启动完整 1 epoch；小规模指标仅用于运行验证。
