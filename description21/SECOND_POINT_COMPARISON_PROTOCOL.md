# 第二研究点：补充外部缺陷识别对照与Full epoch5案例

用户已提供第一点小论文并明确授权：核对还缺哪些实验，编写代码并运行必要对照。固定Full架构、损失、冻结日程及epoch5主结果，不重跑已完成五组消融，不追加调参。

第一点已有DB-CNN、HyperIQA、TAVAR、ELTA、AANSPS、SPAAN六类评分方法的五折均值±标准差。可作为已有评分研究结果，但当前Full只有Fold0；不能直接混排。优先寻找原始同折日志/预测，缺失时保留缺项，不能从均值反推出Fold0。其余折必须使用相同折的SGIN专家；不能用Fold0专家初始化其他折，造成监督泄漏。

本批只新增两个串行阶段：

1. 固定Full联合epoch5，随机种子42从验证集抽10图，每图全部25项Tag，生成250条原始辅助描述、评分和缺陷概率；核对原验证预测重放、无标签输入及模型冻结，供论文定性展示，不以模板文字重合度宣称文本质量。
2. 独立Qwen2.5-VL-7B-Instruct原生图像缺陷识别：先完整零样本验证268图/6700Tag，再只训练语言LoRA五轮，每轮完整验证和独立保存。使用原生视觉编码器和LM输出头，不接SGIN或A/B桥；Yes/No单token词表差值提供二值缺陷logit，不解析自由描述。

原生Qwen对照使用官方Transformers类、本地相同Qwen权重、PEFT LoRA；不替换为简化的自建视觉模型。记录参考：
- https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct
- https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/qwen2_5_vl
- https://huggingface.co/docs/peft/v0.16.0/en/package_reference/lora

数据、图像级Fold0/seed42及缓存摘要的哈希严格对齐Full。输入只有224×224灰度后转RGB的原生图像、同一份仅源自图像的Pass1摘要及Tag问题；不含真实评分、二值标签或目标描述。训练复用first_point几何/亮度增强，验证无增强。固定阈值0.5、不调提示或阈值。训练标签先验作为廉价参照，只从1071张训练图估计，亦在相同验证集评估。

LoRA r64/alpha128/dropout0.05，只含语言q/k/v/o；冻结视觉编码器及原始大模型参数。lr8e-5、WD0.01、constant/warmup0、每图25Tag均值、Tag微批4、图片累积16、每轮67次优化、梯度裁剪1。类别权重沿用Full的训练集平滑统计函数。只训练5轮，不追加第6轮；零样本epoch0不算训练。

这是新增缺陷单任务外部基线，不输出总分或五属性分。评分指标留空，不伪造SGIN分数。主对比预先固定Qwen第5轮，另列epoch0零样本和全部1—5轮；不按验证F1挑轮。Full仍按平均QWK＋总分SROCC选择epoch5，不改任何既有选模。F1/AP评价二值缺陷，不是描述质量。

入口`run_second_point_comparisons.ipynb`。推送GitHub、服务器pull后建立独立快照，通过Notebook正式单元同步执行，SwanLab在线。所有产物在/app/trained_models/description21；完整实验结束后自动追加不可变总账，分类单任务在汇总中单列。历史总账不得改写。任何阶段失败/中断、资源不足或插入其他训练均停止后续，不自动重跑。

2027-01-01案例初始化兼容修复：首次队列在加载旧Full断点时因缺少后来新增的`visual_ablation`字段停止，尚未推理任何图像或执行训练。修复仅补齐缺失声明的历史默认值None，保存的桥开关、结构和权重不变；严格加载检查保留。原失败队列及日志不改写。专用修复入口`run_second_point_comparisons_case_compat_v2.ipynb`显式传入该失败运行，核对确切错误、0图/0Tag且Qwen未启动后，在独立`qwen_native_and_full5_case_compat_v2_20270101`目录执行一次；其他错误或已完成部分案例不允许套用此修复。重新执行前须通过真实Full epoch5加载及评分重放检查，不把检查当作完成案例或训练。该队列仍不具备自动重试或忽略失败推进下一组的机制。
