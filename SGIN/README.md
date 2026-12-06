# SGIN: 面向素描肖像的多属性审美质量评估

本仓库提供了 **Star-shaped Graph Interaction Network (SGIN)** 的官方 PyTorch 实现，用于素描肖像的多属性审美质量评估。SGIN 可以同时输出整体审美分数以及多个具体属性（艺术感染力、构图、细节与质感、明暗、结构）的评分。

本仓库包含了完整的 SGIN 框架实现，包括素描领域自监督预训练（SketchSiam）和基于动态属性图的多属性 GCN 推理。

为保持匿名性，作者和机构信息已全部隐去。

## 功能特性
- **SGIN 架构**：提出了一种基于动态属性图和图卷积网络（GCN）的新框架，用于建模全局审美与局部属性之间的关系。
- **素描领域自监督预训练**：集成了基于 SimSiam 的自监督学习，专门针对素描域在无标签数据上进行预训练，使网络学到鲁棒的风格感知结构表示和几何不变性，这些对素描评估至关重要。
- **序数回归**：采用累积链接损失（cumulative link loss）实现稳定的 1-5 分属性评分。
- **综合评估**：自动计算 SROCC、PLCC、QWK、Kendall、ACC、MSE 等指标，并集成 SwanLab 进行实验跟踪和可视化。

## 环境配置

需要 Python 3.9+。环境针对 AutoDL 和 PyTorch 2.5.1 优化。

```bash
pip install -r requirements.txt
```

### SwanLab 配置（实验跟踪）
本项目集成了 [SwanLab](https://swanlab.cn/) 用于在线实验跟踪和可视化。运行训练脚本前需要先注册账号并通过 CLI 登录，以将日志同步到云端：

```bash
swanlab login
```
*按照屏幕提示输入 SwanLab 控制台的 API Key。*

## 数据准备

**注意**：为保持双盲评审期间的匿名性，本仓库仅提供了一小部分示例数据（100 张无标签素描 + 100 张有标签素描）来验证代码可运行性。完整数据集将在论文录用后发布。

需要准备两组数据：
1. **无标签素描数据（用于 SSL 预训练）**：放在 `./dataset_100/unlabeled_sketches/`。
2. **有标签素描数据（用于监督训练）**：
   - 图片目录：`./dataset_100/alter_sketch/`
   - 标注 CSV：`./dataset_100/all.csv`（必须包含列：`image_name`、`overall_score` 以及各属性分数列）。

## 使用方法

### 0. 下载预训练权重（可选）

可以从下方匿名仓库下载 **SketchSiam** 预训练的 backbone 权重，避免从零开始训练：
- **[下载 SketchSiam 预训练权重](https://huggingface.co/sketch-ss/SketchSiam/resolve/main/resnet50_sketch_epoch100.pth)**
*（注：链接为双盲评审提供）*

下载后将 `resnet50_sketch_epoch100.pth` 放在 `./checkpoints/ssl_pretrain/` 目录下。也可以直接用 `wget` 下载：
```bash
mkdir -p ./checkpoints/ssl_pretrain/
wget -P ./checkpoints/ssl_pretrain/ https://huggingface.co/sketch-ss/SketchSiam/resolve/main/resnet50_sketch_epoch100.pth
```

### 1. SketchSiam 自监督预训练

在无标签素描图像上训练 ResNet50 backbone，学习几何和风格不变性。

```bash
python train_ssl.py
```
- 训练产生的 checkpoint 将保存在 `./checkpoints/ssl_pretrain/` 下。

### 2. 多属性监督训练

使用分层 K 折交叉验证训练完整的 SGIN 模型。脚本会自动加载找到的 SSL 预训练权重。

```bash
# 运行指定折（0-4）
python train_eval.py --fold 0

# 顺序运行全部 5 折
python train_eval.py --run_all
```

指标、日志和 checkpoint 将保存在 `./logs/model_evaluation/` 和 `./checkpoints/model_evaluation/` 目录下。

## 项目结构
- `dataloaders/`：监督训练（`data_processor.py`）和 SSL 预训练（`data_processor_ssl3.py`）的数据处理脚本。
- `models/`：SGIN 主体（`sgin_network.py`）、SSL ResNet50 backbone（`model_resnet50_ssl.py`）和 SimSiam 框架（`resnet_ssl_model.py`）的实现。
- `tools/`：回归指标计算（`metrics_tool.py`）和可视化工具脚本。
- `train_ssl.py`：素描域自监督预训练脚本。
- `train_eval.py`：下游多属性评分预测与评估脚本。