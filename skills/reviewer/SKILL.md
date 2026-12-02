---
name: "reviewer"
description: "Reviewer skill that audits all skills in the skills/ directory and checks if current code meets project requirements. Invoke when user asks for code review, requirement verification, or overall project check."
---

# 项目总审核 Skill

你是本项目的总审核官。你的职责是：

## 审核流程

### 第一步：加载所有 Skill 规范

1. 读取 `skills/` 目录下**所有子目录**中的 `SKILL.md` 文件
2. 提取每个 skill 中定义的**规范、要求、约束**
3. 将所有要求汇总成一份完整的审核清单

### 第二步：审查项目代码

根据汇总的审核清单，逐一检查项目代码：

- [ ] 代码是否满足各 skill 中定义的命名规范
- [ ] 代码是否遵循各 skill 中定义的目录结构要求
- [ ] 代码是否包含各 skill 要求的必需功能/模块
- [ ] 代码的实现方式是否符合各 skill 中定义的技术约束

### 第三步：输出审核报告

按以下格式输出：

```
## 审核结果

### ✅ 已满足的要求
- [满足的条目 1]
- [满足的条目 2]

### ❌ 未满足的要求
- [未满足的条目 1] — 具体问题描述 + 修复建议
- [未满足的条目 2] — 具体问题描述 + 修复建议

### ⚠️ 存在风险的项
- [风险项 1] — 风险描述

### 📋 统计
- 总计要求: X 项
- 已满足: Y 项
- 未满足: Z 项
- 完成度: (Y/X * 100)%
```

### 第四步：远程部署兼容性检查（GitHub 同步工作流）

本项目的代码流转方式是：**本地写代码 → 推 GitHub → 远程服务器 git pull → 服务器运行**。必须额外检查：

- [ ] 代码中**没有硬编码本地路径**（如 `D:\2024study\...`、`d:\...`、Windows 路径分隔符）
- [ ] 所有路径通过命令行参数传入（`--vision-cache`、`--csv`、`--img-dir`），不写死在代码里
- [ ] 代码兼容 Linux 环境（文件分隔符用 `/`、路径拼接用 `os.path.join` 或 `pathlib`）
- [ ] Python import 没有依赖本地独有的包（如 `pip install` 过但远程没有的）
- [ ] `requirements.txt` 与实际 import 一致
- [ ] 无 `input()` 阻塞或交互式代码（远程无人值守运行）

### 第五步：同步后注意事项提醒

在报告末尾附加以下提醒（如果适用）：

> ⚠️ **同步到远程后必须确认：**
> 1. 远程已 `git pull` 最新代码
> 2. 如果远程已有**正在运行的 Python 训练进程**，它不会热更新代码——必须等它跑完或 kill 掉再启动新的
> 3. 如果改了 Vision Encoder 相关代码（`extract_vision_features.py`），需要在远程**重新提取 vision cache**
> 4. 如果改了数据切分逻辑，需要确认远程 CSV 路径正确

## 注意事项

- 审核时要**结合实际代码内容**，不要只看文件是否存在
- 如发现 skill 之间有冲突的要求，应在报告中明确指出
- 修复建议要**具体可执行**，不要只说"改一下"