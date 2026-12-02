---
name: "smoke-test"
description: "Smoke test orchestrator for the sketch scoring project. Defines pre-flight checks, cache validation, and pass/fail criteria. Invoke when preparing to run smoke tests or diagnosing training pipeline issues."
---

# 冒烟测试规范 Skill

冒烟测试在远程服务器执行，验证完整训练链路的正确性，不保存正式 checkpoint。通过后方可启动正式训练。

## 一、前置条件（必须全部满足）

- [ ] 远程服务器上已放置正确的代码文件（`description21/` 目录）
- [ ] `PROJECT_DIR` 环境变量已设置（如 `/root/description21`）
- [ ] CSV 文件存在且格式正确（`_002.csv`，单缺陷格式）
- [ ] 图片目录可访问
- [ ] Vision cache 已预提取（推荐先用 cache 测试）

## 二、环境变量设置模板

```bash
export PROJECT_DIR=/root/description21
export IMAGE_DIR=/workspace/data/unpack_5be0a/alter_sketch1
export CSV_PATH=/workspace/data/csv_data/005sketch_stage1_per_defect_train_002.csv
export MODEL_DIR=/app/model_cache/pretrained/Qwen2.5-VL-7B-Instruct
export CACHE_PATH=/workspace/cache/vision_features.pt
```

## 三、两种冒烟路径

### 路径 A：带 Vision Cache（推荐，完整链路）

```bash
cd "$PROJECT_DIR"
python smoke_test.py \
    --vision-cache "$CACHE_PATH" \
    --steps 3 \
    --eval-batches 4 \
    --gen-batches 1
```

### 路径 B：无 Cache（快速验证非 cache 路径）

```bash
cd "$PROJECT_DIR"
python smoke_test.py \
    --steps 1 \
    --eval-batches 1 \
    --skip-gen
```

## 四、冒烟检查项（共 13 项）

脚本会自动检查以下内容：

| 编号 | 检查项 | 说明 |
|------|--------|------|
| 1 | Dataset collate 返回值 | 13 个字段全部正确返回（含 image_name、语言 token/mask） |
| 2 | Vision cache 完整性 | 图片名、embedding 形状、grid_thw 一致 |
| 3 | `<|image_pad|>` 展开 | 占位符数量与 merger patch token 数严格一致 |
| 4 | MIL 单尺度兼容 | 权重形状对齐、conv 可正常 forward |
| 5 | Language query 梯度 | 3584→256 投影层参数可被梯度更新 |
| 6 | Tag 条件化热图 | 形状 [B, 1, 16, 16]，非塌缩（熵 > 0） |
| 7 | MIL logits 形状 | pool_logit 输出正确 |
| 8 | 训练反向传播 | loss.backward() 不报错、梯度非 None |
| 9 | Val 跨 batch 聚合 | 指标计算正确，无 NaN/Inf |
| 10 | 生成评分位置 | 只取 assistant header 后、答案 token 之前的位置 |
| 11 | 预测明细落盘 | CSV/JSONL 格式正确 |
| 12 | Custom heads 可序列化 | state_dict 可 torch.save |
| 13 | 无泄露 | 评分头不读取训练目标文本 |

## 五、通过/失败判定

- **通过**: 13 项全部 PASS，脚本打印 "SMOKE TEST PASSED"，总耗时 < 1 分钟（cache 路径）
- **失败**: 任一项 FAIL，脚本打印 "SMOKE TEST FAILED"，**禁止启动正式训练**

## 六、冒烟后正式训练

```bash
cd "$PROJECT_DIR"
python train_stage1.py --vision-cache "$CACHE_PATH"
```

## 七、快速调参命令（跳过耗时评估）

```bash
python train_stage1.py \
    --vision-cache "$CACHE_PATH" \
    --skip-train-eval \
    --gen-eval-batches 0 \
    --dump-gen-batches 0
```

只改 batch 尺寸、fold 或 lr 等参数时用此命令快速验证，不改变训练梯度和 Val 评分。

## 八、GitHub 同步工作流注意事项

```
本地写代码 → git add + git commit → git push → 远程 git pull → 跑冒烟
```

**每次 git pull 到远程后，必须知道：**

| 场景 | 影响 | 处理 |
|------|------|------|
| 远程有正在跑的训练进程 | ❌ 进程用的是旧代码，不会热更新 | kill 旧进程，等冒烟过了再启动新的 |
| 改了 `extract_vision_features.py` | ⚠️ 旧 vision cache 可能不兼容 | 重新在远程跑一次 cache 提取 |
| 改了 CSV 路径 / 数据切分 | ⚠️ 远程 CSV 可能还是旧版 | 确认远程 CSV 是 `_002.csv` |
| 只改了参数默认值 | ✅ 无影响，python 重启就生效 | 直接跑冒烟 |
| 改了 `requirements.txt` | ⚠️ 远程可能缺依赖 | 在远程 `pip install -r requirements.txt` |
| 远程 git pull 报冲突 | ❌ 远程改了本地没同步 | 手动合并或强制覆盖 |

**推荐的远程同步后标准操作：**

```bash
cd "$PROJECT_DIR"
git pull origin main          # 或你的分支名
python smoke_test.py \
    --vision-cache "$CACHE_PATH" \
    --steps 3 --eval-batches 4 --gen-batches 1
# 冒烟通过后再启动正式训练
```