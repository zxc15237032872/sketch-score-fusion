"""
SGIN 最终评分 + Qwen 缺陷描述的正式训练入口。

原始 Tag 行级重复评分实现已保留在 train_two_pass_baseline.py，便于论文消融；
默认实时运行 SGIN，语言证据在原 SGIN 评分头之前融合。
历史 Qwen 隐藏表征评分路径仅在显式 --scoring-model qwen_legacy 时启用。
"""

from train_two_pass_grounded import main


if __name__ == "__main__":
    main()
