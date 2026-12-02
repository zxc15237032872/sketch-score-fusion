"""
稠密 Patch MIL Two-Pass 的兼容训练入口。

原始 Tag 行级重复评分实现已保留在 train_two_pass_baseline.py，便于论文消融；
本文件默认启动图片级聚合评分、Tag 条件化稠密 Patch MIL 的新实现。
"""

from train_two_pass_grounded import main


if __name__ == "__main__":
    main()
