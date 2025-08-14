# 集中管理所有配置参数

import torch
from pathlib import Path

# -------------------------- 训练参数 --------------------------
EPOCHS = 250  # 总训练轮次
PATIENCE = 25  # 早停机制容忍轮次
GRAD_ACCUM_STEPS = 2  # 梯度累积步数

# -------------------------- 学习率调度参数 --------------------------
Max_lr = 0.006  # 学习率峰值
pct_start = 0.25  # 学习率升温阶段占比

# -------------------------- 模型结构参数 --------------------------
Dropout_p1 = 0.2  # 浅层dropout概率
Dropout_p2 = 0.1  # 深层dropout概率
M = 0.1  # BatchNorm动量参数
img_size = 3 * 32 * 32  # 输入图像展平尺寸（3通道×32×32）

# -------------------------- 数据增强参数 --------------------------
A = 0.15  # MixUp的alpha参数
LABEL_SMOOTHING = 0.08  # 标签平滑系数

# -------------------------- 优化器参数 --------------------------
AdamW_lr = 0.001  # 基础学习率
W = 1e-5  # 权重衰减系数
BETA = (0.9, 0.995)  # AdamW动量参数

# -------------------------- 数据加载参数 --------------------------
BATCH_SIZE = 64  # 训练批次大小
EVAL_BATCH_SIZE = 512  # 验证批次大小（更大批次加速验证）

# 获取当前文件（config.py）的绝对路径
current_file_path = Path(__file__).resolve()
# 代码包（cifar_mlp）的目录路径（current_file_path的父目录）
code_dir = current_file_path.parent
# 项目根目录（代码包的父目录，即与datasets同级的目录）
project_root = code_dir.parent
# 数据集路径：项目根目录 + datasets文件夹（与代码包同级）
DATA_ROOT = str(project_root / "datasets")  # 最终路径为：project_root/datasets

# -------------------------- 设备配置 --------------------------
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
