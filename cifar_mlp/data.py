# 负责数据预处理（增强、标准化）、数据集加载和数据加载器创建，封装数据相关逻辑

from torchvision import datasets
from torch.utils.data import DataLoader
import os
from torchvision.transforms import v2 as transforms_v2
import torch
from .config import (
    BATCH_SIZE, EVAL_BATCH_SIZE, DATA_ROOT,
    A  # MixUp参数
)


# 训练集数据增强 pipeline
def get_train_transform():
    return transforms_v2.Compose([
        transforms_v2.RandomCrop(32, padding=2, padding_mode='reflect'),  # 随机裁剪
        transforms_v2.RandomHorizontalFlip(p=0.5),  # 随机水平翻转
        transforms_v2.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),  # 颜色抖动
        transforms_v2.RandomErasing(p=0.2, scale=(0.02, 0.1)),  # 随机擦除
        transforms_v2.AutoAugment(policy=transforms_v2.AutoAugmentPolicy.CIFAR10),  # 自动增强
        transforms_v2.ToImage(),  # 转换为图像格式
        transforms_v2.ToDtype(torch.float32, scale=True),  # 转为float32并归一化到[0,1]
        transforms_v2.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))  # 标准化
    ])


# 验证集数据处理 pipeline（无增强）
def get_eval_transform():
    return transforms_v2.Compose([
        transforms_v2.ToImage(),
        transforms_v2.ToDtype(torch.float32, scale=True),
        transforms_v2.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])


# MixUp数据增强器（训练时混合样本）
mixup_fn = transforms_v2.MixUp(alpha=A, num_classes=10)


# 获取训练数据加载器
def get_train_loader():
    train_dataset = datasets.CIFAR10(
        root=DATA_ROOT,
        train=True,
        transform=get_train_transform(),
        download=False  # 若未下载，设为True
    )
    return DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=min(8, os.cpu_count()),  # 多进程加载
        pin_memory=True,  # 锁页内存加速GPU传输
        persistent_workers=True,  # 保持进程存活
        prefetch_factor=4,  # 预加载4个批次
        drop_last=True  # 丢弃不完整批次
    )


# 获取验证数据加载器
def get_eval_loader():
    eval_dataset = datasets.CIFAR10(
        root=DATA_ROOT,
        train=False,
        transform=get_eval_transform(),
        download=False
    )
    return DataLoader(
        eval_dataset,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=min(8, os.cpu_count()),
        pin_memory=True,
        persistent_workers=True
    )