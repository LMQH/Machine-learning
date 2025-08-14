# 封装训练与验证的核心逻辑，包括优化器、学习率调度器、混合精度训练、早停机制等

from torch import nn, optim
from torch.amp import autocast
from torch.optim.swa_utils import AveragedModel
from torch.cuda.amp import GradScaler
import torch
from .config import (
    device, EPOCHS, PATIENCE, Max_lr, pct_start,
    AdamW_lr, W, BETA, LABEL_SMOOTHING, GRAD_ACCUM_STEPS
)
from .data import mixup_fn  # 导入MixUp增强器


class Trainer:
    def __init__(self, model, train_loader, eval_loader):
        self.model = model.to(device)  # 模型移至设备
        self.train_loader = train_loader
        self.eval_loader = eval_loader

        # 损失函数（带标签平滑）
        self.criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

        # 优化器（AdamW带权重衰减）
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=AdamW_lr,
            weight_decay=W,
            betas=BETA
        )

        # 学习率调度器（OneCycle策略）
        self.lr_scheduler = optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=Max_lr,
            steps_per_epoch=len(train_loader),
            epochs=EPOCHS,
            pct_start=pct_start,
            div_factor=15,
            final_div_factor=300
        )

        # 混合精度训练的梯度缩放器
        self.scaler = GradScaler(
            device=device,
            init_scale=65536.0,
            growth_factor=1.5,
            backoff_factor=0.5,
            growth_interval=500
        )

        # 模型指数移动平均（SWA，提升泛化）
        self.model_ema = AveragedModel(
            self.model,
            avg_fn=lambda avg, curr, _: 0.999 * avg + 0.001 * curr
        )

        # 早停相关变量
        self.best_acc = 0.0
        self.early_stop_counter = 0

    def train_epoch(self, epoch):
        """训练单轮"""
        self.model.train()  # 训练模式
        total_loss = 0.0
        correct = 0
        total = 0
        self.optimizer.zero_grad()  # 初始化梯度

        for i, (data, target) in enumerate(self.train_loader):
            # 数据移至设备
            data, target = data.to(device), target.to(device)
            # 应用MixUp增强
            data, target = mixup_fn(data, target)

            # 混合精度前向传播
            with autocast(device.type):
                output = self.model(data)
                loss = self.criterion(output, target) / GRAD_ACCUM_STEPS  # 梯度累积时损失均分

            # 反向传播（缩放损失避免数值下溢）
            self.scaler.scale(loss).backward()

            # 梯度累积到指定步数后更新参数
            if (i + 1) % GRAD_ACCUM_STEPS == 0:
                self.scaler.unscale_(self.optimizer)  # 取消梯度缩放
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.8)  # 梯度裁剪
                self.scaler.step(self.optimizer)  # 更新参数
                self.model_ema.update_parameters(self.model)  # 更新EMA模型
                self.scaler.update()  # 更新缩放器
                self.optimizer.zero_grad()  # 重置梯度

            # 统计损失和准确率
            total_loss += loss.item() * GRAD_ACCUM_STEPS  # 还原损失
            _, predicted = torch.max(output, 1)
            correct += predicted.eq(target.argmax(dim=1)).sum().item()  # MixUp标签是one-hot
            total += target.size(0)

        # 计算本轮指标
        avg_loss = total_loss / len(self.train_loader)
        acc = 100.0 * correct / total
        print(f'Epoch: {epoch + 1}, avg_loss: {avg_loss:.4f}, acc: {acc:.2f}%')
        self.lr_scheduler.step()  # 更新学习率
        return avg_loss, acc

    def evaluate(self):
        """验证模型"""
        self.model_ema.eval()  # 验证模式（用EMA模型）
        eval_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():  # 关闭梯度计算
            for data, target in self.eval_loader:
                data, target = data.to(device), target.to(device)
                output = self.model_ema(data)  # EMA模型推理
                eval_loss += self.criterion(output, target).item()
                _, predicted = torch.max(output, 1)
                correct += predicted.eq(target).sum().item()
                total += target.size(0)

        # 计算验证指标
        acc = 100.0 * correct / total
        avg_loss = eval_loss / len(self.eval_loader)
        print(f'  eval_loss: {avg_loss:.4f}, eval_acc: {acc:.2f}%')
        return acc

    def train(self):
        """启动训练循环"""
        self.model_ema.update_parameters(self.model)  # 初始化EMA模型
        for epoch in range(EPOCHS):
            # 训练一轮
            self.train_epoch(epoch)
            # 验证
            val_acc = self.evaluate()

            # 早停与最佳模型保存
            if val_acc > self.best_acc + 0.1:  # 允许微小波动
                self.best_acc = val_acc
                torch.save(self.model_ema.state_dict(), 'best_mlp_model.pt')
                self.early_stop_counter = 0
            else:
                self.early_stop_counter += 1
                if self.early_stop_counter >= PATIENCE:
                    print(f"Early stopping at epoch: {epoch + 1}")
                    break

        print(f"Best validation accuracy: {self.best_acc:.2f}%")
