import torch
from .config import device
from .data import get_train_loader, get_eval_loader
from .model import OptimizedMLP
from .trainer import Trainer


def main():
    # 设置随机种子（保证可复现）
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    print(f"Using device: {device}")

    # 1. 加载数据
    train_loader = get_train_loader()
    eval_loader = get_eval_loader()

    # 2. 初始化模型
    mlp_model = OptimizedMLP()

    # 3. 初始化训练器并启动训练
    trainer = Trainer(mlp_model, train_loader, eval_loader)
    trainer.train()

    print("Training complete!")


if __name__ == '__main__':
    main()