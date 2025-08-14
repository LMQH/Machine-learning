项目功能：使用全连接神经网络训练CIFAR10数据集
项目结构：

project_root/                # 项目根目录
├── cifar_mlp/               # 代码包
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── model.py
│   ├── trainer.py
│   └── main.py
└── datasets/                # 数据集文件夹（与代码包同级）
    └── cifar-10-batches-py/ # CIFAR-10数据集文件

若datasets需下载，修改data.py的get_train_loader与get_eval_loader，将 download=False 改为 True 即可