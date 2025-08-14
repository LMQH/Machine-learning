# 定义模型结构（MLP），包含网络层、激活函数、Dropout 等，封装模型相关逻辑

from torch import nn
from .config import (
    img_size, Dropout_p1, Dropout_p2,
    M  # BatchNorm动量
)


class OptimizedMLP(nn.Module):
    def __init__(self):
        super(OptimizedMLP, self).__init__()
        # 全连接层（宽→缓降设计）
        self.fc1 = nn.Linear(img_size, 1536)
        self.bn1 = nn.BatchNorm1d(1536, momentum=M, eps=1e-5)

        self.fc2 = nn.Linear(1536, 1024)
        self.bn2 = nn.BatchNorm1d(1024, momentum=M, eps=1e-5)

        self.fc3 = nn.Linear(1024, 768)
        self.bn3 = nn.BatchNorm1d(768, momentum=M, eps=1e-5)

        self.fc4 = nn.Linear(768, 512)
        self.bn4 = nn.BatchNorm1d(512, momentum=M, eps=1e-5)

        self.fc5 = nn.Linear(512, 256)
        self.bn5 = nn.BatchNorm1d(256, momentum=M, eps=1e-5)

        self.fc6 = nn.Linear(256, 10)  # 输出层（10类）

        # Dropout层（防止过拟合）
        self.dropout1 = nn.Dropout(p=Dropout_p1)
        self.dropout2 = nn.Dropout(p=Dropout_p1)
        self.dropout3 = nn.Dropout(p=Dropout_p2)
        self.dropout4 = nn.Dropout(p=Dropout_p2)

        # 激活函数
        self.act1 = nn.LeakyReLU(negative_slope=0.1)  # 浅层用LeakyReLU避免神经元死亡
        self.act2 = nn.GELU()  # 深层用GELU增强表达

        # 初始化权重
        self._initialize_weights()

    def _initialize_weights(self):
        # 针对不同激活函数的Kaiming初始化
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if isinstance(self.act1, nn.LeakyReLU):
                    nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                else:
                    nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)  # 偏置初始化为0

    def forward(self, x):
        x = x.view(-1, img_size)  # 展平输入图像

        # 第一隐藏层：全连接→BN→激活→Dropout
        x = self.dropout1(self.act1(self.bn1(self.fc1(x))))
        # 第二隐藏层：全连接→BN→激活→Dropout
        x = self.dropout2(self.act1(self.bn2(self.fc2(x))))
        # 第三隐藏层：全连接→BN→激活→Dropout
        x = self.dropout3(self.act2(self.bn3(self.fc3(x))))
        # 第四隐藏层：全连接→BN→激活→Dropout
        x = self.dropout4(self.act2(self.bn4(self.fc4(x))))
        # 第五隐藏层：全连接→BN→激活（无Dropout）
        x = self.act2(self.bn5(self.fc5(x)))
        # 输出层
        x = self.fc6(x)
        return x