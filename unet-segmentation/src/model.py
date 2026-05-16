"""
U-Net 语义分割模型
从零实现，不使用任何预训练权重
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """
    双卷积模块：两次卷积 + BatchNorm + ReLU
    padding=1 保证特征图尺寸不变
    """
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class Down(nn.Module):
    """
    下采样模块：最大池化 + 双卷积
    """
    def __init__(self, in_channels, out_channels):
        super(Down, self).__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.pool_conv(x)


class Up(nn.Module):
    """
    上采样模块：上采样（双线性插值）+ 双卷积
    支持特征图裁剪对齐（当上采样后的尺寸与编码器特征图不一致时）
    """
    def __init__(self, in_channels, out_channels):
        super(Up, self).__init__()
        # 上采样：先用 1x1 卷积调整通道数，再上采样
        self.up = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        """
        x1: 上采样路径的特征图
        x2: 编码器路径的特征图（跳跃连接）
        """
        x1 = F.interpolate(x1, scale_factor=2, mode='bilinear', align_corners=False)
        x1 = self.up(x1)

        # 处理尺寸不一致的情况（由于padding导致，原版U-Net需要crop）
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])

        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    """
    输出卷积层：将通道数映射到类别数
    """
    def __init__(self, in_channels, num_classes):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, num_classes, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """
    U-Net 完整网络
    参数:
        n_channels: 输入图像通道数（RGB为3）
        n_classes: 分割类别数（本实验为3：前景、背景、未分类）
        features: 初始特征图通道数（默认为64）
    """
    def __init__(self, n_channels=3, n_classes=3, features=64):
        super(UNet, self).__init__()

        # 编码器（下采样路径）
        self.inc = DoubleConv(n_channels, features)          # 64
        self.down1 = Down(features, features * 2)            # 64 -> 128
        self.down2 = Down(features * 2, features * 4)        # 128 -> 256
        self.down3 = Down(features * 4, features * 8)        # 256 -> 512
        self.down4 = Down(features * 8, features * 16)       # 512 -> 1024

        # 解码器（上采样路径）
        self.up1 = Up(features * 16, features * 8)           # 1024 -> 512
        self.up2 = Up(features * 8, features * 4)            # 512 -> 256
        self.up3 = Up(features * 4, features * 2)            # 256 -> 128
        self.up4 = Up(features * 2, features)                # 128 -> 64

        # 输出层
        self.outc = OutConv(features, n_classes)

    def forward(self, x):
        # 编码路径（保存跳跃连接特征）
        x1 = self.inc(x)      # 64
        x2 = self.down1(x1)   # 128
        x3 = self.down2(x2)   # 256
        x4 = self.down3(x3)   # 512
        x5 = self.down4(x4)   # 1024

        # 解码路径（跳跃连接）
        x = self.up1(x5, x4)   # 1024 + 512 -> 512
        x = self.up2(x, x3)    # 512 + 256 -> 256
        x = self.up3(x, x2)    # 256 + 128 -> 128
        x = self.up4(x, x1)    # 128 + 64 -> 64

        # 输出
        logits = self.outc(x)  # 64 -> num_classes
        return logits


def test_unet():
    """快速测试模型输出尺寸"""
    model = UNet(n_channels=3, n_classes=3)
    x = torch.randn(1, 3, 256, 256)
    out = model(x)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {out.shape}")
    print(f"参数量: {sum(p.numel() for p in model.parameters()):,}")


if __name__ == "__main__":
    test_unet()