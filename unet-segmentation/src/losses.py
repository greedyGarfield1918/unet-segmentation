"""
损失函数实现
- 交叉熵损失（PyTorch 内置）
- Dice Loss（手动实现）
- 组合损失（CE + Dice）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Dice Loss 手动实现
    用于处理前景/背景像素不平衡问题

    公式: Dice Loss = 1 - (2 * |预测 ∩ 真实| + smooth) / (|预测| + |真实| + smooth)
    """
    def __init__(self, smooth=1e-6, ignore_index=2):
        """
        Args:
            smooth: 平滑项，防止除零
            ignore_index: 忽略的类别索引（数据集中的 2 = 未分类区域）
        """
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, pred, target):
        """
        Args:
            pred: 模型预测，shape (B, C, H, W)，logits（未经过 softmax）
            target: 真实标签，shape (B, H, W)，值是 0,1,2

        Returns:
            dice_loss: 标量损失值
        """
        # Softmax 将 logits 转为概率分布
        pred_softmax = F.softmax(pred, dim=1)

        # 创建忽略类别的 mask
        # 对于忽略的类别，不参与损失计算
        mask = (target != self.ignore_index)
        target_valid = target.clone()
        target_valid[~mask] = 0  # 临时设为0，后面会被 mask 排除

        # One-hot 编码真实标签
        num_classes = pred.shape[1]
        target_one_hot = F.one_hot(target_valid, num_classes=num_classes)  # (B, H, W, C)
        target_one_hot = target_one_hot.permute(0, 3, 1, 2).float()        # (B, C, H, W)

        # 扩展 mask 到类别维度
        mask_expanded = mask.unsqueeze(1).expand(-1, num_classes, -1, -1)   # (B, C, H, W)

        # 应用 mask：忽略位置的像素不计算
        pred_masked = pred_softmax * mask_expanded
        target_masked = target_one_hot * mask_expanded

        # 展平以计算 Dice
        pred_flat = pred_masked.contiguous().view(pred_masked.size(0), -1)
        target_flat = target_masked.contiguous().view(target_masked.size(0), -1)

        # 计算交集和并集
        intersection = (pred_flat * target_flat).sum(dim=1)   # 每个样本的各类别交集总和
        pred_sum = pred_flat.sum(dim=1)
        target_sum = target_flat.sum(dim=1)

        # Dice 系数
        dice = (2.0 * intersection + self.smooth) / (pred_sum + target_sum + self.smooth)

        # Dice Loss
        dice_loss = 1 - dice.mean()

        return dice_loss


class CombinedLoss(nn.Module):
    """
    组合损失：交叉熵 + Dice Loss
    """
    def __init__(self, ce_weight=1.0, dice_weight=1.0, ignore_index=2):
        super(CombinedLoss, self).__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        # 交叉熵损失，忽略未分类区域
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.dice_loss = DiceLoss(ignore_index=ignore_index)

    def forward(self, pred, target):
        ce = self.ce_loss(pred, target)
        dice = self.dice_loss(pred, target)
        combined = self.ce_weight * ce + self.dice_weight * dice
        return combined


def get_loss_function(loss_type):
    """
    根据类型返回损失函数
    """
    if loss_type == 'ce':
        return nn.CrossEntropyLoss(ignore_index=2)
    elif loss_type == 'dice':
        return DiceLoss(ignore_index=2)
    elif loss_type == 'combo':
        return CombinedLoss(ce_weight=1.0, dice_weight=1.0, ignore_index=2)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")