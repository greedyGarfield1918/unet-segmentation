"""
语义分割评估指标
- mIoU（平均交并比）
- Pixel Accuracy（像素准确率）
"""

import torch
import numpy as np


def compute_iou(pred, target, num_classes=3, ignore_index=2):
    """
    计算每个类别的 IoU 和平均 IoU（mIoU）

    Args:
        pred: 预测结果，shape (B, H, W)，值是类别索引
        target: 真实标签，shape (B, H, W)
        num_classes: 类别总数
        ignore_index: 忽略的类别（不参与计算）

    Returns:
        ious: 每个类别的 IoU 值
        miou: 平均 IoU
    """
    ious = []

    for cls in range(num_classes):
        if cls == ignore_index:
            # 忽略的类别不计算 IoU
            ious.append(np.nan)
            continue

        pred_mask = (pred == cls)
        target_mask = (target == cls)

        # 交集
        intersection = (pred_mask & target_mask).sum().float()
        # 并集
        union = (pred_mask | target_mask).sum().float()

        if union == 0:
            # 没有该类别，视情况处理
            ious.append(float('nan'))
        else:
            iou = (intersection / union).item()
            ious.append(iou)

    # 计算 mIoU（排除 NaN）
    filtered_ious = [iou for iou in ious if not np.isnan(iou)]
    miou = np.mean(filtered_ious) if filtered_ious else 0.0

    return ious, miou


def compute_pixel_accuracy(pred, target, ignore_index=2):
    """
    计算像素准确率（忽略 ignore_index 区域）
    """
    mask = (target != ignore_index)
    correct = (pred[mask] == target[mask]).sum().float()
    total = mask.sum().float()

    if total == 0:
        return 0.0

    return (correct / total).item()


def evaluate(model, dataloader, device, num_classes=3, ignore_index=2):
    """
    在验证集上评估模型

    Returns:
        metrics: 包含 miou, pixel_acc, 各分类 iou 的字典
    """
    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, masks in dataloader:
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            _, preds = torch.max(outputs, dim=1)

            all_preds.append(preds.cpu())
            all_targets.append(masks.cpu())

    # 合并所有 batch
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    # 计算指标
    _, miou = compute_iou(all_preds, all_targets, num_classes, ignore_index)
    pixel_acc = compute_pixel_accuracy(all_preds, all_targets, ignore_index)

    # 计算每个类别的 IoU
    ious, _ = compute_iou(all_preds, all_targets, num_classes, ignore_index)

    return {
        'miou': miou,
        'pixel_accuracy': pixel_acc,
        'ious': ious
    }