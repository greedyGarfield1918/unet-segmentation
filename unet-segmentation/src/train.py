"""
单次训练脚本
"""

import os
import torch
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
import json

from model import UNet
from dataset import create_dataloaders
from losses import get_loss_function
from metrics import evaluate
import sys
import io
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
elif sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')


def train_one_epoch(model, dataloader, optimizer, loss_fn, device, epoch):
    """训练一个 epoch"""
    model.train()
    total_loss = 0.0
    pbar = tqdm(dataloader, desc=f'Epoch {epoch} [训练]')

    for images, masks in pbar:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, masks)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        pbar.set_postfix({'loss': loss.item()})

    epoch_loss = total_loss / len(dataloader.dataset)
    return epoch_loss


def validate(model, dataloader, loss_fn, device, epoch):
    """验证"""
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for images, masks in dataloader:
            images = images.to(device)
            masks = masks.to(device)
            outputs = model(images)
            loss = loss_fn(outputs, masks)
            total_loss += loss.item() * images.size(0)

    val_loss = total_loss / len(dataloader.dataset)

    # 计算 mIoU 和其他指标
    metrics = evaluate(model, dataloader, device)

    return val_loss, metrics


def train_model(loss_type, output_dir, data_root='.', num_epochs=50, batch_size=16,
                learning_rate=1e-4, image_size=256, device='cpu'):
    """
    训练模型
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 创建 DataLoader
    train_loader, val_loader = create_dataloaders(
        data_root=data_root,
        image_size=image_size,
        batch_size=batch_size,
        val_ratio=0.2,
        download=True
    )

    # 创建模型（从零初始化，无预训练权重）
    model = UNet(n_channels=3, n_classes=3, features=64)
    model = model.to(device)

    # 损失函数和优化器
    loss_fn = get_loss_function(loss_type)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    # 训练记录
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_miou': [],
        'val_pixel_acc': []
    }

    best_miou = 0.0

    print(f"\n开始训练 [{loss_type.upper()} 损失]")
    print(f"设备: {device}")
    print(f"训练轮数: {num_epochs} | 批大小: {batch_size} | 学习率: {learning_rate}")

    for epoch in range(1, num_epochs + 1):
        # 训练
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device, epoch)

        # 验证
        val_loss, metrics = validate(model, val_loader, loss_fn, device, epoch)

        # 更新学习率
        scheduler.step(val_loss)

        # 更新历史
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_miou'].append(metrics['miou'])
        history['val_pixel_acc'].append(metrics['pixel_accuracy'])

        # 打印信息
        print(f"Epoch {epoch:3d}/{num_epochs} | 训练损失: {train_loss:.4f} | "
              f"验证损失: {val_loss:.4f} | mIoU: {metrics['miou']:.4f} | "
              f"像素准确率: {metrics['pixel_accuracy']:.4f}")

        # 保存最佳模型
        if metrics['miou'] > best_miou:
            best_miou = metrics['miou']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss_type': loss_type,
                'best_miou': best_miou,
                'history': history
            }, os.path.join(output_dir, 'best_model.pth'))

            print(f"  保存最佳模型 (mIoU: {best_miou:.4f})")

    # 保存历史记录
    with open(os.path.join(output_dir, 'history.json'), 'w') as f:
        # 将 numpy/tensor 转为 Python 原生类型
        json_history = {
            'train_loss': [float(x) for x in history['train_loss']],
            'val_loss': [float(x) for x in history['val_loss']],
            'val_miou': [float(x) for x in history['val_miou']],
            'val_pixel_acc': [float(x) for x in history['val_pixel_acc']]
        }
        json.dump(json_history, f, indent=2)

    print(f"\n训练完成，最佳 mIoU: {best_miou:.4f}\n")
    return history, best_miou