"""
Oxford-IIIT Pet 数据集加载与预处理
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, datasets
from PIL import Image
import numpy as np


def get_transforms(image_size=256):
    """
    获取训练和验证数据的转换（数据增强策略）
    """
    # 训练数据：随机增强 + 归一化
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])

    # 验证数据：仅大小调整 + 归一化
    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])

    return train_transform, val_transform


def get_segmentation_transform(image_size=256):
    """
    获取分割标注的转换
    标注值：1=前景, 2=背景, 3=未分类 -> 映射到 0,1,2
    """
    def transform_mask(image, size=image_size):
        # image 是 PIL Image，值为 1, 2, 3
        mask = np.array(image.resize((size, size), Image.NEAREST))
        # 映射为 0, 1, 2
        mask = mask - 1
        # 确保值为 0-2
        mask = np.clip(mask, 0, 2)
        return torch.from_numpy(mask).long()

    return transform_mask


def create_dataloaders(data_root, image_size=256, batch_size=16, val_ratio=0.2, download=True):
    """
    创建训练和验证 DataLoader

    Args:
        data_root: 数据集根目录（项目根目录）
        image_size: 图像尺寸
        batch_size: 批大小（受CPU内存限制，建议 8-16）
        val_ratio: 验证集比例
        download: 是否自动下载（如果本地不存在）

    Returns:
        train_loader, val_loader
    """
    train_transform, val_transform = get_transforms(image_size)
    mask_transform = get_segmentation_transform(image_size)

    # 使用 torchvision 官方数据集（要求 torchvision >= 0.12.0）
    # 设置 target_types='segmentation' 返回 trimap 分割标注
    full_dataset = datasets.OxfordIIITPet(
        root=data_root,
        split='trainval',                     # 使用官方训练验证集划分
        target_types='segmentation',
        transform=train_transform,            # 图像变换
        target_transform=mask_transform,      # 标注变换
        download=download
    )

    # 划分训练集和验证集
    val_size = int(len(full_dataset) * val_ratio)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    # 验证集使用验证变换
    val_dataset.dataset.transform = val_transform

    # 创建 DataLoader
    use_pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=use_pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=0, pin_memory=use_pin_memory)

    print(f"数据加载完成：训练集 {len(train_dataset)} 张，验证集 {len(val_dataset)} 张")

    return train_loader, val_loader