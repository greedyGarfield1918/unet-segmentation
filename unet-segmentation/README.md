# U-Net Semantic Segmentation — Loss Function Engineering

从零搭建 U-Net 语义分割网络，在 Oxford-IIIT Pet Dataset 上进行三分类分割，对比三种损失函数的性能。

## 数据集

使用 [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) 的 trimap 分割标注，包含 3 个类别：

| 值 | 类别 | 说明 |
|----|------|------|
| 0 | 前景 | 宠物主体 |
| 1 | 背景 | 非宠物区域 |
| 2 | 未分类 | 边界模糊区域（训练时忽略） |

数据由 torchvision 首次运行时自动下载到 `src/oxford-iiit-pet/`，无需手动准备。

## 网络结构

从零实现的经典 U-Net（`src/model.py`），不使用任何预训练权重：

- **编码器**：4 层下采样（MaxPool + DoubleConv），通道数 64→128→256→512→1024
- **解码器**：4 层上采样（双线性插值 + DoubleConv + Skip Connection）
- **输出层**：1x1 卷积映射到 3 类

## 依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 运行全部对比实验

```bash
cd src
python run_experiments.py --data_root . --epochs 50 --batch_size 8 --device cuda
```

依次运行 CE、Dice、Combined 三种损失函数的训练并生成对比曲线。

### 单一损失函数训练

```bash
cd src
python run_experiments.py --single_loss dice --data_root . --epochs 50 --device cuda
```

可选 `--single_loss`：`ce` / `dice` / `combo`。

### 命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--data_root` | `.` | 数据集根目录 |
| `--output_root` | `outputs` | 输出目录 |
| `--epochs` | `50` | 训练轮数 |
| `--batch_size` | `8` | 批大小（CPU 建议 4-8） |
| `--device` | `cpu` | 设备：cpu / cuda |
| `--single_loss` | 无 | 仅运行单一实验 |

## 损失函数

| 损失函数 | 说明 | 实现 |
|----------|------|------|
| Cross-Entropy | PyTorch 内置，ignore_index=2 | `src/losses.py:102` |
| Dice Loss | 手动实现，`1 - (2|P∩T|+ε) / (|P|+|T|+ε)` | `src/losses.py:13-75` |
| Combined | CE + Dice 等权重组合 | `src/losses.py:78-94` |

## 评价指标

- **mIoU**（mean Intersection over Union）：前景和背景两类 IoU 的平均值
- **Pixel Accuracy**：忽略未分类区域后的像素准确率

## 文件结构

```
├── src/
│   ├── model.py              # U-Net 从零实现
│   ├── dataset.py            # 数据加载与增强
│   ├── losses.py             # Dice Loss / Combined Loss
│   ├── metrics.py            # mIoU / Pixel Accuracy
│   ├── train.py              # 训练循环
│   └── run_experiments.py    # 实验入口
├── wandb_replay.py           # Wandb 可视化重放
└── outputs/                  # 训练结果输出（自动生成）
```

## 输出

```
outputs/
├── ce/
│   ├── best_model.pth        # 最佳模型权重
│   └── history.json          # 训练历史（loss、mIoU、pixel_acc）
├── dice/ ── ...
├── combo/ ── ...
└── comparison/
    ├── results_summary.json
    ├── comparison_curves.png
    └── comparison_bar_chart.png
```

## 模型权重

训练好的模型权重可从 Google Drive 下载：

[模型权重下载](https://drive.google.com/drive/folders/1T0EgU9n4qMlh3LHJfi89SOir0vp9dkMR?usp=drive_link)

| 文件名 | 说明 |
|--------|------|
| `CV-HW2-3_UNet_CE.pth` | U-Net + Cross-Entropy Loss |
| `CV-HW2-3_UNet_Dice.pth` | U-Net + Dice Loss |
| `CV-HW2-3_UNet_Combo.pth` | U-Net + Combined Loss |
