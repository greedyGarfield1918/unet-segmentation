"""
运行三种损失函数的对比实验
"""

import os
import sys
import argparse

# 添加 src 目录到 Python 路径
sys.path.insert(0, os.path.dirname(__file__))

import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
import json
from train import train_model
import io
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
elif sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')


def run_all_experiments(data_root='.', output_root='outputs', num_epochs=50,
                        batch_size=16, device='cpu'):
    """
    依次运行三种损失函数的训练实验
    """
    loss_configs = [
        {'name': 'ce', 'label': 'Cross-Entropy Loss', 'output_dir': os.path.join(output_root, 'ce')},
        {'name': 'dice', 'label': 'Dice Loss', 'output_dir': os.path.join(output_root, 'dice')},
        {'name': 'combo', 'label': 'Combined Loss (CE + Dice)', 'output_dir': os.path.join(output_root, 'combo')}
    ]

    results = {}

    for config in loss_configs:
        print(f"\n开始实验: {config['label']}")

        history, best_miou = train_model(
            loss_type=config['name'],
            output_dir=config['output_dir'],
            data_root=data_root,
            num_epochs=num_epochs,
            batch_size=batch_size,
            device=device
        )

        results[config['name']] = {
            'label': config['label'],
            'best_miou': best_miou,
            'history': history
        }

        print(f"实验完成 [{config['label']}]，最佳 mIoU: {best_miou:.4f}")

    # 保存对比结果
    comparison_dir = os.path.join(output_root, 'comparison')
    os.makedirs(comparison_dir, exist_ok=True)

    with open(os.path.join(comparison_dir, 'results_summary.json'), 'w') as f:
        summary = {}
        for k, v in results.items():
            summary[k] = {
                'label': v['label'],
                'best_miou': v['best_miou']
            }
        json.dump(summary, f, indent=2)

    # 绘制对比图表
    plot_comparison(results, comparison_dir)

    print("\n实验全部完成，结果保存在:", output_root)

    return results


def plot_comparison(results, output_dir):
    """
    绘制三种损失函数的 mIoU 和 Loss 对比曲线
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors = {'ce': 'blue', 'dice': 'green', 'combo': 'orange'}
    labels = {'ce': 'Cross-Entropy', 'dice': 'Dice', 'combo': 'CE + Dice'}

    # 图1: mIoU 对比
    ax1 = axes[0]
    for name, data in results.items():
        miou_history = data['history']['val_miou']
        ax1.plot(range(1, len(miou_history) + 1), miou_history,
                 color=colors[name], label=labels[name], linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('mIoU', fontsize=12)
    ax1.set_title('验证集 mIoU 对比', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1)

    # 图2: 验证损失对比
    ax2 = axes[1]
    for name, data in results.items():
        val_loss = data['history']['val_loss']
        ax2.plot(range(1, len(val_loss) + 1), val_loss,
                 color=colors[name], label=labels[name], linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('验证损失', fontsize=12)
    ax2.set_title('验证损失对比', fontsize=14)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'comparison_curves.png'), dpi=150)
    plt.show()

    # 打印最终结果表格
    print("\n最终结果对比")
    print(f"{'损失函数':<30} {'最佳 mIoU':<15}")
    print("-" * 50)
    for name, data in results.items():
        print(f"{labels[name]:<30} {data['best_miou']:.4f}")

    # 保存柱状图
    fig_bar, ax_bar = plt.subplots(figsize=(8, 5))
    names = [labels[n] for n in results.keys()]
    miou_values = [results[n]['best_miou'] for n in results.keys()]
    bars = ax_bar.bar(names, miou_values, color=[colors[n] for n in results.keys()])
    ax_bar.set_ylabel('mIoU', fontsize=12)
    ax_bar.set_title('各损失函数最佳 mIoU', fontsize=14)
    ax_bar.set_ylim(0, 1)
    for bar, val in zip(bars, miou_values):
        ax_bar.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{val:.4f}', ha='center', fontsize=10)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'comparison_bar_chart.png'), dpi=150)
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='U-Net 语义分割实验 - 三种损失函数对比')
    parser.add_argument('--data_root', type=str, default='.',
                        help='数据集根目录（默认为项目根目录）')
    parser.add_argument('--output_root', type=str, default='outputs',
                        help='输出目录（默认为 outputs/）')
    parser.add_argument('--epochs', type=int, default=50,
                        help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='批大小（没有独显建议设为 8 或 4）')
    parser.add_argument('--device', type=str, default='cpu',
                        help='设备 (cpu/cuda)')
    parser.add_argument('--single_loss', type=str, choices=['ce', 'dice', 'combo'],
                        help='仅运行单一实验（可选）')

    args = parser.parse_args()

    if args.single_loss:
        # 运行单一实验
        config = {
            'ce': 'Cross-Entropy Loss',
            'dice': 'Dice Loss',
            'combo': 'Combined Loss'
        }
        train_model(
            loss_type=args.single_loss,
            output_dir=os.path.join(args.output_root, args.single_loss),
            data_root=args.data_root,
            num_epochs=args.epochs,
            batch_size=args.batch_size,
            device=args.device
        )
    else:
        # 运行完整对比实验
        run_all_experiments(
            data_root=args.data_root,
            output_root=args.output_root,
            num_epochs=args.epochs,
            batch_size=args.batch_size,
            device=args.device
        )