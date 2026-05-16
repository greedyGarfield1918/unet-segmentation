"""
用 wandb 重放 history.json 数据并生成对比图表。
使用 wandb.plot 创建折线图，plotly 导出为高清 PNG。
"""
import json
import os
import wandb
import plotly.io as pio
import numpy as np

PROJECT_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
REPORT_DIR  = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "report")

LOSS_CONFIGS = {
    "ce":    "Cross-Entropy",
    "dice":  "Dice",
    "combo": "CE + Dice",
}
COLORS = {"ce": "#1f77b4", "dice": "#2ca02c", "combo": "#ff7f0e"}

os.makedirs(REPORT_DIR, exist_ok=True)

# 读取数据
histories = {}
for name, label in LOSS_CONFIGS.items():
    with open(os.path.join(PROJECT_ROOT, name, "history.json")) as f:
        data = json.load(f)
    histories[name] = {"label": label, **data}

n_epochs = len(histories["ce"]["train_loss"])

# 1. 训练损失对比
wandb.init(project="unet-oxford-pet", name="comparison", mode="offline")

table = wandb.Table(columns=["epoch", "loss", "experiment"])
for name, h in histories.items():
    for epoch in range(n_epochs):
        table.add_data(epoch + 1, h["train_loss"][epoch], h["label"])

train_plot = wandb.plot.line(
    table, x="epoch", y="loss",
    title="Training Loss Comparison",
    stroke="experiment",
    split_table=True,
)
wandb.log({"comparison/train_loss": train_plot})
wandb.finish()

# 2. 用 plotly 导出高清静态图
import plotly.graph_objects as go

# 训练损失
fig_tl = go.Figure()
for name, h in histories.items():
    fig_tl.add_trace(go.Scatter(
        x=list(range(1, n_epochs+1)), y=h["train_loss"],
        mode="lines", name=h["label"],
        line=dict(color=COLORS[name], width=2),
    ))
fig_tl.update_layout(
    title="Training Loss", xaxis_title="Epoch", yaxis_title="Loss",
    template="plotly_white", font=dict(size=14),
    legend=dict(x=0.75, y=0.95),
)
fig_tl.write_image(os.path.join(REPORT_DIR, "wandb_train_loss.png"), width=1200, height=600, scale=2)
print("已保存: wandb_train_loss.png")

# 验证损失
fig_vl = go.Figure()
for name, h in histories.items():
    fig_vl.add_trace(go.Scatter(
        x=list(range(1, n_epochs+1)), y=h["val_loss"],
        mode="lines", name=h["label"],
        line=dict(color=COLORS[name], width=2),
    ))
fig_vl.update_layout(
    title="Validation Loss", xaxis_title="Epoch", yaxis_title="Loss",
    template="plotly_white", font=dict(size=14),
    legend=dict(x=0.75, y=0.95),
)
fig_vl.write_image(os.path.join(REPORT_DIR, "wandb_val_loss.png"), width=1200, height=600, scale=2)
print("已保存: wandb_val_loss.png")

# 验证 mIoU
fig_miou = go.Figure()
for name, h in histories.items():
    fig_miou.add_trace(go.Scatter(
        x=list(range(1, n_epochs+1)), y=h["val_miou"],
        mode="lines", name=h["label"],
        line=dict(color=COLORS[name], width=2),
    ))
fig_miou.update_layout(
    title="Validation mIoU", xaxis_title="Epoch", yaxis_title="mIoU",
    template="plotly_white", font=dict(size=14),
    legend=dict(x=0.75, y=0.1),
)
fig_miou.write_image(os.path.join(REPORT_DIR, "wandb_val_miou.png"), width=1200, height=600, scale=2)
print("已保存: wandb_val_miou.png")

# 对比曲线（双栏风格）
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
fig_comp, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
for name, h in histories.items():
    ax1.plot(range(1, n_epochs+1), h["val_miou"], color=COLORS[name], label=h["label"], linewidth=2)
    ax2.plot(range(1, n_epochs+1), h["val_loss"], color=COLORS[name], label=h["label"], linewidth=2)
ax1.set_xlabel("Epoch"); ax1.set_ylabel("mIoU"); ax1.set_title("Validation mIoU"); ax1.legend(); ax1.grid(alpha=0.3)
ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss"); ax2.set_title("Validation Loss"); ax2.legend(); ax2.grid(alpha=0.3)
fig_comp.tight_layout()
fig_comp.savefig(os.path.join(REPORT_DIR, "wandb_comparison.png"), dpi=150)
print("已保存: wandb_comparison.png")

# 柱状图
fig_bar, ax_bar = plt.subplots(figsize=(8, 5))
labels = [h["label"] for h in histories.values()]
best_mious = [max(h["val_miou"]) for h in histories.values()]
ax_bar.bar(labels, best_mious, color=list(COLORS.values()))
ax_bar.set_ylabel("Best mIoU"); ax_bar.set_title("Best mIoU by Loss Function")
for bar, val in zip(ax_bar.patches, best_mious):
    ax_bar.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003, f"{val:.4f}", ha="center", fontsize=12)
fig_bar.tight_layout()
fig_bar.savefig(os.path.join(REPORT_DIR, "wandb_bar.png"), dpi=150)
print("已保存: wandb_bar.png")

print("\n全部 wandb 风格图表已保存至 report/")
