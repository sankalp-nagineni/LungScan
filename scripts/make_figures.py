"""Redraw the figures in results/ from the saved numbers.

    python scripts/make_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
BLUE, ORANGE, GRAY = "#2a6fbb", "#d9772b", "#8a8f98"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 160,
                     "savefig.bbox": "tight"})

history = pd.read_csv(RESULTS / "validation_history.csv")

# 1. Validation accuracy of every recorded model
reported = [
    ("Custom CNN", "original", 90.34),
    ("Frozen ResNet18", "original", 95.55),
    ("Fully connected baseline", "original", 95.87),
    ("Fine-tuned ResNet18, initial run", "original", 97.72),
    ("Fine-tuned ResNet18, checkpointed run", "original", 98.05),
    ("Frozen ResNet18", "cleaned", 96.78),
    ("Fine-tuned ResNet18", "cleaned", 98.71),
]
for model, split, value in reported:
    rows = history[(history.model == model) & (history.split == split)]
    assert abs(rows.val_accuracy_pct.max() - value) < 0.001, model

fig, ax = plt.subplots(figsize=(9, 4))
names = [f"{m} ({s} split)" for m, s, _ in reported][::-1]
values = [v for *_, v in reported][::-1]
colors = [ORANGE if s == "cleaned" else BLUE for _, s, _ in reported][::-1]
ax.barh(names, values, color=colors, height=0.62)
for i, v in enumerate(values):
    ax.text(v + 0.8, i, f"{v:.2f}%", va="center")
ax.set(xlim=(0, 112), xlabel="Validation accuracy (%)", xticks=range(0, 101, 20),
       title="Validation accuracy by model")
ax.tick_params(left=False)
fig.savefig(RESULTS / "validation_accuracy.png")

# 2. Training curves of the final model
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
runs = [("Frozen ResNet18", "Frozen ResNet18"),
        ("Fine-tuned ResNet18", "Fine-tuned ResNet18")]
for ax, (model, title) in zip(axes, runs):
    rows = history[(history.model == model) & (history.split == "cleaned")]
    ax.plot(rows.epoch, rows.train_loss, color=BLUE, marker="o", label="Training")
    ax.plot(rows.epoch, rows.val_loss, color=ORANGE, marker="o", label="Validation")
    ax.set(title=title, xlabel="Epoch", ylabel="Loss", xticks=rows.epoch)
    ax.set_ylim(0)
    ax.legend(frameon=False)
axes[1].axvline(4, color=GRAY, linestyle="--", linewidth=1)
axes[1].text(3.93, axes[1].get_ylim()[1] * 0.6, "selected\n(epoch 4)", ha="right",
             color="#555")
fig.suptitle("Loss on the cleaned split")
fig.tight_layout()
fig.savefig(RESULTS / "training_curves.png")

# 3. Test confusion matrix
cm = json.loads((RESULTS / "test_results.json").read_text())["confusion_matrix"]
grid = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
fig, ax = plt.subplots(figsize=(5, 4.2))
ax.imshow(grid, cmap="Blues", vmin=0, vmax=450)
words = [["correct", "false positives"], ["false negatives", "correct"]]
for r in range(2):
    for c in range(2):
        ax.text(c, r, f"{grid[r][c]}\n{words[r][c]}", ha="center", va="center",
                fontsize=13, color="white" if grid[r][c] > 250 else "#1b1f24")
ax.set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted", ylabel="Actual",
       title="Test set, 624 images, threshold 0.5")
ax.set_xticklabels(["Normal", "Pneumonia"])
ax.set_yticklabels(["Normal", "Pneumonia"])
ax.spines[:].set_visible(False)
ax.tick_params(length=0)
fig.savefig(RESULTS / "test_confusion_matrix.png")
