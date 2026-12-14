#!/usr/bin/env python3
"""Render assets/preview.png from a real training run.

Reads examples/metrics.json (history, confusion matrix, sample predictions
with probabilities) plus the test images in data/, and draws:
training curves, the confusion matrix, and a grid of sample predictions
with per-class probability bars. Every number comes from the metrics file
produced by ``python -m mlp.cli train`` — nothing is hand-typed here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mlp.data import FILES, parse_idx_images  # noqa: E402

INK = "#1d2a32"
ACCENT = "#177e5a"
SECOND = "#c96a1b"
GRID = "#d9dee2"
SHORT = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
         "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]


def style_axis(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.tick_params(colors=INK, labelsize=9)
    ax.title.set_color(INK)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", default="examples/metrics.json")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", default="assets/preview.png")
    args = parser.parse_args()

    metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    history = metrics["history"]
    epochs = [h["epoch"] for h in history]
    test_acc = metrics["test"]["accuracy"]
    cm = np.array(metrics["confusion_matrix"], dtype=float)
    samples = metrics["sample_predictions"]
    test_images = parse_idx_images(Path(args.data_dir) / FILES[2])

    fig = plt.figure(figsize=(14, 9.8), dpi=160)
    fig.patch.set_facecolor("white")
    grid = GridSpec(2, 3, figure=fig, height_ratios=[1.15, 1.05],
                    hspace=0.42, wspace=0.32,
                    left=0.055, right=0.975, top=0.90, bottom=0.05)
    fig.suptitle(
        f"MLP from scratch (NumPy) — Fashion-MNIST 784→128 ReLU→10 softmax"
        f"   ·   test accuracy {test_acc * 100:.2f}%"
        f" ({metrics['test']['correct']:,}/{metrics['test']['total']:,})",
        fontsize=15, fontweight="bold", color=INK)

    # --- training curves -------------------------------------------------
    ax = fig.add_subplot(grid[0, 0])
    ax.plot(epochs, [h["train_loss"] for h in history], color=ACCENT,
            lw=2, label=f"train ({metrics['split']['train_size'] // 1000}k, online)")
    ax.plot(epochs, [h["val_loss"] for h in history], color=SECOND,
            lw=2, label=f"validation ({metrics['split']['val_size'] // 1000}k)")
    ax.set_title("Cross-entropy loss per epoch", fontsize=11, fontweight="bold")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.grid(color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=9)
    style_axis(ax)

    ax = fig.add_subplot(grid[0, 1])
    ax.plot(epochs, [h["train_accuracy"] * 100 for h in history],
            color=ACCENT, lw=2, label="train")
    ax.plot(epochs, [h["val_accuracy"] * 100 for h in history],
            color=SECOND, lw=2, label="validation")
    ax.scatter([epochs[-1]], [test_acc * 100], color=INK, s=70, zorder=5,
               marker="*", label=f"test {test_acc * 100:.2f}%")
    ax.set_title("Accuracy per epoch (%)", fontsize=11, fontweight="bold")
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy (%)")
    ax.grid(color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    style_axis(ax)

    # --- confusion matrix --------------------------------------------------
    ax = fig.add_subplot(grid[0, 2])
    row_pct = cm / cm.sum(axis=1, keepdims=True) * 100
    image = ax.imshow(row_pct, cmap="Greens", vmin=0, vmax=100)
    ax.set_xticks(range(10), SHORT, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(10), SHORT, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Confusion matrix (% of true class)",
                 fontsize=11, fontweight="bold")
    for i in range(10):
        for j in range(10):
            if row_pct[i, j] >= 4:
                ax.text(j, i, f"{row_pct[i, j]:.0f}", ha="center", va="center",
                        fontsize=7.5,
                        color="white" if row_pct[i, j] > 55 else INK)
    fig.colorbar(image, ax=ax, shrink=0.85, ticks=[0, 50, 100])
    style_axis(ax)

    # --- sample predictions ------------------------------------------------
    samples_grid = GridSpecFromSubplotSpec(
        2, 6, subplot_spec=grid[1, :], hspace=0.75, wspace=0.35)
    bar_axes = []
    for pos, sample in enumerate(samples[:12]):
        cell = GridSpecFromSubplotSpec(
            2, 1, subplot_spec=samples_grid[pos],
            height_ratios=[3.2, 1.0], hspace=0.15)
        ax_img = fig.add_subplot(cell[0])
        ax_img.imshow(test_images[sample["test_index"]], cmap="gray_r",
                      vmin=0, vmax=255)
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        for spine in ax_img.spines.values():
            spine.set_color(ACCENT if sample["correct"] else "#b3261e")
            spine.set_linewidth(1.6)
        top_p = max(sample["probabilities"])
        label = (f"{sample['true_class']} → {sample['predicted_class']}\n"
                 f"p = {top_p:.3f}")
        ax_img.set_title(label, fontsize=8.5, color=INK)

        ax_bar = fig.add_subplot(cell[1])
        colors = [GRID] * 10
        colors[sample["true_label"]] = ACCENT
        if not sample["correct"]:
            colors[sample["predicted_label"]] = "#b3261e"
        ax_bar.bar(range(10), sample["probabilities"], color=colors, width=0.85)
        ax_bar.axhline(0, color=GRID, lw=0.8)
        bar_axes.append((ax_img, ax_bar))
        ax_bar.set_ylim(0, 1)
        ax_bar.set_xticks([])
        ax_bar.set_yticks([])
        for spine in ax_bar.spines.values():
            spine.set_visible(False)

    fig.canvas.draw()  # settle imshow aspect before aligning prob bars
    for ax_img, ax_bar in bar_axes:
        img_pos, bar_pos = ax_img.get_position(), ax_bar.get_position()
        ax_bar.set_position([img_pos.x0, bar_pos.y0, img_pos.width, bar_pos.height])

    fig.text(0.055, 0.945,
             "Pure NumPy: hand-written forward pass, backpropagation, Adam, "
             "and IDX parser. Bars under each image = class probabilities "
             "(green = true class, red = wrong prediction).",
             fontsize=9.5, color="#4a565e")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    print(f"preview written to {out}")


if __name__ == "__main__":
    main()
