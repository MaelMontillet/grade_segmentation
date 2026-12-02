"""
Figures of a grade-segmentation run (matplotlib, saved as PNG and logged to
MLflow by `train_grade`).

    learning_curves     loss, learning rate, validation macro metrics per epoch
    per_class_curves    validation F-score of each class per epoch
    confusion_figure    row-normalised confusion matrix (= recall per class)
    metrics_table       per-class IoU / F-score / precision / recall
    mask_comparison     annotation vs prediction of one slide (challenge colours)
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import annotations as ann  # noqa: E402

# validated categorical palette, fixed order (light mode)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2",
          "#ec4647"]
BLUES = LinearSegmentedColormap.from_list(
    "blue_seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
UNANNOTATED_RGB = (235, 235, 235)
MACRO = ("mFscore", "mIoU", "mPrecision", "mRecall")


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _best_line(ax, best_epoch):
    if best_epoch is not None and best_epoch >= 0:
        ax.axvline(best_epoch, color=MUTED, linewidth=1, linestyle="--")


def learning_curves(history, best_epoch=None):
    """history: DataFrame with epoch, loss, lr and the validation macro metrics."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    e = history["epoch"]
    ax = axes[0]
    ax.plot(e, history["loss"], color=SERIES[0], linewidth=2)
    ax.set_title("Training loss", color=TEXT, fontsize=10, loc="left")
    ax = axes[1]
    ax.plot(e, history["lr"], color=SERIES[0], linewidth=2)
    ax.set_title("Learning rate (OneCycle)", color=TEXT, fontsize=10, loc="left")
    ax = axes[2]
    for i, m in enumerate(MACRO):
        if m in history:
            ax.plot(e, history[m], color=SERIES[i], linewidth=2, label=m)
    ax.set_ylim(0, 1)
    ax.set_title("Validation, macro over the 5 classes", color=TEXT, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    for ax in axes:
        _style(ax)
        ax.set_xlabel("epoch", color=MUTED, fontsize=8)
        _best_line(ax, best_epoch)
    return fig


def per_class_curves(history, metric="Fscore", best_epoch=None):
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for i, c in enumerate(ann.CLASSES):
        col = f"{metric}/{c}"
        if col in history:
            ax.plot(history["epoch"], history[col], color=SERIES[i], linewidth=2, label=c)
    ax.set_ylim(0, 1)
    ax.set_xlabel("epoch", color=MUTED, fontsize=8)
    ax.set_title(f"Validation {metric} per class", color=TEXT, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper center",
              bbox_to_anchor=(0.5, -0.15))
    _style(ax)
    _best_line(ax, best_epoch)
    return fig


def confusion_figure(conf, title="Validation confusion (rows: annotation)"):
    conf = np.asarray(conf, np.float64)
    rows = conf.sum(1, keepdims=True)
    norm = np.divide(conf, rows, out=np.zeros_like(conf), where=rows > 0)
    fig, ax = plt.subplots(figsize=(6.5, 5.5), constrained_layout=True)
    im = ax.imshow(norm, cmap=BLUES, vmin=0, vmax=1)
    n = len(ann.CLASSES)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{100 * norm[i, j]:.0f}%\n{int(conf[i, j]):,}", ha="center",
                    va="center", fontsize=7, color="white" if norm[i, j] > 0.6 else TEXT)
    ax.set_xticks(range(n), ann.CLASSES, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(n), ann.CLASSES, fontsize=8)
    ax.set_xlabel("prediction", color=MUTED, fontsize=8)
    ax.set_ylabel("annotation", color=MUTED, fontsize=8)
    ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    fig.colorbar(im, ax=ax, fraction=0.046, label="share of the row")
    return fig


def metrics_table(per_class, title="Validation per class (best epoch)"):
    cols = ["IoU", "Fscore", "Precision", "Recall"]
    vals = per_class[cols].to_numpy(np.float64)
    vals = np.vstack([vals, vals.mean(0, keepdims=True)])
    labels = list(per_class.index) + ["macro mean"]
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    ax.imshow(vals, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            ax.text(j, i, f"{vals[i, j]:.3f}", ha="center", va="center", fontsize=8,
                    color="white" if vals[i, j] > 0.6 else TEXT)
    ax.axhline(len(per_class) - 0.5, color="white", linewidth=3)
    ax.set_xticks(range(len(cols)), cols, fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    return fig


def _rgb(labels):
    pal = np.vstack([ann.PALETTE_BGR[:, ::-1], np.array(UNANNOTATED_RGB, np.uint8)])
    idx = np.where(labels == ann.UNANNOTATED, len(ann.CLASSES), labels)
    return pal[idx]


def mask_comparison(gt, pred, title=""):
    """gt (unannotated = 255) and pred on the same grid, challenge colours."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    shown = np.where(gt == ann.UNANNOTATED, ann.UNANNOTATED, pred)
    for ax, img, t in zip(axes, (gt, pred, shown),
                          ("Annotation", "Prediction", "Prediction on annotated pixels")):
        ax.imshow(_rgb(img), interpolation="nearest")
        ax.set_title(t, color=TEXT, fontsize=10, loc="left")
        ax.axis("off")
    handles = [Patch(color=np.array(ann.PALETTE_BGR[i, ::-1]) / 255, label=c)
               for i, c in enumerate(ann.CLASSES)]
    handles.append(Patch(color=np.array(UNANNOTATED_RGB) / 255, label="not annotated"))
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.06))
    if title:
        fig.suptitle(title, color=TEXT, fontsize=10, x=0.01, ha="left")
    return fig
