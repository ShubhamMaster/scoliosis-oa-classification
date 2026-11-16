"""Generate paper figures from saved results (matplotlib, IEEE single-column sizes).

Figures are written to 07_figures_tables/ as PDF (vector, for LaTeX) and PNG.
Each figure is produced only if its inputs exist, so the script can be re-run
at any stage.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import FIGURES_DIR, EXP_DIR, RESULTS_DIR  # noqa: E402

FIG = FIGURES_DIR
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.fontsize": 7})
COL_W = 3.45  # IEEE column width in inches


def save(fig, name: str) -> None:
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=300)
    plt.close(fig)
    print("wrote", name)


def fig_geometric_cobb() -> None:
    p = RESULTS_DIR / "e4_geometric_spinal_ai_test" / "predictions.csv"
    if not p.exists():
        return
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    y = np.array([float(r["gt_angle"]) for r in rows]); x = np.array([float(r["pred_angle"]) for r in rows])
    c = np.array([float(r["confidence"]) for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(COL_W * 2, 2.4))
    sc = axes[0].scatter(y, x, c=c, s=3, cmap="viridis", alpha=0.6, linewidths=0)
    axes[0].plot([0, 90], [0, 90], "k--", lw=0.7)
    axes[0].set_xlabel("Ground-truth major Cobb angle (°)"); axes[0].set_ylabel("Geometric estimate (°)")
    for t in (10, 25, 40):
        axes[0].axvline(t, color="grey", lw=0.4, ls=":"); axes[0].axhline(t, color="grey", lw=0.4, ls=":")
    cb = fig.colorbar(sc, ax=axes[0], fraction=0.046, pad=0.02); cb.set_label("trace confidence")
    mean = (x + y) / 2; diff = x - y
    axes[1].scatter(mean, diff, s=3, alpha=0.5, linewidths=0, color="tab:blue")
    md, sd = diff.mean(), diff.std()
    for v, ls in ((md, "-"), (md + 1.96 * sd, "--"), (md - 1.96 * sd, "--")):
        axes[1].axhline(v, color="k", lw=0.7, ls=ls)
    axes[1].set_xlabel("Mean of estimate and ground truth (°)"); axes[1].set_ylabel("Estimate − ground truth (°)")
    axes[1].set_title(f"Bland–Altman: bias {md:+.1f}°, LoA ±{1.96*sd:.1f}°", fontsize=8)
    save(fig, "fig_geometric_cobb")


def fig_training_curves() -> None:
    runs = sorted(RESULTS_DIR.glob("e1_knee/*/history.json")) + sorted(RESULTS_DIR.glob("e3_spine_just/*fold0/history.json"))
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    for h in runs:
        hist = json.loads(h.read_text())
        ax.plot([e["epoch"] for e in hist], [e["val_bacc"] for e in hist], lw=0.9, label=h.parent.name)
    ax.set_xlabel("epoch"); ax.set_ylabel("validation balanced accuracy"); ax.legend(frameon=False)
    save(fig, "fig_training_curves")


def fig_confusion(tag: str, name: str, labels: list[str]) -> None:
    p = RESULTS_DIR / tag / "report.json"
    if not p.exists():
        return
    r = json.loads(p.read_text())
    cm = np.array(r["test"]["confusion_matrix"])
    norm = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(COL_W * 0.75, COL_W * 0.7))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels); ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    save(fig, name)


def fig_robustness() -> None:
    files = sorted(RESULTS_DIR.glob("*/*/robustness.csv"))
    if not files:
        return
    fig, ax = plt.subplots(figsize=(COL_W * 2, 2.3))
    for f in files:
        rows = list(csv.DictReader(open(f, encoding="utf-8")))
        labels = [f"{r['degradation']}\n{r['level']}" for r in rows]
        ax.plot(range(len(rows)), [float(r["balanced_accuracy"]) for r in rows], marker="o", ms=3, lw=0.9,
                label=f.parent.name)
    ax.set_xticks(range(len(rows))); ax.set_xticklabels(labels, fontsize=6)
    ax.set_ylabel("balanced accuracy"); ax.legend(frameon=False)
    save(fig, "fig_robustness")


def fig_pooled_cv_confusion() -> None:
    p = RESULTS_DIR / "summary.json"
    if not p.exists():
        return
    s = json.loads(p.read_text())
    for key, val in s.items():
        if key.startswith("e3_pooled_"):
            cm = np.array(val["pooled"]["confusion_matrix"]); labels = [c["class"] for c in val["pooled"]["per_class"]]
            norm = cm / cm.sum(1, keepdims=True).clip(min=1)
            fig, ax = plt.subplots(figsize=(COL_W * 0.75, COL_W * 0.7))
            ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
            for i in range(len(labels)):
                for j in range(len(labels)):
                    ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.2f}", ha="center", va="center", fontsize=6,
                            color="white" if norm[i, j] > 0.5 else "black")
            ax.set_xticks(range(len(labels))); ax.set_xticklabels([l[:6] for l in labels]); ax.set_yticks(range(len(labels))); ax.set_yticklabels([l[:6] for l in labels])
            ax.set_xlabel("predicted"); ax.set_ylabel("true")
            save(fig, f"fig_cm_{key}")


if __name__ == "__main__":
    fig_geometric_cobb()
    fig_training_curves()
    fig_confusion("e1_knee/densenet121_s0", "fig_cm_knee_densenet121", ["KL0", "KL1", "KL2", "KL3", "KL4"])
    fig_confusion("e4_spinal_ai/resnet50_bands_angle", "fig_cm_spinal_ai_bands", ["normal", "mild", "mod.", "severe"])
    fig_robustness()
    fig_pooled_cv_confusion()


# pipeline diagram lives in fig_pipeline.py (run separately)
