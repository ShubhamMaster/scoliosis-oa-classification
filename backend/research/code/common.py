"""Shared utilities for every experiment script: seeding, metrics, result I/O.

All metrics are computed with scikit-learn so the numbers in the paper are
reproducible by anyone with the saved prediction files.
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

CODE_DIR = Path(__file__).resolve().parent
EXP_DIR = CODE_DIR.parent                      # backend/research
# Both can be pointed elsewhere, e.g. at an existing experiments folder:
#   ORTHOSCAN_DATA_DIR=E:/.../03_experiments/data  ORTHOSCAN_RESULTS_DIR=E:/.../03_experiments/results
DATA_DIR = Path(os.environ.get("ORTHOSCAN_DATA_DIR", EXP_DIR / "data"))          # datasets + prepared splits
RESULTS_DIR = Path(os.environ.get("ORTHOSCAN_RESULTS_DIR", EXP_DIR / "results"))  # checkpoints, reports, predictions
# The experiments import the *serving* code (`app.ml.*`, `ml.dataset`) directly, so the
# paper always describes exactly what the API runs. In the Colab zip the same code is
# unpacked to code/orthoscan/, which takes precedence when present.
_COLAB_SNAPSHOT = CODE_DIR / "orthoscan"
ORTHOSCAN_DIR = _COLAB_SNAPSHOT if _COLAB_SNAPSHOT.is_dir() else EXP_DIR.parent
# Figures/tables: the Colab notebook zips /content/07_figures_tables; locally they go to research/figures.
FIGURES_DIR = EXP_DIR.parent / "07_figures_tables" if _COLAB_SNAPSHOT.is_dir() else EXP_DIR / "figures"

# Make the snapshot of the OrthoScan backend importable as `app` and `ml`.
if str(ORTHOSCAN_DIR) not in sys.path:
    sys.path.insert(0, str(ORTHOSCAN_DIR))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """Standard ECE on the top-1 confidence."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def classification_metrics(y_true, y_pred, probs=None, class_names=None) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(class_names) if class_names else int(max(y_true.max(), y_pred.max()) + 1)
    labels = list(range(n))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    out = {
        "samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
        "quadratic_kappa": float(cohen_kappa_score(y_true, y_pred, weights="quadratic", labels=labels)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "per_class": [
            {
                "class": class_names[i] if class_names else str(i),
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(s[i]),
            }
            for i in labels
        ],
    }
    if n > 2:
        # adjacent-grade accuracy: off by at most one grade (ordinal scales)
        out["within_one_grade"] = float((np.abs(y_true - y_pred) <= 1).mean())
    if probs is not None:
        probs = np.asarray(probs)
        out["ece"] = expected_calibration_error(probs, y_true)
        out["mean_confidence"] = float(probs.max(axis=1).mean())
        try:
            if n == 2:
                out["auc"] = float(roc_auc_score(y_true, probs[:, 1]))
            else:
                out["auc_ovr_macro"] = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
        except ValueError:
            pass
    return out


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    ae = np.abs(err)
    denom = np.abs(y_true) + np.abs(y_pred)
    smape = float(np.mean(2 * ae / np.where(denom == 0, 1, denom)) * 100)
    return {
        "samples": int(len(y_true)),
        "mae": float(ae.mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "median_ae": float(np.median(ae)),
        "within_5deg": float((ae <= 5).mean()),
        "within_10deg": float((ae <= 10).mean()),
        "bias": float(err.mean()),
        "smape": smape,
        "pearson_r": float(np.corrcoef(y_true, y_pred)[0, 1]) if len(y_true) > 2 else None,
    }


def save_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class Stopwatch:
    def __init__(self) -> None:
        self.t0 = time.perf_counter()

    def minutes(self) -> float:
        return (time.perf_counter() - self.t0) / 60.0
