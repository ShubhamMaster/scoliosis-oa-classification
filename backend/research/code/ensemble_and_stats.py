"""E9: strengthen the knee results from the SAVED test predictions (no new training).

Everything here is decided a priori (no model selection on the test set):
  * Soft-vote ensembles over fixed, pre-declared sets of runs:
      ENS-A  = the three DenseNet-121 seeds (same architecture, seed ensemble)
      ENS-B  = all five E1 runs (3 x DenseNet-121, ResNet-50, EfficientNet-B0)
      ENS-C  = all nine knee runs (E1 + the four E2 ablation variants)
  * Ordinal decoding: instead of argmax, predict round(sum_k k * p_k) — uses the
    ordinal nature of KL grades; applied to every model and ensemble.
  * Bootstrap 95% confidence intervals (2,000 resamples of the test set) for
    accuracy, balanced accuracy and quadratic kappa.
  * McNemar exact tests (paired, same test images) between the full recipe and
    each ablation variant, and between the single model and the ensembles.
  * Reliability diagrams (DenseNet-121 seed 0 vs ENS-B).
Also bootstraps the pooled spine CV metrics.

Writes results/e9_ensemble_stats/report.json and 07_figures_tables/fig_reliability.pdf
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from common import FIGURES_DIR, EXP_DIR, RESULTS_DIR, classification_metrics, save_json

KNEE = ["kl0", "kl1", "kl2", "kl3", "kl4"]
E1 = ["e1_knee/densenet121_s0", "e1_knee/densenet121_s1", "e1_knee/densenet121_s2",
      "e1_knee/resnet50_s0", "e1_knee/efficientnet_b0_s0"]
E2 = ["e2_knee_ablation/densenet121_plain", "e2_knee_ablation/densenet121_no_class_weights",
      "e2_knee_ablation/densenet121_no_balanced_sampler", "e2_knee_ablation/densenet121_no_label_smoothing"]
ENSEMBLES = {"ENS-A (3 DenseNet seeds)": E1[:3], "ENS-B (5 E1 models)": E1, "ENS-C (9 models)": E1 + E2}
RNG = np.random.default_rng(0)
B = 2000


def load(tag):
    d = np.load(RESULTS_DIR / tag / "test_predictions.npz", allow_pickle=True)
    return d["y_true"], d["probs"], [Path(p).name for p in d["paths"]]


def ordinal_decode(probs):
    return np.rint(probs @ np.arange(probs.shape[1])).astype(int)


def bootstrap(y, pred, probs=None):
    n = len(y)
    stats = {"accuracy": [], "balanced_accuracy": [], "quadratic_kappa": []}
    for _ in range(B):
        idx = RNG.integers(0, n, n)
        m = classification_metrics(y[idx], pred[idx], None, KNEE if probs is not None else None)
        for k in stats:
            stats[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in stats.items()}


def mcnemar(y, pred_a, pred_b):
    """Exact McNemar test on discordant pairs (a right & b wrong vs a wrong & b right)."""
    a_right = pred_a == y
    b_right = pred_b == y
    n01 = int((a_right & ~b_right).sum())
    n10 = int((~a_right & b_right).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"a_right_b_wrong": n01, "a_wrong_b_right": n10, "p_value": float(p)}


def main():
    y0, _, names0 = load(E1[0])
    probs = {}
    for tag in E1 + E2:
        y, p, names = load(tag)
        assert names == names0 and (y == y0).all(), f"test order differs for {tag}"
        probs[tag] = p
    y = y0

    report = {"n_test": int(len(y)), "models": {}, "ensembles": {}, "mcnemar": {}, "bootstrap_B": B}
    for tag, p in probs.items():
        am = classification_metrics(y, p.argmax(1), p, KNEE)
        om = classification_metrics(y, ordinal_decode(p), p, KNEE)
        report["models"][tag] = {"argmax": am, "ordinal": om}
        print(f"{tag:<55} argmax acc {am['accuracy']:.3f} bacc {am['balanced_accuracy']:.3f} qwk {am['quadratic_kappa']:.3f} | "
              f"ordinal acc {om['accuracy']:.3f} bacc {om['balanced_accuracy']:.3f} qwk {om['quadratic_kappa']:.3f}")

    ens_probs = {}
    for name, tags in ENSEMBLES.items():
        p = np.mean([probs[t] for t in tags], axis=0)
        ens_probs[name] = p
        am = classification_metrics(y, p.argmax(1), p, KNEE)
        om = classification_metrics(y, ordinal_decode(p), p, KNEE)
        report["ensembles"][name] = {"members": tags, "argmax": am, "ordinal": om,
                                     "ci_argmax": bootstrap(y, p.argmax(1), p),
                                     "ci_ordinal": bootstrap(y, ordinal_decode(p), p)}
        print(f"{name:<55} argmax acc {am['accuracy']:.3f} bacc {am['balanced_accuracy']:.3f} qwk {am['quadratic_kappa']:.3f} ece {am['ece']:.3f} | "
              f"ordinal acc {om['accuracy']:.3f} bacc {om['balanced_accuracy']:.3f} qwk {om['quadratic_kappa']:.3f}")

    # CIs for the single reference model
    p0 = probs[E1[0]]
    report["models"][E1[0]]["ci_argmax"] = bootstrap(y, p0.argmax(1), p0)
    report["models"][E1[0]]["ci_ordinal"] = bootstrap(y, ordinal_decode(p0), p0)

    # McNemar: full recipe (seed 0) vs each ablation; single model vs ensembles
    full = p0.argmax(1)
    for tag in E2:
        report["mcnemar"][f"full_vs_{tag.split('/')[-1]}"] = mcnemar(y, full, probs[tag].argmax(1))
    for name, p in ens_probs.items():
        report["mcnemar"][f"full_vs_{name}"] = mcnemar(y, full, p.argmax(1))
        report["mcnemar"][f"{name}_argmax_vs_ordinal"] = mcnemar(y, p.argmax(1), ordinal_decode(p))
    report["mcnemar"]["full_argmax_vs_ordinal"] = mcnemar(y, full, ordinal_decode(p0))
    for k, v in report["mcnemar"].items():
        print(f"McNemar {k:<60} {v['a_right_b_wrong']:4d} vs {v['a_wrong_b_right']:4d}  p={v['p_value']:.4f}")

    # pooled spine CV bootstrap
    for bb in ("densenet121", "resnet50"):
        ys, ps = [], []
        for k in range(5):
            d = np.load(RESULTS_DIR / f"e3_spine_just/{bb}_fold{k}" / "test_predictions.npz", allow_pickle=True)
            ys.append(d["y_true"]); ps.append(d["y_pred"])
        ys, ps = np.concatenate(ys), np.concatenate(ps)
        report[f"spine_pooled_ci_{bb}"] = bootstrap(ys, ps)
        # scoliosis sensitivity CI
        scol = ys == 1
        sens = []
        for _ in range(B):
            idx = RNG.integers(0, len(ys), len(ys))
            m = ys[idx] == 1
            sens.append(float((ps[idx][m] == 1).mean()) if m.any() else np.nan)
        report[f"spine_pooled_ci_{bb}"]["scoliosis_sensitivity"] = [float(np.nanpercentile(sens, 2.5)), float(np.nanpercentile(sens, 97.5))]
        print(bb, "spine pooled CI", report[f"spine_pooled_ci_{bb}"])

    # reliability diagram
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.9), sharey=True)
    for ax, (title, p) in zip(axes, [("DenseNet-121 (seed 0)", p0), ("ENS-B (5 models)", ens_probs["ENS-B (5 E1 models)"])]):
        conf = p.max(1); correct = (p.argmax(1) == y).astype(float)
        bins = np.linspace(0, 1, 11); mids, accs, cnts = [], [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum():
                mids.append((lo + hi) / 2); accs.append(correct[m].mean()); cnts.append(m.sum())
        ax.bar(mids, accs, width=0.1, color="tab:blue", alpha=0.75, edgecolor="black", lw=0.5)
        ax.plot([0, 1], [0, 1], "k--", lw=0.7)
        ece = classification_metrics(y, p.argmax(1), p, KNEE)["ece"]
        ax.set_title(f"{title}\nECE = {ece:.3f}", fontsize=7)
        ax.set_xlabel("confidence"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    axes[0].set_ylabel("accuracy")
    fig.tight_layout(pad=0.3)
    out = FIGURES_DIR
    fig.savefig(out / "fig_reliability.pdf"); fig.savefig(out / "fig_reliability.png", dpi=300)
    save_json(report, RESULTS_DIR / "e9_ensemble_stats" / "report.json")
    print("wrote report + fig_reliability")
    return 0


if __name__ == "__main__":
    sys.exit(main())
