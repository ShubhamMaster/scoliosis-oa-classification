"""Choose the served knee ensemble on the VALIDATION split, then report the test split once.

Candidates: every finished knee run with saved validation and test probabilities
(e1_knee, e2_knee_ablation, e10_knee_ordinal, e11_knee_v2). Procedure, fixed in advance:

  1. rank single networks by validation accuracy;
  2. greedy forward selection: start from the best network, repeatedly add the network that
     most improves validation accuracy of the soft vote, stop when nothing improves;
  3. evaluate that ensemble on the test split (never used for any choice above).

Writes results/e12_knee_selection/report.json, which `scripts/install_weights.py` picks up.

    python select_knee_ensemble.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from common import RESULTS_DIR, classification_metrics, save_json

GROUPS = ("e1_knee", "e2_knee_ablation", "e10_knee_ordinal", "e11_knee_v2")
CODES = ["kl0", "kl1", "kl2", "kl3", "kl4"]
MAX_MEMBERS = 9


def coarse(probs: np.ndarray, y: np.ndarray) -> dict:
    pred = probs.argmax(1)
    group = lambda a: np.where(a <= 1, 0, a - 1)  # noqa: E731
    return {
        "severity_group_accuracy": float((group(pred) == group(y)).mean()),
        "oa_detection_accuracy": float(((pred >= 2) == (y >= 2)).mean()),
    }


def metrics(probs: np.ndarray, y: np.ndarray) -> dict:
    m = classification_metrics(y, probs.argmax(1), probs, CODES)
    keep = ("samples", "accuracy", "balanced_accuracy", "macro_f1", "quadratic_kappa",
            "within_one_grade", "ece", "auc_ovr_macro")
    out = {k: m[k] for k in keep if k in m}
    out["per_class_recall"] = {c["class"]: c["recall"] for c in m["per_class"]}
    out.update(coarse(probs, y))
    return out


def main() -> int:
    runs: dict[str, dict] = {}
    for group in GROUPS:
        for run_dir in sorted((RESULTS_DIR / group).glob("*")) if (RESULTS_DIR / group).is_dir() else []:
            files = [run_dir / f for f in ("val_predictions.npz", "test_predictions.npz", "best.pt", "report.json")]
            if not all(f.exists() for f in files):
                continue
            val, test = np.load(files[0]), np.load(files[1])
            if val["probs"].shape[1] != len(CODES):
                continue
            runs[f"{group}/{run_dir.name}"] = {"val": val["probs"], "test": test["probs"],
                                               "y_val": val["y_true"], "y_test": test["y_true"]}
    if not runs:
        print("no finished knee runs found under", RESULTS_DIR)
        return 1

    reference = next(iter(runs.values()))
    y_val, y_test = reference["y_val"], reference["y_test"]
    for tag, r in runs.items():
        # all runs must have scored the same images in the same order
        assert np.array_equal(r["y_val"], y_val) and np.array_equal(r["y_test"], y_test), tag

    def val_acc(tags: list[str]) -> float:
        return float((np.mean([runs[t]["val"] for t in tags], 0).argmax(1) == y_val).mean())

    ranked = sorted(runs, key=lambda t: val_acc([t]), reverse=True)
    chosen = [ranked[0]]
    best = val_acc(chosen)
    trace = [{"added": ranked[0], "val_accuracy": best}]
    while len(chosen) < MAX_MEMBERS:
        gains = [(val_acc(chosen + [t]), t) for t in ranked if t not in chosen]
        if not gains:
            break
        score, tag = max(gains)
        if score <= best + 1e-9:
            break
        chosen.append(tag)
        best = score
        trace.append({"added": tag, "val_accuracy": score})

    def both(tags: list[str]) -> dict:
        return {"val": metrics(np.mean([runs[t]["val"] for t in tags], 0), y_val),
                "test": metrics(np.mean([runs[t]["test"] for t in tags], 0), y_test)}

    report = {
        "procedure": "greedy forward selection on validation accuracy; test split evaluated once",
        "candidates": {t: {"val_accuracy": val_acc([t])} for t in ranked},
        "selection_trace": trace,
        "members": chosen,                      # members[0] is the best single network (Grad-CAM primary)
        "selected": both(chosen),
        "best_single": {"run": ranked[0], **both([ranked[0]])},
        "all_candidates_soft_vote": both(ranked),
    }
    if "--dry-run" not in sys.argv:
        save_json(report, RESULTS_DIR / "e12_knee_selection" / "report.json")

    for name, block in (("best single", report["best_single"]), ("selected ensemble", report["selected"]),
                        ("all candidates", report["all_candidates_soft_vote"])):
        t = block["test"]
        print(f"{name:18s} TEST exact KL {t['accuracy']:.4f} | within-1 {t['within_one_grade']:.4f} | "
              f"severity group {t['severity_group_accuracy']:.4f} | OA detection {t['oa_detection_accuracy']:.4f} | "
              f"QWK {t['quadratic_kappa']:.4f}   (val exact KL {block['val']['accuracy']:.4f})")
    print("members:", *chosen, sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
