"""Install the paper's trained networks into `weights/` in the serving format.

The Colab experiments (`research/`, notebook `OrthoScan_Colab.ipynb`) save one
`best.pt` per run. The API expects one checkpoint per branch with the metadata
described in `app/ml/registry.py`. This script converts the runs the paper
reports for the deployed system:

    knee          e1_knee/densenet121_s0                  DenseNet-121, 224 px, KL 0-4
    spine         e4_spinal_ai/resnet50_bands_angle       ResNet-50, 320 px, 4 Cobb bands + angle head
    spine_detect  e3_spine_just/densenet121_fold0         DenseNet-121, 320 px, normal/scoliosis/spondylolisthesis
    router        e5_router/mobilenetv3                   MobileNetV3-small, 224 px, spine vs knee

Usage:
    python scripts/install_weights.py --results "E:/.../03_experiments/results"
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

BACKEND_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_ROOT))

from app.ml.registry import CHECKPOINT_NAMES, KNEE_ENSEMBLE_DIR  # noqa: E402

RUNS = {
    "knee": "e1_knee/densenet121_s0",
    "spine": "e4_spinal_ai/resnet50_bands_angle",
    "spine_detect": "e3_spine_just/densenet121_fold0",
    "router": "e5_router/mobilenetv3",
}

# Paper section VI-B, ENS-C: soft vote over all nine trained knee networks. The reference
# model (densenet121_s0) is the primary `knee` checkpoint; the other eight are installed here.
KNEE_ENSEMBLE_RUNS = [
    "e1_knee/densenet121_s1",
    "e1_knee/densenet121_s2",
    "e1_knee/resnet50_s0",
    "e1_knee/efficientnet_b0_s0",
    "e2_knee_ablation/densenet121_plain",
    "e2_knee_ablation/densenet121_no_class_weights",
    "e2_knee_ablation/densenet121_no_balanced_sampler",
    "e2_knee_ablation/densenet121_no_label_smoothing",
]
ENSEMBLE_REPORT_KEY = "ENS-C (9 models)"

DATASETS = {
    "knee": {
        "name": "K1 - Chen et al. 2018 (OAI knee crops)",
        "split": "5,778 train / 826 val / 1,656 test",
        "licence": "CC BY 4.0",
    },
    "spine": {
        "name": "S2 - Spinal-AI2024 (synthetic AP spine radiographs)",
        "split": "4,000-image stratified training subset; subset 4 val; subset 5 test (4,000)",
        "note": "Synthetic: angle results are not comparable with real AASCE radiographs.",
    },
    "spine_detect": {
        "name": "S1 - Fraiwan et al. (JUST) real spinal radiographs",
        "split": "5-fold stratified CV, fold 0 deployed",
        "note": "338 images, one hospital, detection labels only (no angles).",
    },
    "router": {
        "name": "Router set - S1 + S2 spine images vs K1 knee crops",
        "split": "70/15/15",
    },
}

KEEP = (
    "samples", "accuracy", "balanced_accuracy", "macro_f1", "quadratic_kappa",
    "within_one_grade", "ece", "auc_ovr_macro", "auc",
)


def knee_output_metrics(probs: np.ndarray, y_true: np.ndarray) -> dict:
    """Held-out accuracy of the coarser knee outputs derived from the reported KL grade."""
    pred = probs.argmax(axis=1)
    group = lambda a: np.where(a <= 1, 0, a - 1)  # noqa: E731  KL0-1 | KL2 | KL3 | KL4
    oa_true, oa_pred = y_true >= 2, pred >= 2
    return {
        "severity_group_accuracy": round(float((group(pred) == group(y_true)).mean()), 4),
        "oa_detection_accuracy": round(float((oa_pred == oa_true).mean()), 4),
        "oa_detection_sensitivity": round(float((oa_pred & oa_true).sum() / max(1, oa_true.sum())), 4),
        "oa_detection_specificity": round(float((~oa_pred & ~oa_true).sum() / max(1, (~oa_true).sum())), 4),
    }


def spine_output_metrics(run_dir: Path, report: dict) -> dict:
    """Band accuracy when the band is read off the regressed angle, plus the angle error model."""
    out: dict = {}
    for split in ("val", "test"):
        path = run_dir / f"{split}_predictions.npz"
        if not path.exists():
            continue
        z = np.load(path)
        band = np.digitize(z["angle_pred"], [10.0, 25.0, 40.0])
        out[f"band_from_angle_accuracy_{split}"] = round(float((band == z["y_true"]).mean()), 4)
        out[f"band_from_class_head_accuracy_{split}"] = round(float((z["y_pred"] == z["y_true"]).mean()), 4)
    val_angle = (report.get("val") or {}).get("angle") or {}
    if "rmse" in val_angle:
        out["angle_val_rmse"] = round(float(val_angle["rmse"]), 3)
    return out


def metrics_from(report: dict) -> dict:
    test = report.get("test") or report.get("val") or {}
    out = {k: round(float(test[k]), 4) for k in KEEP if k in test}
    out["samples"] = int(test.get("samples", 0))
    out["evaluated_on"] = "test" if "test" in report else "val"
    if "per_class" in test:
        out["per_class_recall"] = {c["class"]: round(c["recall"], 4) for c in test["per_class"]}
    if "confusion_matrix" in test:
        out["confusion_matrix"] = test["confusion_matrix"]
    angle = test.get("angle")
    if angle:
        out["angle_mae_deg"] = round(angle["mae"], 2)
        for key in ("rmse", "median_ae", "within_5deg", "within_10deg", "bias", "pearson_r"):
            if key in angle and angle[key] is not None:
                out[f"angle_{key}"] = round(angle[key], 4)
    return out


def convert(key: str, results: Path, out_dir: Path, summary: dict) -> Path:
    run = RUNS[key]
    source = results / run / "best.pt"
    report = json.loads((results / run / "report.json").read_text(encoding="utf-8"))
    ck = torch.load(source, map_location="cpu", weights_only=False)

    metrics = metrics_from(report)
    if key == "spine_detect" and "e3_pooled_densenet121" in summary:
        pooled = summary["e3_pooled_densenet121"]["pooled"]
        metrics["pooled_5fold"] = {
            k: round(float(pooled[k]), 4)
            for k in ("samples", "accuracy", "balanced_accuracy", "macro_f1", "auc_ovr_macro", "ece")
            if k in pooled
        }

    if key == "knee":
        z = np.load(results / run / "test_predictions.npz")
        metrics.update(knee_output_metrics(z["probs"], z["y_true"]))
    if key == "spine":
        metrics.update(spine_output_metrics(results / run, report))

    payload = {
        "branch": key,
        "backbone": ck["backbone"],
        "class_codes": ck["class_codes"],
        "state_dict": ck["state_dict"],
        "image_size": int(ck["image_size"]),
        "with_angle_head": any(k.startswith("angle_head.") for k in ck["state_dict"]),
        "tta_hflip": bool(ck.get("tta_hflip", False)),
        "metrics": metrics,
        "trained_at": datetime.fromtimestamp(source.stat().st_mtime, tz=timezone.utc).isoformat(),
        "dataset": {**DATASETS[key], "distribution": report.get("train_distribution")},
        "args": ck.get("args", {}),
        "best_epoch": ck.get("best_epoch"),
        "source_run": run,
    }
    target = out_dir / CHECKPOINT_NAMES[key]
    torch.save(payload, target)
    return target


ENSEMBLE = {
    "name": "ENS-C",
    "description": "Soft vote (mean of class probabilities) over the nine trained knee networks",
}


def use_selected_knee_ensemble(results: Path) -> bool:
    """If `select_knee_ensemble.py` has run, serve its validation-selected ensemble instead of ENS-C."""
    path = results / "e12_knee_selection" / "report.json"
    if not path.exists():
        return False
    members = json.loads(path.read_text(encoding="utf-8"))["members"]
    RUNS["knee"] = members[0]                 # best single network on validation: Grad-CAM primary
    KNEE_ENSEMBLE_RUNS[:] = members[1:]
    ENSEMBLE["name"] = "Validation-selected ensemble"
    ENSEMBLE["description"] = (
        f"Soft vote over {len(members)} knee networks chosen by greedy forward selection on the "
        "validation split; the test split was evaluated once"
    )
    print(f"knee: using the validation-selected ensemble ({len(members)} networks)")
    return True


def install_knee_ensemble(results: Path, out_dir: Path) -> None:
    """Write the eight extra ENS-C members and the ensemble's published test metrics."""
    target_dir = out_dir / KNEE_ENSEMBLE_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    for stale in target_dir.glob("*.pt"):
        stale.unlink()

    for run in KNEE_ENSEMBLE_RUNS:
        source = results / run / "best.pt"
        if not source.exists():
            raise SystemExit(f"Ensemble member missing: {source}")
        ck = torch.load(source, map_location="cpu", weights_only=False)
        report = json.loads((results / run / "report.json").read_text(encoding="utf-8"))
        name = run.replace("/", "__") + ".pt"
        torch.save(
            {
                "branch": "knee",
                "backbone": ck["backbone"],
                "class_codes": ck["class_codes"],
                "state_dict": ck["state_dict"],
                "image_size": int(ck["image_size"]),
                "tta_hflip": bool(ck.get("tta_hflip", False)),
                "metrics": metrics_from(report),
                "source_run": run,
            },
            target_dir / name,
        )
        print(f"  member {run:52s} -> {KNEE_ENSEMBLE_DIR}/{name}")
    if not KNEE_ENSEMBLE_RUNS:
        print("  (single-network selection: no extra members)")

    metrics: dict = {}
    stats_path = results / "e9_ensemble_stats" / "report.json"
    if ENSEMBLE["name"] == "ENS-C" and stats_path.exists():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        entry = stats.get("ensembles", {}).get(ENSEMBLE_REPORT_KEY, {})
        argmax = entry.get("argmax", {})
        metrics = {k: round(float(argmax[k]), 4) for k in KEEP if k in argmax}
        if "per_class" in argmax:
            metrics["per_class_recall"] = {c["class"]: round(c["recall"], 4) for c in argmax["per_class"]}
        metrics["evaluated_on"] = "test"
    selection_path = results / "e12_knee_selection" / "report.json"
    if ENSEMBLE["name"] != "ENS-C" and selection_path.exists():
        selected = json.loads(selection_path.read_text(encoding="utf-8"))["selected"]["test"]
        metrics = {k: round(float(selected[k]), 4) for k in KEEP if k in selected}
        metrics["per_class_recall"] = {k: round(float(v), 4) for k, v in selected.get("per_class_recall", {}).items()}
        metrics["evaluated_on"] = "test"
    # Soft-vote the saved per-image test probabilities of all nine networks (the paper's ENS-C)
    # to get the accuracy of the coarser outputs the app reports.
    saved = [np.load(results / run / "test_predictions.npz") for run in [RUNS["knee"], *KNEE_ENSEMBLE_RUNS]]
    mean_probs = np.mean([z["probs"] for z in saved], axis=0)
    y_true = saved[0]["y_true"]
    metrics.setdefault("accuracy", round(float((mean_probs.argmax(1) == y_true).mean()), 4))
    metrics.setdefault("within_one_grade", round(float((np.abs(mean_probs.argmax(1) - y_true) <= 1).mean()), 4))
    metrics.setdefault("samples", int(len(y_true)))
    metrics.setdefault("evaluated_on", "test")
    metrics.update(knee_output_metrics(mean_probs, y_true))
    (target_dir / "ensemble.json").write_text(
        json.dumps(
            {
                "name": ENSEMBLE["name"],
                "description": ENSEMBLE["description"],
                "members": [RUNS["knee"], *KNEE_ENSEMBLE_RUNS],
                "metrics": metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"  ensemble metrics: {metrics.get('accuracy')} accuracy, {metrics.get('quadratic_kappa')} QWK")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--results", type=Path, required=True, help="03_experiments/results directory")
    parser.add_argument("--out", type=Path, default=BACKEND_ROOT / "weights")
    parser.add_argument("--paper-ensemble", action="store_true",
                        help="serve the paper's nine-network ENS-C even if a validation-selected ensemble exists")
    parser.add_argument("--no-knee-ensemble", action="store_true",
                        help="skip the eight extra knee networks of the ENS-C ensemble (~320 MB)")
    args = parser.parse_args()

    if not args.paper_ensemble:
        use_selected_knee_ensemble(args.results)
    summary_path = args.results / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    args.out.mkdir(parents=True, exist_ok=True)

    for key in RUNS:
        target = convert(key, args.results, args.out, summary)
        print(f"{key:13s} <- {RUNS[key]:42s} -> {target.name} ({target.stat().st_size / 1e6:.1f} MB)")
    if not args.no_knee_ensemble:
        install_knee_ensemble(args.results, args.out)
    print(f"\nInstalled into {args.out}. Restart the API to serve the trained weights.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
