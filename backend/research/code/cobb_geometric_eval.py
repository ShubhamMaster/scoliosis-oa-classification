"""E4a: evaluate the weights-free geometric Cobb estimator against ground truth.

Runs the exact serving path (preprocess -> estimate_geometric) on every image of
a split that has angles.csv, and compares the estimate with the major Cobb angle.

    python cobb_geometric_eval.py --split ../data/spinal_ai/test --tag e4_geometric_spinal_ai_test

Outputs results/<tag>/report.json and per-image predictions.csv.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

from common import RESULTS_DIR, classification_metrics, regression_metrics, save_json
from app.ml.cobb import estimate_geometric  # noqa: E402
from app.ml.grading import SCOLIOSIS_SCALE, severity_for_angle  # noqa: E402
from app.ml.preprocess import preprocess  # noqa: E402

BANDS = SCOLIOSIS_SCALE.class_names


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, type=Path)
    ap.add_argument("--image-size", type=int, default=320)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    out = RESULTS_DIR / args.tag
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(args.split / "angles.csv", newline="", encoding="utf-8") as f:
        gt = list(csv.DictReader(f))
    if args.limit:
        gt = gt[: args.limit]

    t0 = time.perf_counter()
    for i, row in enumerate(gt):
        path = args.split / row["band"] / row["filename"]
        raw = path.read_bytes()
        prep = preprocess(raw, size=args.image_size)
        est = estimate_geometric(prep.display_gray)
        rows.append({"filename": row["filename"], "gt_angle": float(row["angle_deg"]),
                     "gt_band": row["band"], "pred_angle": est.angle_deg,
                     "pred_band": severity_for_angle(est.angle_deg).code,
                     "confidence": est.confidence, "notes": "; ".join(est.notes)})
        if (i + 1) % 500 == 0:
            print(f"{i+1}/{len(gt)}", flush=True)
    elapsed = time.perf_counter() - t0

    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    y = np.array([r["gt_angle"] for r in rows])
    p = np.array([r["pred_angle"] for r in rows])
    conf = np.array([r["confidence"] for r in rows])
    yb = np.array([BANDS.index(r["gt_band"]) for r in rows])
    pb = np.array([BANDS.index(r["pred_band"]) for r in rows])

    report = {"tag": args.tag, "split": str(args.split), "image_size": args.image_size,
              "n": len(rows), "seconds_per_image": elapsed / len(rows),
              "regression": regression_metrics(y, p),
              "band_classification": classification_metrics(yb, pb, class_names=BANDS),
              "binary_scoliosis_ge10": classification_metrics((y >= 10).astype(int), (p >= 10).astype(int),
                                                              class_names=["lt10", "ge10"]),
              "by_confidence": {}}
    for lo, hi in [(0.0, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]:
        m = (conf >= lo) & (conf < hi)
        if m.sum():
            report["by_confidence"][f"{lo:.1f}-{min(hi,1.0):.1f}"] = {
                "n": int(m.sum()), "mae": float(np.abs(p[m] - y[m]).mean()),
                "band_acc": float((pb[m] == yb[m]).mean())}
    for band in BANDS:
        m = yb == BANDS.index(band)
        if m.sum():
            report.setdefault("by_gt_band", {})[band] = {"n": int(m.sum()),
                                                        "mae": float(np.abs(p[m] - y[m]).mean()),
                                                        "bias": float((p[m] - y[m]).mean())}
    save_json(report, out / "report.json")
    print(f"n={len(rows)} MAE={report['regression']['mae']:.2f} RMSE={report['regression']['rmse']:.2f} "
          f"within5={report['regression']['within_5deg']:.3f} r={report['regression']['pearson_r']:.3f} "
          f"band_acc={report['band_classification']['accuracy']:.3f} "
          f"qwk={report['band_classification']['quadratic_kappa']:.3f} "
          f"ge10_bacc={report['binary_scoliosis_ge10']['balanced_accuracy']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
