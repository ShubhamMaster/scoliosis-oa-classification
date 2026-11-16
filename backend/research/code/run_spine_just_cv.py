"""E3: 5-fold cross-validation on the JUST spine dataset (3-class), sequential on CPU.

    python run_spine_just_cv.py --backbones resnet50 densenet121 --image-size 320 --epochs 25

Each (backbone, fold) run writes results/e3_spine_just/<backbone>_fold<k>/report.json.
After all folds, aggregate.py pools the per-fold test predictions.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from common import DATA_DIR, RESULTS_DIR

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", default=["resnet50", "densenet121"])
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--image-size", type=int, default=320)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    for backbone in args.backbones:
        for k in args.folds:
            tag = f"e3_spine_just/{backbone}_fold{k}"
            if (RESULTS_DIR / tag / "report.json").exists():
                print("skip (done):", tag)
                continue
            cmd = [sys.executable, "-X", "utf8", str(HERE / "train_classifier.py"),
                   "--task", "spine_just3", "--data", str(DATA_DIR / "spine_just" / f"fold{k}"),
                   "--backbone", backbone, "--image-size", str(args.image_size),
                   "--epochs", str(args.epochs), "--warmup-epochs", "3", "--batch-size", str(args.batch_size),
                   "--patience", "8", "--seed", str(args.seed), "--workers", "4", "--tag", tag]
            print(">>", " ".join(cmd), flush=True)
            subprocess.run(cmd, check=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
