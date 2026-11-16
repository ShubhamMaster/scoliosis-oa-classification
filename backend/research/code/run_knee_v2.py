"""Phase 3: stronger knee networks (higher resolution, modern backbones) for a better KL grade.

Why these changes (each is a standard, independently motivated improvement — none is tuned on
the test split):
  * 384 px input instead of 224 px: osteophytes and joint-space width are fine detail.
  * ConvNeXt / EfficientNetV2 trunks instead of DenseNet-121 / ResNet-50.
  * balanced sampler WITHOUT loss re-weighting — the best configuration in the paper's ablation.
  * weight EMA, mixed precision, mirrored test-time averaging, checkpoint chosen on validation accuracy.
  * a light distance-weighted ordinal penalty on some runs for ensemble diversity.

Every run saves per-image validation and test probabilities, so `select_knee_ensemble.py` can
build the final ensemble on the VALIDATION split and report the test split exactly once.

    python run_knee_v2.py            # all runs, resumable (finished runs are skipped)
    python run_knee_v2.py --list     # print the plan
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from common import DATA_DIR, RESULTS_DIR

HERE = Path(__file__).resolve().parent
PY = [sys.executable, "-X", "utf8"]
DRIVE_DIR = Path("/content/drive/MyDrive/OrthoScan")  # Colab only
GROUP = "e11_knee_v2"

RECIPE = ["--task", "knee", "--image-size", "384", "--epochs", "30", "--warmup-epochs", "2",
          "--patience", "8", "--label-smoothing", "0.1", "--no-class-weights",
          "--amp", "--ema-decay", "0.999", "--tta-hflip", "--select-metric", "acc"]
CONVNEXT = ["--lr", "1e-4", "--head-lr", "1e-3", "--weight-decay", "0.05"]

# (tag, typical T4 minutes, extra args) — ordered so the most valuable runs finish first.
PLAN = [
    ("convnext_tiny_384_s0", 40, ["--backbone", "convnext_tiny", "--batch-size", "32", "--seed", "0", *CONVNEXT]),
    ("efficientnet_v2_s_384_s0", 45, ["--backbone", "efficientnet_v2_s", "--batch-size", "32", "--seed", "0",
                                      "--lr", "3e-4", "--weight-decay", "1e-4"]),
    ("convnext_tiny_384_s1", 40, ["--backbone", "convnext_tiny", "--batch-size", "32", "--seed", "1", *CONVNEXT]),
    ("convnext_small_384_s0", 75, ["--backbone", "convnext_small", "--batch-size", "16", "--seed", "0", *CONVNEXT]),
    ("densenet121_384_s0", 40, ["--backbone", "densenet121", "--batch-size", "32", "--seed", "0",
                                "--lr", "3e-4", "--weight-decay", "1e-4"]),
    ("convnext_tiny_384_ordinal_s2", 40, ["--backbone", "convnext_tiny", "--batch-size", "32", "--seed", "2",
                                          "--ordinal-weight", "0.25", *CONVNEXT]),
]


def done(tag: str) -> bool:
    return (RESULTS_DIR / GROUP / tag / "report.json").exists()


def save_to_drive() -> None:
    """Zip only the phase-3 folder (small enough to download) after every finished run."""
    if DRIVE_DIR.is_dir():
        shutil.make_archive(str(DRIVE_DIR / "results_knee_v2"), "zip", str(RESULTS_DIR.parent), f"results/{GROUP}")
        print("saved results_knee_v2.zip to Drive", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="run only these tags")
    ap.add_argument("--smoke", action="store_true", help="1 epoch on a handful of images (code check)")
    args = ap.parse_args()

    if args.list:
        for tag, minutes, _ in PLAN:
            print(f"{'done' if done(tag) else 'todo'}  {tag:32s} ~{minutes} min")
        return 0

    import torch

    gpu = torch.cuda.is_available()
    extra = ["--cache", "--workers", "2"] if gpu else ["--workers", "0"]
    if args.smoke:
        extra += ["--epochs", "1", "--warmup-epochs", "0", "--max-train", "40", "--max-val", "20"]

    for tag, _minutes, run_args in PLAN:
        if args.only and tag not in args.only:
            continue
        if done(tag):
            print(f"skip {tag} (done)", flush=True)
            continue
        cmd = PY + [str(HERE / "train_classifier.py"), "--tag", f"{GROUP}/{tag}",
                    "--data", str(DATA_DIR / "knee"), *RECIPE, *run_args, *extra]
        print("RUN", " ".join(cmd), flush=True)
        rc = subprocess.run(cmd, cwd=HERE).returncode
        print(f"EXIT {rc} {tag}", flush=True)
        save_to_drive()
    print("=== knee v2 done ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
