"""Sequential orchestrator for every training run (CPU box: one job at a time).

Idempotent: a run whose results/<tag>/report.json exists is skipped, so the
script can be restarted at any time. Order:

  0. wait for the E3 JUST cross-validation (started separately) to finish
  1. E4b  spine severity bands + Cobb regression on Spinal-AI2024 (ResNet-50, 320 px)
  2. wait for the knee zip, verify + extract (prepare_knee.py)
  3. E1   knee KL grading: DenseNet-121, ResNet-50, EfficientNet-B0 (224 px, seed 0)
  4. E2   knee ablations on DenseNet-121: no class weights / no balanced sampler / no label smoothing
  5. E5   region router (MobileNetV3-small) on spine vs knee
  6. E1   extra seeds (1, 2) for the best knee backbone

Log: results/run_all.log
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from common import DATA_DIR, RESULTS_DIR

HERE = Path(__file__).resolve().parent
PY = [sys.executable, "-X", "utf8"]
LOG = RESULTS_DIR / "run_all.log"


def log(msg: str) -> None:
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(cmd: list[str]) -> int:
    log("RUN " + " ".join(cmd))
    rc = subprocess.run(cmd, cwd=HERE).returncode
    log(f"EXIT {rc}")
    return rc


DRIVE_DIR = Path("/content/drive/MyDrive/OrthoScan")  # Colab only: auto-save after every run


def checkpoint_to_drive() -> None:
    """On Colab, zip the results folder to Drive after each run so a session cut loses nothing."""
    if DRIVE_DIR.is_dir():
        import shutil
        shutil.make_archive(str(DRIVE_DIR / "results_partial"), "zip", str(RESULTS_DIR.parent), "results")
        log("saved results_partial.zip to Drive")


GPU_EXTRA: list[str] = []  # set in main(): RAM cache + 2 workers on Colab (2 CPU cores)


def train(tag: str, *args: str) -> None:
    if (RESULTS_DIR / tag / "report.json").exists():
        log(f"skip {tag} (done)")
        return
    run(PY + [str(HERE / "train_classifier.py"), "--tag", tag, *args, *GPU_EXTRA])
    checkpoint_to_drive()


def wait_for(path: Path, what: str, poll: int = 120) -> None:
    while not path.exists():
        log(f"waiting for {what} ...")
        time.sleep(poll)


def main() -> int:
    import torch
    gpu = torch.cuda.is_available()
    if gpu:
        GPU_EXTRA[:] = ["--cache", "--workers", "2"]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log(f"=== run_all start === gpu={gpu}")

    if gpu:
        # On a GPU (e.g. Colab) run the JUST CV here as well, with the full schedule.
        run(PY + [str(HERE / "run_spine_just_cv.py"), "--backbones", "resnet50", "densenet121",
                  "--image-size", "320", "--epochs", "30"])
    else:
        # 0. the JUST CV job (run_spine_just_cv.py, started separately) writes this last
        wait_for(RESULTS_DIR / "e3_spine_just" / "densenet121_fold4" / "report.json", "E3 JUST CV", poll=300)

    # 1. Spinal-AI2024: bands + Cobb regression head. CPU: capped subsets; GPU: full splits.
    spinal = ["--task", "spine_bands", "--with-angle-head", "--data", str(DATA_DIR / "spinal_ai"),
              "--backbone", "resnet50", "--image-size", "320", "--batch-size", "16", "--angle-weight", "0.05", "--seed", "0"]
    if gpu:
        train("e4_spinal_ai/resnet50_bands_angle", *spinal, "--epochs", "20", "--warmup-epochs", "2", "--patience", "5", "--batch-size", "32")
    else:
        train("e4_spinal_ai/resnet50_bands_angle", *spinal, "--epochs", "8", "--warmup-epochs", "1", "--patience", "3",
              "--max-train", "3000", "--max-val", "1000")

    # 2. knee data
    if not (DATA_DIR / "knee" / "summary.json").exists():
        zip_path = DATA_DIR / "_downloads" / "knee_mendeley" / "KneeXrayData.zip"
        # the downloader writes the file progressively; wait until size stops changing
        last = -1
        while True:
            size = zip_path.stat().st_size if zip_path.exists() else 0
            if size == last and size > 7_000_000_000:
                break
            last = size
            log(f"knee zip {size/1e9:.2f} GB, waiting ...")
            time.sleep(180)
        rc = run(PY + [str(HERE / "prepare_knee.py")])
        if rc != 0:
            log("prepare_knee failed; stopping")
            return 1

    knee = str(DATA_DIR / "knee")
    epochs, patience = ("25", "6") if gpu else ("12", "4")
    common = ["--task", "knee", "--data", knee, "--image-size", "224", "--epochs", epochs,
              "--warmup-epochs", "2", "--batch-size", "32", "--patience", patience]
    # 3. backbones (EfficientNet-B0 first: fastest, gives an early knee number)
    for bb in ("efficientnet_b0", "densenet121", "resnet50"):
        train(f"e1_knee/{bb}_s0", *common, "--backbone", bb, "--seed", "0")
    # 4. ablations (CPU budget: the two most informative; GPU: all four)
    train("e2_knee_ablation/densenet121_plain", *common, "--backbone", "densenet121", "--seed", "0",
          "--no-class-weights", "--no-balanced-sampler", "--label-smoothing", "0")
    train("e2_knee_ablation/densenet121_no_label_smoothing", *common, "--backbone", "densenet121", "--seed", "0", "--label-smoothing", "0")
    if gpu:
        train("e2_knee_ablation/densenet121_no_class_weights", *common, "--backbone", "densenet121", "--seed", "0", "--no-class-weights")
        train("e2_knee_ablation/densenet121_no_balanced_sampler", *common, "--backbone", "densenet121", "--seed", "0", "--no-balanced-sampler")
    # 5. router
    if not (DATA_DIR / "router" / "train").exists():
        run(PY + [str(HERE / "prepare_router.py")])
    train("e5_router/mobilenetv3", "--task", "router", "--data", str(DATA_DIR / "router"),
          "--image-size", "224", "--epochs", "6", "--warmup-epochs", "1", "--batch-size", "32", "--seed", "0")
    # 6. extra seeds for DenseNet-121 (the reference backbone)
    for seed in ((1, 2) if gpu else (1,)):
        train(f"e1_knee/densenet121_s{seed}", *common, "--backbone", "densenet121", "--seed", str(seed))

    # 6b. phase 2 (GPU only, opt-in via ORTHOSCAN_PHASE2=1): answers reviewer objections
    #     - distance-weighted ordinal penalty on the knee branch (seed 0, with and without class weights)
    #     - two more seeds for every ablation variant so ablation deltas get error bars
    if gpu and os.environ.get("ORTHOSCAN_PHASE2") == "1":
        train("e10_knee_ordinal/densenet121_ordinal_s0", *common, "--backbone", "densenet121", "--seed", "0", "--ordinal-weight", "0.5")
        train("e10_knee_ordinal/densenet121_ordinal_nocw_s0", *common, "--backbone", "densenet121", "--seed", "0", "--ordinal-weight", "0.5", "--no-class-weights")
        for seed in (1, 2):
            train(f"e2_knee_ablation/densenet121_plain_s{seed}", *common, "--backbone", "densenet121", "--seed", str(seed),
                  "--no-class-weights", "--no-balanced-sampler", "--label-smoothing", "0")
            train(f"e2_knee_ablation/densenet121_no_class_weights_s{seed}", *common, "--backbone", "densenet121", "--seed", str(seed), "--no-class-weights")
            train(f"e2_knee_ablation/densenet121_no_balanced_sampler_s{seed}", *common, "--backbone", "densenet121", "--seed", str(seed), "--no-balanced-sampler")
            train(f"e2_knee_ablation/densenet121_no_label_smoothing_s{seed}", *common, "--backbone", "densenet121", "--seed", str(seed), "--label-smoothing", "0")

    # 7. post-hoc evaluations (cheap)
    if (RESULTS_DIR / "e1_knee" / "densenet121_s0" / "best.pt").exists():
        run(PY + [str(HERE / "robustness_eval.py"), "--run", "e1_knee/densenet121_s0", "--data", f"{knee}/test", "--max-per-class", "150"])
        run(PY + [str(HERE / "gradcam_eval.py"), "--run", "e1_knee/densenet121_s0", "--data", f"{knee}/test", "--region", "knee", "--max-per-class", "60"])
    if (RESULTS_DIR / "e3_spine_just" / "resnet50_fold0" / "best.pt").exists():
        run(PY + [str(HERE / "robustness_eval.py"), "--run", "e3_spine_just/resnet50_fold0", "--data", str(DATA_DIR / "spine_just" / "fold0" / "test")])
        run(PY + [str(HERE / "gradcam_eval.py"), "--run", "e3_spine_just/resnet50_fold0", "--data", str(DATA_DIR / "spine_just" / "fold0" / "test"), "--region", "spine", "--max-per-class", "60"])
    if all((RESULTS_DIR / t / "best.pt").exists() for t in ("e1_knee/densenet121_s0", "e4_spinal_ai/resnet50_bands_angle", "e5_router/mobilenetv3")):
        run(PY + [str(HERE / "latency_eval.py"), "--knee-run", "e1_knee/densenet121_s0", "--spine-run", "e4_spinal_ai/resnet50_bands_angle", "--router-run", "e5_router/mobilenetv3", "--n", "100"])
    run(PY + [str(HERE / "aggregate.py")])

    log("=== run_all done ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
