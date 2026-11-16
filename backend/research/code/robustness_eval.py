"""E6: robustness of a trained branch to image-quality degradation.

Each test image is degraded *before* the serving preprocess pipeline (so the
degradation enters exactly where a clinic's bad scan would), then classified
with the best checkpoint of a run.

    python robustness_eval.py --run e1_knee/densenet121_s0 --data ../data/knee/test --max-per-class 120
    python robustness_eval.py --run e3_spine_just/resnet50_fold0 --data ../data/spine_just/fold0/test

Degradations (same families as the MFAN / AASCE robustness grids):
  jpeg q in {90,70,50,30}; gaussian noise sigma in {5,10,20} (8-bit); gaussian blur k in {3,5,9};
  brightness +/-25 %, contrast x0.7.
Writes results/<run>/robustness.csv and robustness.json.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from common import RESULTS_DIR, classification_metrics, save_json, seed_everything
from app.ml.architectures import RegionRouter, build_model  # noqa: E402
from app.ml.preprocess import decode_image, preprocess  # noqa: E402
from ml.dataset import IMAGE_EXTENSIONS  # noqa: E402


def degrade(gray: np.ndarray, kind: str, level: float, rng: np.random.Generator) -> np.ndarray:
    if kind == "clean":
        return gray
    if kind == "jpeg":
        ok, buf = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, int(level)])
        return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if kind == "noise":
        return np.clip(gray.astype(np.float32) + rng.normal(0, level, gray.shape), 0, 255).astype(np.uint8)
    if kind == "blur":
        k = int(level)
        return cv2.GaussianBlur(gray, (k, k), 0)
    if kind == "brightness":
        return np.clip(gray.astype(np.float32) * (1 + level), 0, 255).astype(np.uint8)
    if kind == "contrast":
        m = float(gray.mean())
        return np.clip((gray.astype(np.float32) - m) * level + m, 0, 255).astype(np.uint8)
    raise ValueError(kind)


GRID = [("clean", 0), ("jpeg", 90), ("jpeg", 70), ("jpeg", 50), ("jpeg", 30),
        ("noise", 5), ("noise", 10), ("noise", 20), ("blur", 3), ("blur", 5), ("blur", 9),
        ("brightness", 0.25), ("brightness", -0.25), ("contrast", 0.7)]


def load_model(run_dir: Path):
    ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    codes = ck["class_codes"]
    if ck["task"] == "router":
        model = RegionRouter(len(codes), pretrained=False)
    else:
        with_angle = bool(ck["args"].get("with_angle_head"))
        model = build_model("spine" if with_angle else "knee", ck["backbone"], len(codes), pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--max-per-class", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()
    seed_everything(0)
    torch.set_num_threads(12)

    run_dir = RESULTS_DIR / args.run
    model, ck = load_model(run_dir)
    codes, size = ck["class_codes"], ck["image_size"]
    is_router = ck["task"] == "router"

    samples = []
    for i, code in enumerate(codes):
        files = sorted(p for p in (args.data / code).rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
        if args.max_per_class:
            files = files[: args.max_per_class]
        samples += [(p, i) for p in files]
    raws = [(decode_image(p.read_bytes()), y) for p, y in samples]
    print(f"{len(raws)} test images, run {args.run}", flush=True)

    rows, full = [], {}
    for kind, level in GRID:
        rng = np.random.default_rng(0)
        preds, probs, ys = [], [], []
        batch = []
        for gray, y in raws:
            g = degrade(gray, kind, level, rng)
            ok, buf = cv2.imencode(".png", g)
            batch.append(torch.from_numpy(preprocess(buf.tobytes(), size=size).tensor_input))
            ys.append(y)
            if len(batch) == args.batch_size:
                with torch.inference_mode():
                    out = model(torch.stack(batch))
                    logits = out if is_router else out["logits"]
                    p = torch.softmax(logits, 1).numpy()
                probs.append(p); preds.extend(p.argmax(1).tolist()); batch = []
        if batch:
            with torch.inference_mode():
                out = model(torch.stack(batch))
                logits = out if is_router else out["logits"]
                p = torch.softmax(logits, 1).numpy()
            probs.append(p); preds.extend(p.argmax(1).tolist())
        m = classification_metrics(ys, preds, np.concatenate(probs), codes)
        key = f"{kind}:{level}"
        full[key] = m
        rows.append({"degradation": kind, "level": level, "accuracy": m["accuracy"],
                     "balanced_accuracy": m["balanced_accuracy"], "macro_f1": m["macro_f1"],
                     "quadratic_kappa": m["quadratic_kappa"], "ece": m.get("ece")})
        print(f"{key:<18} acc={m['accuracy']:.4f} bacc={m['balanced_accuracy']:.4f} f1={m['macro_f1']:.4f}", flush=True)

    with open(run_dir / "robustness.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    save_json({"run": args.run, "n": len(raws), "grid": full}, run_dir / "robustness.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
