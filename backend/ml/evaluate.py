"""Offline evaluation of a trained checkpoint against a held-out split.

    python ml/evaluate.py --branch knee --data data/knee/test

Prints a per-grade precision/recall/F1 table plus the confusion matrix, which
is the evidence needed for the "validate system accuracy against
radiologist-annotated ground truth" objective in the synopsis.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

BACKEND_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_ROOT))

from app.ml.architectures import RegionRouter, build_model  # noqa: E402
from app.ml.grading import BODY_REGIONS, SCALES  # noqa: E402
from ml.dataset import RadiographDataset  # noqa: E402
from ml.train import CHECKPOINT_NAME, balanced_accuracy, class_codes_for, confusion_matrix  # noqa: E402


def per_class_report(y_true: np.ndarray, y_pred: np.ndarray, codes: list[str]) -> str:
    header = f"{'grade':<12}{'precision':>11}{'recall':>9}{'f1':>8}{'support':>9}"
    rows = [header, "-" * len(header)]
    for index, code in enumerate(codes):
        tp = int(((y_pred == index) & (y_true == index)).sum())
        fp = int(((y_pred == index) & (y_true != index)).sum())
        fn = int(((y_pred != index) & (y_true == index)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(f"{code:<12}{precision:>11.3f}{recall:>9.3f}{f1:>8.3f}{tp + fn:>9d}")
    return "\n".join(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate an OrthoScan AI checkpoint.")
    parser.add_argument("--branch", required=True, choices=["spine", "knee", "spine_detect", "router"])
    parser.add_argument("--data", required=True, type=Path, help="Split directory (class subdirs)")
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=None, help="default: the size stored in the checkpoint")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    branch = args.branch
    is_router = branch == "router"
    codes = class_codes_for(branch)

    path = args.weights or (BACKEND_ROOT / "weights" / CHECKPOINT_NAME[branch])
    if not path.exists():
        parser.error(f"Checkpoint not found: {path}. Train the branch first.")

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    backbone = checkpoint.get("backbone", "resnet50")

    model = (
        RegionRouter(len(codes), pretrained=False)
        if is_router
        else build_model(
            "spine" if checkpoint.get("with_angle_head", branch == "spine") else "knee",
            backbone,
            len(codes),
            pretrained=False,
        )
    )
    model.load_state_dict(checkpoint["state_dict"], strict=False)
    model.eval().to(device)

    image_size = args.image_size or int(checkpoint.get("image_size") or 320)
    dataset = RadiographDataset(args.data, codes, image_size=image_size, train=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    trues: list[int] = []
    preds: list[int] = []
    confidences: list[float] = []
    angle_errors: list[float] = []

    with torch.inference_mode():
        for batch in loader:
            outputs = model(batch["image"].to(device))
            logits = outputs if is_router else outputs["logits"]
            probabilities = torch.softmax(logits, dim=1)
            top_probability, top_index = probabilities.max(dim=1)

            preds.extend(top_index.cpu().tolist())
            trues.extend(batch["label"].tolist())
            confidences.extend(top_probability.cpu().tolist())

            if not is_router and isinstance(outputs, dict) and "angle" in outputs:
                has = batch["has_angle"]
                if bool(has.any()):
                    angle_errors.extend(
                        (outputs["angle"].cpu()[has] - batch["angle"][has]).abs().tolist()
                    )

    y_true, y_pred = np.array(trues), np.array(preds)
    accuracy = float((y_true == y_pred).mean())
    bacc = balanced_accuracy(y_true, y_pred, len(codes))

    print(f"\nCheckpoint : {path.name}  ({backbone})")
    print(f"Trained at : {checkpoint.get('trained_at', 'unknown')}")
    print(f"Split      : {args.data}  ({len(dataset)} images)\n")
    print(per_class_report(y_true, y_pred, codes))
    print(f"\naccuracy           : {accuracy:.4f}")
    print(f"balanced accuracy  : {bacc:.4f}")
    print(f"mean confidence    : {float(np.mean(confidences)):.4f}")
    if angle_errors:
        errors = np.array(angle_errors)
        print(f"Cobb angle MAE     : {errors.mean():.2f} deg")
        print(f"Cobb within 5 deg  : {float((errors <= 5).mean()):.3f}")

    print("\nconfusion matrix (rows = truth, cols = prediction)")
    print(f"{'':<12}" + "".join(f"{c:>9}" for c in codes))
    for row, code in zip(confusion_matrix(y_true, y_pred, len(codes)), codes):
        print(f"{code:<12}" + "".join(f"{v:>9d}" for v in row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
