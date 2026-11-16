"""Training entrypoint for the spine, knee and router networks.

Examples
--------
Knee osteoarthritis branch (Kellgren-Lawrence, 5 classes):

    python ml/train.py --branch knee --data data/knee --epochs 30

Spine branch with Cobb angle regression (needs `angles.csv` in each split):

    python ml/train.py --branch spine --data data/spine --epochs 40 --backbone resnet50

Real-radiograph spine screening (normal / scoliosis / spondylolisthesis):

    python ml/train.py --branch spine_detect --data data/spine_detect --backbone densenet121

Body-region router:

    python ml/train.py --branch router --data data/router --epochs 10

`--image-size` defaults to the size the published experiments used for each
branch (knee 224, router 224, spine and spine_detect 320). GPU training for the
paper was done with `backend/research/OrthoScan_Colab.ipynb`.

The resulting checkpoint is written straight into `backend/weights/`, which is
where the API loads from — restart the server and the branch reports
`calibrated: true`.

Training strategy (matches the synopsis' "transfer learning" objective):
  Phase 1  frozen backbone, head only, higher LR — fast, stable convergence.
  Phase 2  full fine-tune at a low LR with cosine decay.
Class imbalance is handled with inverse-frequency loss weights *and* a
balanced sampler; overfitting with label smoothing, dropout and early stopping
on validation balanced accuracy.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

BACKEND_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_ROOT))

from app.ml.architectures import SUPPORTED_BACKBONES, RegionRouter, build_model  # noqa: E402
from app.ml.grading import BODY_REGIONS, SCALES  # noqa: E402
from app.ml.registry import CHECKPOINT_NAMES  # noqa: E402
from ml.dataset import RadiographDataset  # noqa: E402

DEFAULT_BACKBONE = {"spine": "resnet50", "knee": "densenet121", "spine_detect": "densenet121"}
DEFAULT_IMAGE_SIZE = {"spine": 320, "knee": 224, "spine_detect": 320, "router": 224}
CHECKPOINT_NAME = CHECKPOINT_NAMES
SPINE_DETECT_CLASSES = ["normal", "scoliosis", "spondylolisthesis"]


def class_codes_for(branch: str) -> list[str]:
    if branch == "router":
        return list(BODY_REGIONS)
    if branch == "spine_detect":
        return list(SPINE_DETECT_CLASSES)
    return SCALES[branch].class_names


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    """Mean per-class recall — the honest metric on imbalanced grade data."""
    recalls = []
    for c in range(num_classes):
        mask = y_true == c
        if mask.sum() == 0:
            continue
        recalls.append(float((y_pred[mask] == c).mean()))
    return float(np.mean(recalls)) if recalls else 0.0


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n: int) -> list[list[int]]:
    matrix = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        matrix[t, p] += 1
    return matrix.tolist()


@torch.no_grad()
def evaluate(model, loader, device, num_classes: int, *, is_router: bool) -> dict:
    model.eval()
    trues: list[int] = []
    preds: list[int] = []
    angle_errors: list[float] = []

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        outputs = model(images)
        logits = outputs if is_router else outputs["logits"]
        preds.extend(logits.argmax(1).cpu().tolist())
        trues.extend(batch["label"].tolist())

        if not is_router and "angle" in outputs:
            has = batch["has_angle"]
            if bool(has.any()):
                predicted = outputs["angle"].cpu()[has]
                target = batch["angle"][has]
                angle_errors.extend((predicted - target).abs().tolist())

    y_true, y_pred = np.array(trues), np.array(preds)
    metrics = {
        "accuracy": round(float((y_true == y_pred).mean()), 4),
        "balanced_accuracy": round(balanced_accuracy(y_true, y_pred, num_classes), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, num_classes),
        "samples": int(len(y_true)),
    }
    if angle_errors:
        metrics["angle_mae_deg"] = round(float(np.mean(angle_errors)), 2)
    return metrics


def run_epoch(model, loader, device, optimiser, criterion, *, is_router: bool, angle_weight: float):
    model.train()
    running_loss = 0.0
    correct = 0
    seen = 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        optimiser.zero_grad(set_to_none=True)
        outputs = model(images)
        logits = outputs if is_router else outputs["logits"]
        loss = criterion(logits, labels)

        # Angle regression is supervised only on the annotated subset, so a
        # partially labelled dataset trains without contaminating the loss.
        if not is_router and isinstance(outputs, dict) and "angle" in outputs:
            has = batch["has_angle"].to(device)
            if bool(has.any()):
                predicted = outputs["angle"][has]
                target = batch["angle"].to(device)[has]
                loss = loss + angle_weight * nn.functional.smooth_l1_loss(predicted, target)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimiser.step()

        running_loss += float(loss.item()) * images.size(0)
        correct += int((logits.argmax(1) == labels).sum().item())
        seen += images.size(0)

    return running_loss / max(1, seen), correct / max(1, seen)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train an OrthoScan AI branch.")
    parser.add_argument("--branch", required=True, choices=["spine", "knee", "spine_detect", "router"])
    parser.add_argument("--data", required=True, type=Path, help="Directory containing train/ and val/")
    parser.add_argument("--backbone", default=None, choices=list(SUPPORTED_BACKBONES))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--warmup-epochs", type=int, default=3, help="Frozen-backbone epochs")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=None, help="default: per-branch (knee/router 224, spine 320)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--angle-weight", type=float, default=0.02)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=8, help="Early-stopping patience")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, default=BACKEND_ROOT / "weights")
    args = parser.parse_args()

    branch = args.branch
    if args.image_size is None:
        args.image_size = DEFAULT_IMAGE_SIZE[branch]
    is_router = branch == "router"
    codes = class_codes_for(branch)
    backbone = args.backbone or DEFAULT_BACKBONE.get(branch, "resnet50")

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    print(f"Branch={branch}  backbone={backbone}  classes={codes}  device={device}")

    train_dir, val_dir = args.data / "train", args.data / "val"
    if not train_dir.is_dir():
        parser.error(f"Missing training split: {train_dir}")

    # Knees are bilaterally symmetric; spines are not. See RadiographDataset.
    allow_hflip = branch in {"knee", "router"}

    train_set = RadiographDataset(
        train_dir, codes, image_size=args.image_size, train=True, allow_hflip=allow_hflip
    )
    print(f"train: {len(train_set)} images  distribution={dict(zip(codes, train_set.class_counts()))}")

    val_loader = None
    if val_dir.is_dir():
        val_set = RadiographDataset(val_dir, codes, image_size=args.image_size, train=False)
        val_loader = DataLoader(
            val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.workers
        )
        print(f"val:   {len(val_set)} images")
    else:
        print("val:   none found — training without early stopping.")

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        sampler=train_set.sampler(),
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=len(train_set) > args.batch_size,
    )

    if is_router:
        model = RegionRouter(len(codes), pretrained=True).to(device)
        head_params = list(model.classifier.parameters())
        trunk_params = list(model.features.parameters())
    else:
        # Only the Cobb branch carries the angle head; spine_detect is a plain classifier.
        model = build_model(
            "spine" if branch == "spine" else "knee", backbone, len(codes), pretrained=True
        ).to(device)
        head_params = list(model.classifier.parameters())
        if model.angle_head is not None:
            head_params += list(model.angle_head.parameters())
        trunk_params = list(model.features.parameters())

    criterion = nn.CrossEntropyLoss(
        weight=train_set.class_weights().to(device), label_smoothing=args.label_smoothing
    )

    # Phase 1: head only. Discriminative LRs in phase 2 keep the pretrained
    # trunk from being destroyed by the freshly initialised head's gradients.
    optimiser = torch.optim.AdamW(
        [
            {"params": head_params, "lr": args.head_lr},
            {"params": trunk_params, "lr": 0.0},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=max(1, args.epochs - args.warmup_epochs), eta_min=1e-6
    )

    for param in trunk_params:
        param.requires_grad = False

    best_score = -1.0
    best_state: dict | None = None
    best_metrics: dict = {}
    epochs_without_gain = 0
    history: list[dict] = []
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        if epoch == args.warmup_epochs + 1:
            print("-- unfreezing backbone for full fine-tune --")
            for param in trunk_params:
                param.requires_grad = True
            optimiser.param_groups[1]["lr"] = args.lr

        loss, accuracy = run_epoch(
            model,
            train_loader,
            device,
            optimiser,
            criterion,
            is_router=is_router,
            angle_weight=args.angle_weight,
        )
        if epoch > args.warmup_epochs:
            scheduler.step()

        line = f"epoch {epoch:3d}/{args.epochs}  loss={loss:.4f}  train_acc={accuracy:.4f}"
        entry = {"epoch": epoch, "loss": round(loss, 4), "train_accuracy": round(accuracy, 4)}

        score = accuracy
        if val_loader is not None:
            metrics = evaluate(model, val_loader, device, len(codes), is_router=is_router)
            score = metrics["balanced_accuracy"]
            line += f"  val_acc={metrics['accuracy']:.4f}  val_bacc={score:.4f}"
            if "angle_mae_deg" in metrics:
                line += f"  angle_mae={metrics['angle_mae_deg']:.2f}deg"
            entry.update({f"val_{k}": v for k, v in metrics.items() if k != "confusion_matrix"})
        else:
            metrics = {"accuracy": round(accuracy, 4), "note": "no validation split"}

        print(line)
        history.append(entry)

        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = metrics
            epochs_without_gain = 0
            print(f"    new best ({best_score:.4f}) — checkpointing")
        else:
            epochs_without_gain += 1
            if epochs_without_gain >= args.patience:
                print(f"early stopping: no improvement for {args.patience} epochs")
                break

    if best_state is None:  # pragma: no cover - only if epochs == 0
        print("No epochs completed; nothing to save.")
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.out / CHECKPOINT_NAME[branch]
    torch.save(
        {
            "branch": branch,
            "backbone": backbone,
            "class_codes": codes,
            "state_dict": best_state,
            "metrics": {k: v for k, v in best_metrics.items()},
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "image_size": args.image_size,
            "with_angle_head": branch == "spine",
            "dataset": {
                "path": str(args.data),
                "train_images": len(train_set),
                "distribution": dict(zip(codes, train_set.class_counts())),
            },
            "args": vars(args) | {"data": str(args.data), "out": str(args.out)},
        },
        checkpoint_path,
    )

    history_path = args.out / f"{branch}_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    print(f"\nSaved {checkpoint_path}  (best balanced accuracy {best_score:.4f})")
    print(f"History: {history_path}")
    print(f"Elapsed: {(time.time() - started) / 60:.1f} min")
    print("Restart the API to serve the new weights.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
