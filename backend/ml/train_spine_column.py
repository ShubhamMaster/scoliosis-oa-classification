"""Train the spinal-column localiser (`weights/spine_column.pt`) used to draw the spine markings.

Data: Spinal-AI2024 (the same download the Cobb branch uses). Its COCO annotation files give a
four-corner outline for every vertebra; the training target is the vertebral column, i.e. those
outlines joined into one continuous band.

    python ml/train_spine_column.py --data "E:/.../data/_downloads/spinal_ai2024"

Split (the paper's): subsets 1-3 train, subset 4 validation, subset 5 test. Small enough to train
on a CPU in about half an hour with the defaults; nothing here needs a GPU.

Reported on the test split: Dice of the column mask, lateral error of the centreline at every
annotated vertebra centre, and the Cobb error of the centreline-tangent estimate.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

BACKEND_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_ROOT))

from app.ml.preprocess import IMAGENET_MEAN, IMAGENET_STD, preprocess  # noqa: E402
from app.ml.spine_column import (  # noqa: E402
    CHECKPOINT_NAME,
    OUTPUT_STRIDE,
    SpineColumnNet,
    predict_probability,
    trace_from_probability,
)

SIZE = 320


# --------------------------------------------------------------------------- data
def load_annotations(root: Path, name: str) -> dict[str, list[np.ndarray]]:
    """file name -> list of vertebra quads (4 x 2, TL TR BR BL) in original pixel coordinates."""
    archive = zipfile.ZipFile(root / name)
    data = json.loads(archive.read(archive.namelist()[0]))
    names = {image["id"]: image["file_name"] for image in data["images"]}
    quads: dict[str, list[np.ndarray]] = {}
    for annotation in data["annotations"]:
        points = np.array(annotation["segmentation"][0], dtype=np.float32).reshape(-1, 2)
        if len(points) != 4:
            continue
        quads.setdefault(names[annotation["image_id"]], []).append(points[[0, 1, 3, 2]])
    return quads


def load_angles(root: Path) -> dict[str, float]:
    angles: dict[str, float] = {}
    for name in ("Cobb_spinal-AI2024-train_gt.txt", "Cobb_spinal-AI2024-test_gt.txt"):
        for line in (root / name).read_text().splitlines():
            parts = line.strip().split(",")
            if len(parts) == 4:
                angles[parts[0]] = max(float(v) for v in parts[1:])   # major curve
    return angles


def prepare(path: Path, quads: list[np.ndarray]):
    """Run the serving preprocessing and carry the vertebra outlines through the same geometry."""
    result = preprocess(path.read_bytes(), size=SIZE)
    crop_x, crop_y, crop_w, crop_h = result.crop_box
    scale = SIZE / max(crop_w, crop_h)
    new_w, new_h = max(1, int(round(crop_w * scale))), max(1, int(round(crop_h * scale)))
    offset = np.array([(SIZE - new_w) // 2, (SIZE - new_h) // 2], dtype=np.float32)
    mapped = [(q - np.array([crop_x, crop_y], dtype=np.float32)) * scale + offset for q in quads]
    mapped.sort(key=lambda q: q[:, 1].mean())

    mask = np.zeros((SIZE, SIZE), np.uint8)
    for quad in mapped:
        cv2.fillConvexPoly(mask, quad.round().astype(np.int32), 1)
    # Bridge the disc space between neighbouring vertebrae so the column is one band.
    heights = [q[:, 1].max() - q[:, 1].min() for q in mapped] or [1.0]
    for upper, lower in zip(mapped[:-1], mapped[1:]):
        if lower[:, 1].min() - upper[:, 1].max() < 1.5 * float(np.median(heights)):
            bridge = np.stack([upper[3], upper[2], lower[1], lower[0]])
            cv2.fillConvexPoly(mask, bridge.round().astype(np.int32), 1)
    centres = np.array([q.mean(axis=0) for q in mapped], dtype=np.float32)
    return result.display_gray, mask, centres


def to_tensor(gray: np.ndarray) -> np.ndarray:
    """Identical to the tail of `preprocess()`: per-image standardisation, then ImageNet stats."""
    arr = gray.astype(np.float32) / 255.0
    mean, std = float(arr.mean()), float(arr.std())
    if std > 1e-5:
        arr = np.clip((arr - mean) / (std * 4.0) + 0.5, 0.0, 1.0)
    rgb = (np.repeat(arr[:, :, None], 3, axis=2) - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(rgb.transpose(2, 0, 1).astype(np.float32))


def augment(gray: np.ndarray, mask: np.ndarray, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    """Geometry + exposure + framing variety, so the model transfers to real-world uploads."""
    if rng.random() < 0.5:
        gray, mask = gray[:, ::-1], mask[:, ::-1]
    matrix = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), rng.uniform(-12, 12), rng.uniform(0.72, 1.15))
    matrix[:, 2] += [rng.uniform(-0.09, 0.09) * SIZE, rng.uniform(-0.09, 0.09) * SIZE]
    # Real uploads arrive with black, white or grey film borders around the anatomy.
    border = rng.choice([0, 0, 255, rng.randint(40, 215)])
    gray = cv2.warpAffine(np.ascontiguousarray(gray), matrix, (SIZE, SIZE), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)
    mask = cv2.warpAffine(np.ascontiguousarray(mask), matrix, (SIZE, SIZE), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    image = gray.astype(np.float32)
    image = image * rng.uniform(0.7, 1.3) + rng.uniform(-25, 25)
    image = 255.0 * np.clip(image / 255.0, 0, 1) ** rng.uniform(0.7, 1.5)
    if rng.random() < 0.3:
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.5, 1.6))
    if rng.random() < 0.3:
        image = image + np.random.normal(0, rng.uniform(3, 10), image.shape)
    return np.clip(image, 0, 255).astype(np.uint8), mask


def build_cache(files: list[Path], quads: dict, label: str):
    images, masks, centres, kept = [], [], [], []
    for index, path in enumerate(files, 1):
        if path.name not in quads:
            continue
        gray, mask, centre = prepare(path, quads[path.name])
        images.append(gray); masks.append(mask); centres.append(centre); kept.append(path.name)
        if index % 1000 == 0:
            print(f"  {label}: {index}/{len(files)}", flush=True)
    return np.stack(images), np.stack(masks), centres, kept


# --------------------------------------------------------------------------- evaluation
@torch.inference_mode()
def evaluate(model, images, masks, centres, names, angles, device) -> dict:
    model.eval()
    dice, lateral, covered, total, cobb_error, found = [], [], 0, 0, [], 0
    for gray, mask, centre, name in zip(images, masks, centres, names):
        tensor = torch.from_numpy(to_tensor(gray)).unsqueeze(0).to(device)
        prob = predict_probability(model, tensor)
        target = cv2.resize(mask, prob.shape[::-1], interpolation=cv2.INTER_AREA) >= 0.5
        predicted = prob >= 0.5
        dice.append(2 * (predicted & target).sum() / max(1, predicted.sum() + target.sum()))

        trace = trace_from_probability(prob)
        total += len(centre)
        if not trace.found:
            continue
        found += 1
        ys = np.array([p["y"] for p in trace.centreline]) * SIZE
        xs = np.array([p["x"] for p in trace.centreline]) * SIZE
        inside = (centre[:, 1] >= ys[0]) & (centre[:, 1] <= ys[-1])
        covered += int(inside.sum())
        if inside.any():
            lateral.extend(np.abs(np.interp(centre[inside, 1], ys, xs) - centre[inside, 0]).tolist())
        if name in angles and trace.angle_deg is not None:
            cobb_error.append(trace.angle_deg - angles[name])

    error = np.array(cobb_error)
    return {
        "images": len(images),
        "column_found": round(found / max(1, len(images)), 4),
        "dice": round(float(np.mean(dice)), 4),
        "centreline_error_px": round(float(np.mean(lateral)), 2),          # at 320 px
        "centreline_error_pct_width": round(float(np.mean(lateral)) / SIZE * 100, 2),
        "centreline_error_p95_px": round(float(np.percentile(lateral, 95)), 2),
        "vertebrae_covered": round(covered / max(1, total), 4),
        "cobb_mae_deg": round(float(np.abs(error).mean()), 2) if len(error) else None,
        "cobb_bias_deg": round(float(error.mean()), 2) if len(error) else None,
        "cobb_within_5deg": round(float((np.abs(error) <= 5).mean()), 4) if len(error) else None,
        "cobb_within_10deg": round(float((np.abs(error) <= 10).mean()), 4) if len(error) else None,
    }


# --------------------------------------------------------------------------- training
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="spinal_ai2024 download folder")
    parser.add_argument("--train-images", type=int, default=5000)
    parser.add_argument("--val-images", type=int, default=400)
    parser.add_argument("--test-images", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=BACKEND_ROOT / "weights" / CHECKPOINT_NAME)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_quads = load_annotations(args.data, "Spinal_AI2024_train__annotation.zip")
    test_quads = load_annotations(args.data, "Spinal_AI2024_test_annotation.zip")
    angles = load_angles(args.data)

    def subset(numbers, limit):
        files = [p for n in numbers for p in sorted((args.data / f"Spinal-AI2024-subset{n}").glob("*.jpg"))]
        rng.shuffle(files)
        return files[:limit]

    started = time.time()
    train = build_cache(subset((1, 2, 3), args.train_images), train_quads, "train")
    val = build_cache(subset((4,), args.val_images), train_quads, "val")
    print(f"cached {len(train[0])} train / {len(val[0])} val images in {(time.time() - started) / 60:.1f} min", flush=True)

    model = SpineColumnNet(pretrained=True).to(device)
    decoder = [p for n, p in model.named_parameters() if not n.startswith("features.")]
    optimiser = torch.optim.AdamW(
        [{"params": model.features.parameters(), "lr": args.lr * 0.3}, {"params": decoder, "lr": args.lr}],
        weight_decay=1e-4,
    )
    steps_per_epoch = len(train[0]) // args.batch_size
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=[args.lr * 0.3, args.lr], total_steps=args.epochs * steps_per_epoch, pct_start=0.1
    )
    target_size = SIZE // OUTPUT_STRIDE

    best, best_state, history = -1.0, None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train[0])))
        rng.shuffle(order)
        running, epoch_start = 0.0, time.time()
        for step in range(steps_per_epoch):
            batch = order[step * args.batch_size : (step + 1) * args.batch_size]
            xs, ts = [], []
            for index in batch:
                gray, mask = augment(train[0][index], train[1][index], rng)
                xs.append(to_tensor(gray))
                ts.append(cv2.resize(mask.astype(np.float32), (target_size, target_size), interpolation=cv2.INTER_AREA))
            x = torch.from_numpy(np.stack(xs)).to(device)
            t = torch.from_numpy(np.stack(ts)).unsqueeze(1).to(device)
            logits = model(x)
            prob = torch.sigmoid(logits)
            intersection = (prob * t).sum(dim=(1, 2, 3))
            dice_loss = 1 - (2 * intersection + 1) / (prob.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3)) + 1)
            loss = F.binary_cross_entropy_with_logits(logits, t) + dice_loss.mean()
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            scheduler.step()
            running += float(loss)
        metrics = evaluate(model, *val, angles, device)
        entry = {"epoch": epoch, "loss": round(running / steps_per_epoch, 4), **metrics}
        history.append(entry)
        print(f"epoch {epoch:2d} loss={entry['loss']:.4f} val dice={metrics['dice']:.4f} "
              f"centreline={metrics['centreline_error_px']:.2f}px cobb_mae={metrics['cobb_mae_deg']} "
              f"({(time.time() - epoch_start) / 60:.1f} min)", flush=True)
        if metrics["dice"] > best:
            best = metrics["dice"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    test_files = sorted((args.data / "Spinal-AI2024-subset5").glob("*.jpg"))
    rng.shuffle(test_files)
    test = build_cache(test_files[: args.test_images], test_quads, "test")
    test_metrics = evaluate(model, *test, angles, device)
    print("TEST", json.dumps(test_metrics), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "branch": "spine_column",
            "backbone": "mobilenet_v3_small+fpn",
            "image_size": SIZE,
            "state_dict": best_state,
            "metrics": {**test_metrics, "evaluated_on": "test"},
            "val_metrics": history[-1],
            "history": history,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "dataset": {
                "name": "S2 - Spinal-AI2024 vertebra outlines (synthetic AP spine radiographs)",
                "split": f"{len(train[0])} train (subsets 1-3) / {len(val[0])} val (subset 4) / "
                         f"{len(test[0])} test (subset 5)",
            },
            "args": {k: str(v) for k, v in vars(args).items()},
        },
        args.out,
    )
    print(f"Saved {args.out} ({args.out.stat().st_size / 1e6:.1f} MB) in {(time.time() - started) / 60:.1f} min total")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
