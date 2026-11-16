"""Fit the image describer (`weights/describer.pt`) and measure it honestly.

The describer names what an upload is - a hand X-ray, a chest X-ray, an MRI slice, a photo - so
that a rejection can explain itself (see `app/ml/describer.py`). It is a linear classifier on
frozen ImageNet features.

    python scripts/fetch_web_testset.py --out <web>          # labelled images from Wikimedia Commons
    python scripts/fit_describer.py --web <web> --sheets <dir>   # contact sheets: review the labels
    python scripts/fit_describer.py --web <web> --data <experiments data>

Accuracy is estimated by 5-fold cross-validation: every image is named by a model that never saw
it. The deployed model is then fitted on all images. Samples of the project's own spine and knee
data are added to the two in-scope classes so that the describer also recognises those.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch

BACKEND_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_ROOT))

from app.config import settings  # noqa: E402
from app.ml.describer import (  # noqa: E402
    CHECKPOINT_NAME,
    LABELS,
    NAMING_CONFIDENCE,
    build_backbone,
    to_input,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
LOCAL_SOURCES = {   # label -> [(sub-folder of --data, how many)]
    "spine_frontal": [("spine_just/all", 110), ("spinal_ai/train", 110)],
    "knee": [("knee/train", 160)],
}


def images_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


def contact_sheets(web: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for folder in sorted(p for p in web.iterdir() if p.is_dir() and not p.name.startswith("_")):
        tiles = []
        for index, path in enumerate(images_in(folder)):
            image = cv2.imread(str(path))
            if image is None:
                continue
            tile = cv2.resize(image, (160, 160), interpolation=cv2.INTER_AREA)
            cv2.putText(tile, str(index), (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            tiles.append(tile)
        for page, start in enumerate(range(0, len(tiles), 40)):
            chunk = tiles[start : start + 40]
            chunk += [np.zeros_like(chunk[0])] * (-len(chunk) % 8)
            rows = [np.hstack(chunk[i : i + 8]) for i in range(0, len(chunk), 8)]
            cv2.imwrite(str(out / f"{folder.name}_{page}.jpg"), np.vstack(rows))
        print(f"{folder.name}: {len(tiles)} images")


@torch.inference_mode()
def extract(paths: list[Path], backbone, label: str) -> tuple[np.ndarray, list[int]]:
    features, kept = [], []
    for index, path in enumerate(paths):
        array = to_input(path.read_bytes())
        if array is None:
            continue
        vector = backbone(torch.from_numpy(array).unsqueeze(0))
        features.append(torch.nn.functional.normalize(vector, dim=1)[0].numpy())
        kept.append(index)
        if (index + 1) % 200 == 0:
            print(f"  {label}: {index + 1}/{len(paths)}", flush=True)
    return np.stack(features), kept


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--web", type=Path, required=True, help="folder written by fetch_web_testset.py")
    parser.add_argument("--data", type=Path, default=None, help="experiments data folder (adds in-scope samples)")
    parser.add_argument("--sheets", type=Path, default=None, help="only write contact sheets for label review")
    parser.add_argument("--extra", action="append", default=[], metavar="LABEL=DIR",
                        help="extra local images for a class, e.g. --extra photo=C:/Windows/Web (repeatable)")
    parser.add_argument("--backbone", default="convnext_tiny", choices=["convnext_tiny", "efficientnet_b0", "resnet50"])
    parser.add_argument("--C", type=float, default=20.0, help="inverse regularisation of the linear classifier")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=settings.weights_dir / CHECKPOINT_NAME)
    args = parser.parse_args()

    if args.sheets:
        contact_sheets(args.web, args.sheets)
        return 0

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    rng = random.Random(args.seed)
    paths, labels, sources = [], [], []
    for folder in sorted(p for p in args.web.iterdir() if p.is_dir() and not p.name.startswith("_")):
        if folder.name not in LABELS:
            print(f"skipping unknown category {folder.name}")
            continue
        for path in images_in(folder):
            paths.append(path); labels.append(folder.name); sources.append("web")
    if args.data:
        for label, spec in LOCAL_SOURCES.items():
            for sub, count in spec:
                files = images_in(args.data / sub)
                rng.shuffle(files)
                for path in files[:count]:
                    paths.append(path); labels.append(label); sources.append("local")
    for item in args.extra:
        label, _, folder = item.partition("=")
        if label not in LABELS:
            parser.error(f"unknown label {label!r} in --extra")
        for path in images_in(Path(folder)):
            paths.append(path); labels.append(label); sources.append("local")
    print("samples:", dict(Counter(labels)), "| web:", sources.count("web"), "local:", sources.count("local"))

    torch.set_num_threads(max(1, torch.get_num_threads()))
    backbone, _ = build_backbone(args.backbone, pretrained=True)
    backbone.eval()
    features, kept = extract(paths, backbone, args.backbone)
    labels = [labels[i] for i in kept]
    sources = np.array([sources[i] for i in kept])
    classes = sorted(set(labels))
    y = np.array([classes.index(label) for label in labels])

    def fit(x, target):
        return LogisticRegression(C=args.C, max_iter=3000, class_weight="balanced").fit(x, target)

    # ---- cross-validated estimate: each image named by a model that never saw it
    probs = np.zeros((len(y), len(classes)), dtype=np.float64)
    for train, test in StratifiedKFold(5, shuffle=True, random_state=args.seed).split(features, y):
        probs[test] = fit(features[train], y[train]).predict_proba(features[test])
    pred = probs.argmax(1)
    confident = probs.max(1) >= NAMING_CONFIDENCE
    kinds = np.array([LABELS[c][1] for c in classes])
    web = sources == "web"

    def rate(mask) -> float:
        return float((pred[mask] == y[mask]).mean()) if mask.any() else float("nan")

    per_class = {}
    for index, name in enumerate(classes):
        mask = web & (y == index)
        if mask.any():
            per_class[name] = {
                "images": int(mask.sum()),
                "recall": round(rate(mask), 3),
                "most_confused_with": classes[int(Counter(pred[mask & (pred != y)]).most_common(1)[0][0])]
                if (mask & (pred != y)).any() else None,
            }
    metrics = {
        "method": "5-fold cross-validation, web images only",
        "web_images": int(web.sum()),
        "accuracy": round(rate(web), 4),
        "kind_accuracy": round(float((kinds[pred[web]] == kinds[y[web]]).mean()), 4),
        "confident_share": round(float(confident[web].mean()), 4),
        "accuracy_when_confident": round(rate(web & confident), 4),
        "radiograph_vs_not_accuracy": round(float(
            (np.isin(kinds[pred[web]], ["not_medical"]) == np.isin(kinds[y[web]], ["not_medical"])).mean()), 4),
        "per_class": per_class,
    }
    print(f"\nCV on {metrics['web_images']} web images: accuracy {metrics['accuracy']:.3f} | "
          f"kind accuracy {metrics['kind_accuracy']:.3f} | photo/document vs medical "
          f"{metrics['radiograph_vs_not_accuracy']:.3f} | confident on {metrics['confident_share']:.0%} "
          f"with accuracy {metrics['accuracy_when_confident']:.3f}")
    for name, row in per_class.items():
        print(f"  {name:16s} n={row['images']:3d} recall={row['recall']:.2f}"
              + (f"  (mostly confused with {row['most_confused_with']})" if row["most_confused_with"] else ""))

    # ---- deployed model: all images
    final = fit(features, y)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "backbone": args.backbone,
            "backbone_state_dict": {k: v.cpu() for k, v in backbone.state_dict().items()},
            "classes": classes,
            "weight": torch.tensor(final.coef_, dtype=torch.float32),
            "bias": torch.tensor(final.intercept_, dtype=torch.float32),
            "metrics": metrics,
            "samples": dict(Counter(labels)),
            "fitted_at": datetime.now(timezone.utc).isoformat(),
        },
        args.out,
    )
    print(f"\nSaved {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
