"""Fit the input scope gate (`weights/scope_gate.pt`) from in-scope radiographs.

The gate rejects uploads that do not resemble the radiographs the networks were
trained on (see `app/ml/scope_gate.py`). It is fitted on in-scope data only:

    --data/knee/{train,val,test}/<grade>/*.png        knee joint crops (K1)
    --data/spinal_ai/{train,test}/<band>/*.png        synthetic spines (S2)
    --data/spine_just/all/<class>/*.jpg               real spines (S1)

Bank images come from the training splits; thresholds are the 99.5th percentile of
nearest-neighbour distance on held-out in-scope images (leave-one-out for the small
real-spine set). `--ood DIR` (optional) reports how many images of a folder of
out-of-scope pictures are rejected — it is never used for fitting.

    python scripts/fit_scope_gate.py --data "E:/.../03_experiments/data" --ood path/to/other_images
"""

from __future__ import annotations

import argparse
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

BACKEND_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_ROOT))

from app.config import settings  # noqa: E402
from app.ml.preprocess import preprocess  # noqa: E402
from app.ml.registry import registry  # noqa: E402
from app.ml.scope_gate import (  # noqa: E402
    GATE_FILENAME,
    GATE_VERSION,
    ScopeGate,
    build_imagenet_trunk,
    router_fingerprint,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
QUANTILE = 0.995

# name, region, bank source (dir, max images), held-out calibration sources (None = leave-one-out)
GROUPS = [
    ("knee", "knee", ("knee/train", 2000), [("knee/val", 500), ("knee/test", 700)]),
    ("spine_synthetic", "spine", ("spinal_ai/train", 2000), [("spinal_ai/test", 800)]),
    ("spine_real", "spine", ("spine_just/all", 100000), None),
]


def list_images(directory: Path, limit: int, rng: random.Random) -> list[Path]:
    files = sorted(p for p in directory.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
    rng.shuffle(files)
    return files[:limit]


class Embedder:
    def __init__(self) -> None:
        registry.load()
        self.router = registry.router
        self.imagenet = build_imagenet_trunk().to(registry.device)
        self.size = registry.size_for("router")

    @torch.inference_mode()
    def __call__(self, files: list[Path], label: str) -> dict[str, torch.Tensor]:
        out = {"router": [], "imagenet": []}
        for index, path in enumerate(files, 1):
            try:
                tensor = registry.to_tensor(preprocess(path.read_bytes(), size=self.size).tensor_input)
            except Exception as exc:  # noqa: BLE001
                print(f"  skipped {path.name}: {exc}")
                continue
            out["router"].append(self.router.pool(self.router.features(tensor)).flatten(1))
            out["imagenet"].append(self.imagenet(tensor).mean(dim=(2, 3)))
            if index % 500 == 0:
                print(f"  {label}: {index}/{len(files)}", flush=True)
        return {
            key: torch.nn.functional.normalize(torch.cat(values), dim=1).cpu()
            for key, values in out.items()
        }


def nearest(bank: torch.Tensor, queries: torch.Tensor, *, exclude_self: bool = False) -> torch.Tensor:
    similarity = queries @ bank.T
    if exclude_self:
        similarity.fill_diagonal_(-2.0)
    return torch.sqrt(torch.clamp(2 - 2 * similarity.max(dim=1).values, min=0))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="experiments data directory")
    parser.add_argument("--ood", type=Path, default=None, help="folder of out-of-scope images to report on")
    parser.add_argument("--out", type=Path, default=settings.weights_dir / GATE_FILENAME)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    embed = Embedder()
    if not (registry.router_info and registry.router_info.calibrated):
        parser.error("Install the trained router first (scripts/install_weights.py).")

    banks = {"router": [], "imagenet": []}
    labels: list[int] = []
    thresholds = {"router": [], "imagenet": []}
    groups, calibration = [], {}

    embedded = []
    for index, (name, region, (bank_dir, bank_max), _cal) in enumerate(GROUPS):
        files = list_images(args.data / bank_dir, bank_max, rng)
        if not files:
            parser.error(f"No images under {args.data / bank_dir}")
        features = embed(files, name)
        embedded.append(features)
        for key in banks:
            banks[key].append(features[key])
        labels += [index] * len(features["router"])
        groups.append({"name": name, "region": region, "count": len(features["router"])})
        print(f"bank {name}: {len(features['router'])} images")

    full = {key: torch.cat(parts) for key, parts in banks.items()}

    for index, (name, _region, _bank, cal_sources) in enumerate(GROUPS):
        if cal_sources is None:
            scores = {k: nearest(embedded[index][k], embedded[index][k].clone(), exclude_self=True) for k in full}
            how = "leave-one-out"
        else:
            files = [f for directory, limit in cal_sources for f in list_images(args.data / directory, limit, rng)]
            features = embed(files, f"{name} calibration")
            scores = {k: nearest(full[k], features[k]) for k in full}
            how = f"{len(files)} held-out images"
        calibration[name] = {"method": how}
        for key in full:
            threshold = float(torch.quantile(scores[key], QUANTILE))
            thresholds[key].append(threshold)
            calibration[name][key] = {
                "threshold": round(threshold, 4),
                "median": round(float(scores[key].median()), 4),
                "max": round(float(scores[key].max()), 4),
            }
        fused = sum(scores[k] / thresholds[k][index] for k in full) / len(full)
        calibration[name]["accept_rate"] = round(float((fused <= 1.0).float().mean()), 4)
        print(f"calibrated {name} ({how}): accept rate {calibration[name]['accept_rate']:.4f}")

    payload = {
        "version": GATE_VERSION,
        "image_size": embed.size,
        "groups": groups,
        "labels": torch.tensor(labels, dtype=torch.int16),
        "banks": {k: v.half() for k, v in full.items()},
        "thresholds": thresholds,
        "quantile": QUANTILE,
        "calibration": calibration,
        "validation": {},
        "router_fingerprint": router_fingerprint(registry.router.state_dict()),
        "imagenet_state_dict": {k: v.cpu() for k, v in embed.imagenet.state_dict().items()},
        "fitted_at": datetime.now(timezone.utc).isoformat(),
    }

    if args.ood and args.ood.is_dir():
        gate = ScopeGate(payload, registry.device)
        files = list_images(args.ood, 100000, rng)
        rejected, rows = 0, []
        for path in files:
            raw = path.read_bytes()
            try:
                tensor = registry.to_tensor(preprocess(raw, size=embed.size).tensor_input)
            except Exception:  # noqa: BLE001 - undecodable files never reach the networks anyway
                continue
            with torch.inference_mode():
                pooled = registry.router.pool(registry.router.features(tensor)).flatten(1)
            decision = gate.check(router_pooled=pooled, tensor=tensor, raw=raw)
            rejected += not decision.accepted
            rows.append((decision.score, path.name, decision.accepted))
        for score, name, accepted in sorted(rows):
            print(f"  {'ACCEPTED' if accepted else 'rejected'}  score={score:.2f}  {name}")
        payload["validation"] = {"out_of_scope_images": len(rows), "rejected": rejected}
        print(f"out-of-scope folder: {rejected}/{len(rows)} rejected")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.out)
    print(f"\nSaved {args.out} ({args.out.stat().st_size / 1e6:.1f} MB). Restart the API to use it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
