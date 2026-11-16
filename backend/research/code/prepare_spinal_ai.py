"""Prepare Spinal-AI2024 (CurvNet, Pattern Recognition 2025) for the spine branch.

Ground truth: three Cobb angles per image (PT, MT, TL order as in AASCE). The
clinical severity label is derived from the LARGEST of the three (the major
curve), using the bands in orthoscan/app/ml/grading.py:
    normal <10, mild 10-25, moderate 25-40, severe >=40 degrees.

Split (as recommended by the authors, test = subset5):
    train = subset1 + subset2 + subset3 (12,000)   val = subset4 (4,000)   test = subset5 (4,000)
Files are hard-linked (same NTFS volume), not copied.

Creates data/spinal_ai/{train,val,test}/<band>/*.jpg and angles.csv per split
(filename, angle_deg = major Cobb angle; plus pt, mt, tl columns).
"""
from __future__ import annotations

import csv
import json
import os
import shutil
from collections import Counter
from pathlib import Path

from common import DATA_DIR
from app.ml.grading import severity_for_angle  # noqa: E402  (sys.path set by common)

SRC = DATA_DIR / "_downloads" / "spinal_ai2024"
OUT = DATA_DIR / "spinal_ai"
SPLIT_OF_SUBSET = {1: "train", 2: "train", 3: "train", 4: "val", 5: "test"}


def read_gt(path: Path) -> dict[str, tuple[float, float, float]]:
    gt = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        name, a, b, c = line.strip().split(",")
        gt[name] = (float(a), float(b), float(c))
    return gt


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    gt = read_gt(SRC / "Cobb_spinal-AI2024-train_gt.txt") | read_gt(SRC / "Cobb_spinal-AI2024-test_gt.txt")
    rows = {s: [] for s in ("train", "val", "test")}
    missing = 0
    for subset, split in SPLIT_OF_SUBSET.items():
        for img in sorted((SRC / f"Spinal-AI2024-subset{subset}").iterdir()):
            if img.name not in gt:
                missing += 1
                continue
            pt, mt, tl = gt[img.name]
            major = max(pt, mt, tl)
            band = severity_for_angle(major).code
            link(img, OUT / split / band / img.name)
            rows[split].append((img.name, major, pt, mt, tl, band))
    for split, r in rows.items():
        with open(OUT / split / "angles.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["filename", "angle_deg", "pt", "mt", "tl", "band"])
            w.writerows(r)
    summary = {split: {"n": len(r), "bands": dict(Counter(x[5] for x in r)),
                       "angle_min": min(x[1] for x in r), "angle_max": max(x[1] for x in r),
                       "angle_mean": sum(x[1] for x in r) / len(r)} for split, r in rows.items()}
    summary["missing_gt"] = missing
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
