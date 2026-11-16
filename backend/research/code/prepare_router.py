"""Build the body-region router dataset: spine vs knee.

spine: all 338 real JUST images + 1,000 Spinal-AI2024 images (seeded sample)
knee:  1,338 knee crops sampled across KL grades from the Chen train split
Split 70/15/15 stratified, seed 0. Files are hard-linked.
"""
from __future__ import annotations

import json
import os
import random
import shutil
from pathlib import Path

from common import DATA_DIR

OUT = DATA_DIR / "router"


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main() -> None:
    rng = random.Random(0)
    spine = sorted((DATA_DIR / "spine_just" / "all").rglob("*.jpg"))
    ai = sorted((DATA_DIR / "spinal_ai" / "train").rglob("*.jpg"))
    rng.shuffle(ai)
    spine += ai[:1000]
    knee = sorted((DATA_DIR / "knee" / "train").rglob("*.png"))
    rng.shuffle(knee)
    knee = knee[: len(spine)]
    if OUT.exists():
        shutil.rmtree(OUT)
    counts = {}
    for cls, files in (("spine", spine), ("knee", knee)):
        files = list(files)
        rng.shuffle(files)
        n = len(files)
        n_val, n_test = int(n * 0.15), int(n * 0.15)
        parts = {"test": files[:n_test], "val": files[n_test:n_test + n_val], "train": files[n_test + n_val:]}
        for split, fs in parts.items():
            for f in fs:
                link(f, OUT / split / cls / f"{f.parent.name}_{f.name}")
            counts[f"{split}/{cls}"] = len(fs)
    (OUT / "summary.json").write_text(json.dumps(counts, indent=1), encoding="utf-8")
    print(counts)


if __name__ == "__main__":
    main()
