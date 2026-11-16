"""Prepare the Chen (2018) knee OA dataset: Mendeley 10.17632/56rmx5bjcr.1 (CC BY 4.0).

Verifies the zip's SHA-256 against the value published by Mendeley, then extracts
only the KL-graded 224x224 classification crops (ClsKLData/kneeKL224) into
    data/knee/{train,val,test}/{kl0..kl4}/*.png
keeping the authors' own train/val/test split so results are comparable with
Chen et al. 2019 and Pi et al. 2023. The `auto_test` folder (automatically
detected crops without manual check) is ignored.
"""
from __future__ import annotations

import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

from common import DATA_DIR

ZIP = DATA_DIR / "_downloads" / "knee_mendeley" / "KneeXrayData.zip"
EXPECTED_SHA256 = "3b4b93b3a3e2e2f059684f5d2b8bbd05aa7776d0199365fc6db51b93dc667505"
OUT = DATA_DIR / "knee"
PATTERN = re.compile(r"kneeKL224/(train|val|test)/([0-4])/([^/]+\.(?:png|jpg|jpeg))$", re.IGNORECASE)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    digest = sha256(ZIP)
    print("sha256", digest)
    if digest != EXPECTED_SHA256:
        raise SystemExit("SHA-256 mismatch — download incomplete or corrupted; not extracting.")
    counts: Counter = Counter()
    with zipfile.ZipFile(ZIP) as z:
        names = z.namelist()
        print("entries in zip:", len(names))
        for name in names:
            m = PATTERN.search(name)
            if not m:
                continue
            split, grade, fname = m.group(1).lower(), m.group(2), m.group(3)
            target = OUT / split / f"kl{grade}" / fname
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, open(target, "wb") as dst:
                dst.write(src.read())
            counts[(split, f"kl{grade}")] += 1
    summary = {}
    for split in ("train", "val", "test"):
        summary[split] = {f"kl{g}": counts[(split, f"kl{g}")] for g in range(5)}
        summary[split]["total"] = sum(summary[split].values())
    summary["sha256"] = digest
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
