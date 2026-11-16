"""Prepare the JUST scoliosis / spondylolisthesis / normal spine X-ray dataset.

Source: Fraiwan et al., Mendeley Data 10.17632/xkt857dsxk.1 (CC BY 4.0).
`ImagesOriginalSize.zip` holds ScolFinal/ SpondFinal/ NormalFinal/ with 338 JPEGs.
File names encode "<id>,<class letter>,<sex>,<age>_..." — the numeric id is NOT a
unique patient key (the same number appears with different sex/age), so folds
are stratified by class at image level and this is stated in the paper.

Creates:
  data/spine_just/all/{normal,scoliosis,spondylolisthesis}/*.jpg
  data/spine_just/fold{k}/{train,val,test}/<class>/*.jpg   (5 folds, k=0..4)
      test = fold k, val = fold (k+1) % 5, train = the other three
  data/spine_just/splits.json  (image -> fold assignment, seed 0)
"""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from common import DATA_DIR

SRC = DATA_DIR / "_downloads" / "spine_just_mendeley" / "ImagesOriginalSize.zip"
OUT = DATA_DIR / "spine_just"
CLASS_OF_DIR = {"NormalFinal": "normal", "ScolFinal": "scoliosis", "SpondFinal": "spondylolisthesis"}
CLASSES = ["normal", "scoliosis", "spondylolisthesis"]


def main() -> None:
    all_dir = OUT / "all"
    if all_dir.exists():
        shutil.rmtree(OUT)
    with zipfile.ZipFile(SRC) as z:
        for name in z.namelist():
            if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            top = name.split("/")[0]
            cls = CLASS_OF_DIR[top]
            target = all_dir / cls / Path(name).name
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)

    files, labels = [], []
    for cls in CLASSES:
        for p in sorted((all_dir / cls).iterdir()):
            files.append(p)
            labels.append(cls)
    files_arr = np.array([str(p) for p in files])
    labels_arr = np.array(labels)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    fold_of = {}
    for k, (_, test_idx) in enumerate(skf.split(files_arr, labels_arr)):
        for i in test_idx:
            fold_of[Path(files_arr[i]).name] = k

    for k in range(5):
        for p, cls in zip(files, labels):
            f = fold_of[p.name]
            split = "test" if f == k else ("val" if f == (k + 1) % 5 else "train")
            dst = OUT / f"fold{k}" / split / cls / p.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)

    counts = {cls: int((labels_arr == cls).sum()) for cls in CLASSES}
    (OUT / "splits.json").write_text(json.dumps({"seed": 0, "n_folds": 5, "counts": counts,
                                                 "fold_of": fold_of}, indent=1), encoding="utf-8")
    print("images:", len(files), counts)
    for k in range(5):
        print(f"fold{k}:", {s: sum(1 for _ in (OUT / f"fold{k}" / s).rglob("*.jpg")) for s in ["train", "val", "test"]})


if __name__ == "__main__":
    main()
