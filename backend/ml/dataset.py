"""Dataset plumbing for training the two diagnostic branches.

Expected layout — one directory per class, named with the class codes from
`app/ml/grading.py`:

    data/
      spine/
        train/{normal,mild,moderate,severe}/*.png
        val/{normal,mild,moderate,severe}/*.png
      knee/
        train/{kl0,kl1,kl2,kl3,kl4}/*.png
        val/{kl0,kl1,kl2,kl3,kl4}/*.png
      router/
        train/{spine,knee}/*.png
        val/{spine,knee}/*.png

Optional Cobb angle supervision: place a `angles.csv` beside the split with
`filename,angle_deg` rows. Files without an entry are trained with the
classification loss only, so a partially annotated dataset still works.

Public knee OA datasets (e.g. the OAI/Kaggle KL-graded knee sets) and public
spinal AP/PA collections already ship in this shape or convert to it with a
single move; the synopsis' plan of using public data plus augmentation maps
directly onto this loader.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ml.preprocess import IMAGENET_MEAN, IMAGENET_STD, decode_image, preprocess  # noqa: E402

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


class RadiographDataset(Dataset):
    """Loads a class-per-directory split and applies training augmentation.

    Augmentation is deliberately conservative and anatomy-aware:
    * No vertical flips — an upside-down radiograph is not a real input.
    * Horizontal flips only for knees (left/right knees are both valid);
      flipping a spine would invert the curve direction and corrupt the label.
    * Small rotations and shifts model patient positioning variance.
    * Brightness/contrast jitter models exposure differences between machines.
    """

    def __init__(
        self,
        root: Path,
        class_codes: list[str],
        *,
        image_size: int = 320,
        train: bool = False,
        allow_hflip: bool = False,
        angles_csv: Path | None = None,
    ) -> None:
        self.root = Path(root)
        self.class_codes = list(class_codes)
        self.class_to_index = {code: i for i, code in enumerate(self.class_codes)}
        self.image_size = image_size
        self.train = train
        self.allow_hflip = allow_hflip

        self.samples: list[tuple[Path, int]] = []
        for code in self.class_codes:
            class_dir = self.root / code
            if not class_dir.is_dir():
                continue
            for path in sorted(class_dir.rglob("*")):
                if path.suffix.lower() in IMAGE_EXTENSIONS:
                    self.samples.append((path, self.class_to_index[code]))

        if not self.samples:
            raise FileNotFoundError(
                f"No images found under {self.root}. Expected subdirectories: {self.class_codes}"
            )

        self.angles: dict[str, float] = {}
        csv_path = angles_csv or (self.root / "angles.csv")
        if csv_path.exists():
            with csv_path.open(newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    try:
                        self.angles[row["filename"].strip()] = float(row["angle_deg"])
                    except (KeyError, ValueError):
                        continue

    def __len__(self) -> int:
        return len(self.samples)

    def class_counts(self) -> list[int]:
        counts = [0] * len(self.class_codes)
        for _, label in self.samples:
            counts[label] += 1
        return counts

    def class_weights(self) -> torch.Tensor:
        """Inverse-frequency weights for the loss — the synopsis' imbalance fix."""
        counts = np.array(self.class_counts(), dtype=np.float32)
        counts[counts == 0] = 1.0
        weights = counts.sum() / (len(counts) * counts)
        return torch.tensor(weights, dtype=torch.float32)

    def sampler(self) -> WeightedRandomSampler:
        """Oversamples minority grades so each batch stays balanced."""
        counts = self.class_counts()
        per_sample = [1.0 / max(1, counts[label]) for _, label in self.samples]
        return WeightedRandomSampler(per_sample, num_samples=len(self.samples), replacement=True)

    def _augment(self, gray: np.ndarray) -> np.ndarray:
        size = gray.shape[0]

        if self.allow_hflip and random.random() < 0.5:
            gray = cv2.flip(gray, 1)

        if random.random() < 0.8:
            angle = random.uniform(-8.0, 8.0)
            scale = random.uniform(0.94, 1.06)
            tx = random.uniform(-0.04, 0.04) * size
            ty = random.uniform(-0.04, 0.04) * size
            matrix = cv2.getRotationMatrix2D((size / 2, size / 2), angle, scale)
            matrix[0, 2] += tx
            matrix[1, 2] += ty
            gray = cv2.warpAffine(
                gray, matrix, (size, size), flags=cv2.INTER_LINEAR, borderValue=0
            )

        if random.random() < 0.7:
            alpha = random.uniform(0.85, 1.18)  # contrast
            beta = random.uniform(-18.0, 18.0)  # brightness
            gray = np.clip(gray.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        if random.random() < 0.25:
            noise = np.random.normal(0, random.uniform(2.0, 7.0), gray.shape)
            gray = np.clip(gray.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        # Random erasing simulates occlusions from markers and implants.
        if random.random() < 0.20:
            w = random.randint(size // 14, size // 7)
            h = random.randint(size // 14, size // 7)
            x, y = random.randint(0, size - w), random.randint(0, size - h)
            gray[y : y + h, x : x + w] = random.randint(0, 255)

        return gray

    def _to_tensor(self, gray: np.ndarray) -> torch.Tensor:
        arr = gray.astype(np.float32) / 255.0
        mean, std = float(arr.mean()), float(arr.std())
        if std > 1e-5:
            arr = np.clip((arr - mean) / (std * 4.0) + 0.5, 0.0, 1.0)
        rgb = np.repeat(arr[:, :, None], 3, axis=2)
        rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1).astype(np.float32)))

    def __getitem__(self, index: int) -> dict:
        path, label = self.samples[index]
        raw = path.read_bytes()

        # Validation reuses the exact serving pipeline so offline metrics match
        # what the deployed API will actually produce.
        result = preprocess(raw, size=self.image_size, enhance=True)
        gray = result.display_gray
        if self.train:
            gray = self._augment(gray)
            tensor = self._to_tensor(gray)
        else:
            tensor = torch.from_numpy(result.tensor_input)

        angle = self.angles.get(path.name, -1.0)
        return {
            "image": tensor,
            "label": torch.tensor(label, dtype=torch.long),
            "angle": torch.tensor(angle, dtype=torch.float32),
            "has_angle": torch.tensor(angle >= 0.0),
            "path": str(path),
        }


def verify_readable(root: Path) -> tuple[int, list[str]]:
    """Fast integrity pass — reports files that cannot be decoded."""
    bad: list[str] = []
    count = 0
    for path in Path(root).rglob("*"):
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        count += 1
        try:
            decode_image(path.read_bytes())
        except Exception:  # noqa: BLE001
            bad.append(str(path))
    return count, bad
