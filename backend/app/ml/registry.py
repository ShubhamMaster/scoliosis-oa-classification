"""Model registry — loads, warms and serves the three networks.

Everything is loaded once at application startup and kept resident, so a scan
request never pays for weight loading, CUDA context creation or the first-call
kernel autotuning that would otherwise add seconds to the very first upload.

Checkpoint contract (written by `ml/train.py`):

    {
      "branch":      "spine" | "knee" | "router",
      "backbone":    "resnet50",
      "class_codes": ["normal", "mild", ...],
      "state_dict":  {...},
      "metrics":     {"accuracy": 0.91, ...},
      "trained_at":  "2026-05-01T10:00:00Z",
      "dataset":     {"name": "...", "train_images": 4200}
    }

When a checkpoint is missing the branch still serves, but it runs on an
ImageNet-pretrained trunk with an untrained head. Every response from such a
branch is marked `calibrated: false` and the UI shows a prominent banner —
the system never presents an uncalibrated score as a clinical result.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from ..config import settings
from .architectures import OrthoNet, RegionRouter, build_model
from .grading import BODY_REGIONS, SCALES

logger = logging.getLogger(__name__)

# Default backbone per branch; override in a checkpoint or via train.py.
DEFAULT_BACKBONES = {"spine": "resnet50", "knee": "densenet121"}

CHECKPOINT_NAMES = {
    "spine": "spine_scoliosis.pt",
    "knee": "knee_osteoarthritis.pt",
    "router": "region_router.pt",
}


@dataclass
class BranchInfo:
    """Everything the API needs to describe one loaded branch."""

    key: str
    backbone: str
    num_classes: int
    class_codes: list[str]
    calibrated: bool
    checkpoint: str | None = None
    trained_at: str | None = None
    metrics: dict = field(default_factory=dict)
    dataset: dict = field(default_factory=dict)
    parameters: int = 0
    warm_latency_ms: float | None = None

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "backbone": self.backbone,
            "num_classes": self.num_classes,
            "class_codes": self.class_codes,
            "calibrated": self.calibrated,
            "checkpoint": self.checkpoint,
            "trained_at": self.trained_at,
            "metrics": self.metrics,
            "dataset": self.dataset,
            "parameters": self.parameters,
            "warm_latency_ms": self.warm_latency_ms,
        }


def resolve_device(preference: str = "auto") -> torch.device:
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if preference == "cuda" and not torch.cuda.is_available():
        logger.warning("SOA_DEVICE=cuda requested but no CUDA device is visible; using CPU.")
        return torch.device("cpu")
    return torch.device(preference)


class ModelRegistry:
    """Thread-safe holder for the router and the two diagnostic branches."""

    def __init__(self) -> None:
        self.device = resolve_device(settings.device)
        self.image_size = settings.image_size
        self.models: dict[str, OrthoNet] = {}
        self.router: RegionRouter | None = None
        self.info: dict[str, BranchInfo] = {}
        self.router_info: BranchInfo | None = None
        self.loaded = False
        self.load_seconds: float | None = None
        # Inference is not re-entrant across threads for hook-based Grad-CAM,
        # so one lock per branch serialises access without blocking the router.
        self._locks: dict[str, threading.Lock] = {}

    # -- loading ------------------------------------------------------------
    def load(self) -> None:
        if self.loaded:
            return
        started = time.perf_counter()

        if settings.torch_threads > 0:
            torch.set_num_threads(settings.torch_threads)

        for region in BODY_REGIONS:
            self._load_branch(region)
        self._load_router()

        if settings.warmup_on_startup:
            self.warmup()

        self.loaded = True
        self.load_seconds = round(time.perf_counter() - started, 3)
        logger.info(
            "Model registry ready on %s in %.2fs (calibrated: %s)",
            self.device,
            self.load_seconds,
            ", ".join(k for k, v in self.info.items() if v.calibrated) or "none",
        )

    def _checkpoint_path(self, key: str) -> Path:
        return settings.weights_dir / CHECKPOINT_NAMES[key]

    def _load_branch(self, region: str) -> None:
        scale = SCALES[region]
        path = self._checkpoint_path(region)
        checkpoint: dict | None = None

        if path.exists():
            try:
                checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            except Exception:  # noqa: BLE001 - a bad checkpoint must not block startup
                logger.exception("Failed to read checkpoint %s; falling back to untrained head.", path)
                checkpoint = None

        backbone = (checkpoint or {}).get("backbone", DEFAULT_BACKBONES[region])
        class_codes = (checkpoint or {}).get("class_codes", scale.class_names)

        model = build_model(
            region,
            backbone,
            len(class_codes),
            pretrained=checkpoint is None,
            gradcam_safe=True,
        )

        calibrated = False
        if checkpoint is not None:
            missing, unexpected = model.load_state_dict(checkpoint["state_dict"], strict=False)
            if missing or unexpected:
                logger.warning(
                    "Checkpoint %s loaded with %d missing / %d unexpected keys.",
                    path.name,
                    len(missing),
                    len(unexpected),
                )
            calibrated = True

        model.eval().to(self.device)
        for param in model.parameters():
            param.requires_grad_(False)
        # Grad-CAM needs gradients w.r.t. activations, not weights: the trunk
        # stays frozen while `enable_grad` still lets activations carry grad.
        for param in model.features.parameters():
            param.requires_grad_(True)

        self.models[region] = model
        self._locks[region] = threading.Lock()
        self.info[region] = BranchInfo(
            key=region,
            backbone=backbone,
            num_classes=len(class_codes),
            class_codes=class_codes,
            calibrated=calibrated,
            checkpoint=path.name if calibrated else None,
            trained_at=(checkpoint or {}).get("trained_at"),
            metrics=(checkpoint or {}).get("metrics", {}),
            dataset=(checkpoint or {}).get("dataset", {}),
            parameters=sum(p.numel() for p in model.parameters()),
        )

    def _load_router(self) -> None:
        path = self._checkpoint_path("router")
        checkpoint: dict | None = None
        if path.exists():
            try:
                checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            except Exception:  # noqa: BLE001
                logger.exception("Failed to read router checkpoint %s.", path)

        router = RegionRouter(len(BODY_REGIONS), pretrained=checkpoint is None)
        calibrated = False
        if checkpoint is not None:
            router.load_state_dict(checkpoint["state_dict"], strict=False)
            calibrated = True

        router.eval().to(self.device)
        for param in router.parameters():
            param.requires_grad_(False)

        self.router = router
        self._locks["router"] = threading.Lock()
        self.router_info = BranchInfo(
            key="router",
            backbone="mobilenet_v3_small",
            num_classes=len(BODY_REGIONS),
            class_codes=list(BODY_REGIONS),
            calibrated=calibrated,
            checkpoint=path.name if calibrated else None,
            trained_at=(checkpoint or {}).get("trained_at"),
            metrics=(checkpoint or {}).get("metrics", {}),
            parameters=sum(p.numel() for p in router.parameters()),
        )

    # -- warmup -------------------------------------------------------------
    def warmup(self) -> None:
        """Run one dummy pass per network so the first real scan is not slow."""
        dummy = torch.zeros(1, 3, self.image_size, self.image_size, device=self.device)
        with torch.inference_mode():
            for key, model in self.models.items():
                started = time.perf_counter()
                model(dummy)
                self.info[key].warm_latency_ms = round((time.perf_counter() - started) * 1000, 2)
            if self.router is not None:
                started = time.perf_counter()
                self.router(dummy)
                if self.router_info:
                    self.router_info.warm_latency_ms = round(
                        (time.perf_counter() - started) * 1000, 2
                    )
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    # -- accessors ----------------------------------------------------------
    def branch(self, region: str) -> OrthoNet:
        if not self.loaded:
            self.load()
        return self.models[region]

    def lock(self, key: str) -> threading.Lock:
        return self._locks.setdefault(key, threading.Lock())

    def to_tensor(self, array: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(array).unsqueeze(0).to(self.device)

    @property
    def any_calibrated(self) -> bool:
        return any(info.calibrated for info in self.info.values())

    def status(self) -> dict:
        return {
            "loaded": self.loaded,
            "device": str(self.device),
            "cuda_available": torch.cuda.is_available(),
            "torch_version": torch.__version__,
            "image_size": self.image_size,
            "load_seconds": self.load_seconds,
            "any_calibrated": self.any_calibrated,
            "branches": {k: v.to_dict() for k, v in self.info.items()},
            "router": self.router_info.to_dict() if self.router_info else None,
        }


registry = ModelRegistry()
