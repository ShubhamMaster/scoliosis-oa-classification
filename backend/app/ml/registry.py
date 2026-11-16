"""Model registry — loads, warms and serves the networks.

Everything is loaded once at application startup and kept resident, so a scan
request never pays for weight loading, CUDA context creation or the first-call
kernel autotuning that would otherwise add seconds to the very first upload.

Networks
--------
    spine         ResNet-50, 4 Cobb severity bands + Cobb-angle regression head
    knee          DenseNet-121, Kellgren-Lawrence grades 0-4
    spine_detect  DenseNet-121, normal / scoliosis / spondylolisthesis (optional)
    router        MobileNetV3-small, spine vs knee

Checkpoint contract (written by `ml/train.py` or `scripts/install_weights.py`):

    {
      "branch":      "spine" | "knee" | "spine_detect" | "router",
      "backbone":    "resnet50",
      "class_codes": ["normal", "mild", ...],
      "image_size":  320,                # input side the network was trained at
      "state_dict":  {...},
      "metrics":     {"accuracy": 0.91, ...},
      "trained_at":  "2026-05-01T10:00:00Z",
      "dataset":     {"name": "...", "train_images": 4200}
    }

When a checkpoint is missing the spine/knee branch still serves, but it runs on
an ImageNet-pretrained trunk with an untrained head. Every response from such a
branch is marked `calibrated: false` and the UI shows a prominent banner — the
system never presents an uncalibrated score as a clinical result.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from ..config import settings
from .architectures import OrthoNet, RegionRouter, build_model
from .describer import CHECKPOINT_NAME as DESCRIBER_CHECKPOINT, Describer
from .grading import BODY_REGIONS, SCALES
from .scope_gate import GATE_FILENAME, ScopeGate, router_fingerprint
from .spine_column import CHECKPOINT_NAME as COLUMN_CHECKPOINT, SpineColumnNet

logger = logging.getLogger(__name__)

# Default backbone per branch; override in a checkpoint or via train.py.
DEFAULT_BACKBONES = {"spine": "resnet50", "knee": "densenet121"}

CHECKPOINT_NAMES = {
    "spine": "spine_scoliosis.pt",
    "knee": "knee_osteoarthritis.pt",
    "spine_detect": "spine_detection.pt",
    "router": "region_router.pt",
}

# Extra knee networks soft-voted with the primary one (paper ENS-C).
KNEE_ENSEMBLE_DIR = "knee_ensemble"

# Auxiliary spine network (paper dataset S1): detects normal / scoliosis /
# spondylolisthesis on real radiographs. Optional — never routed to directly.
AUX_BRANCHES = ("spine_detect",)
AUX_DEFAULT_BACKBONE = {"spine_detect": "densenet121"}
AUX_DEFAULT_CLASSES = {"spine_detect": ["normal", "scoliosis", "spondylolisthesis"]}

# Used only when a checkpoint predates the `image_size` field.
DEFAULT_IMAGE_SIZE = {"spine": 320, "knee": 224, "spine_detect": 320, "router": 224}


@dataclass
class BranchInfo:
    """Everything the API needs to describe one loaded network."""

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
    image_size: int = 320
    with_angle_head: bool = False
    tta_hflip: bool = False  # trained/selected with mirrored test-time averaging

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
            "image_size": self.image_size,
            "with_angle_head": self.with_angle_head,
        }


def resolve_device(preference: str = "auto") -> torch.device:
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if preference == "cuda" and not torch.cuda.is_available():
        logger.warning("SOA_DEVICE=cuda requested but no CUDA device is visible; using CPU.")
        return torch.device("cpu")
    return torch.device(preference)


class ModelRegistry:
    """Thread-safe holder for the router and the diagnostic networks."""

    def __init__(self) -> None:
        self.device = resolve_device(settings.device)
        self.image_size = settings.image_size
        self.models: dict[str, OrthoNet] = {}  # spine, knee and (optionally) spine_detect
        self.router: RegionRouter | None = None
        self.info: dict[str, BranchInfo] = {}
        self.router_info: BranchInfo | None = None
        self.scope_gate: ScopeGate | None = None
        # Names what a rejected upload is (hand X-ray, photo, ...); optional.
        self.describer: Describer | None = None
        # Learned spinal-column localiser used to draw the spine markings (optional).
        self.column_model: SpineColumnNet | None = None
        self.column_info: dict = {"enabled": False}
        # Extra members soft-voted with the primary branch network: {branch: [model, ...]}
        self.ensembles: dict[str, list[dict]] = {}  # each: {model, image_size, tta_hflip}
        self.ensemble_info: dict[str, dict] = {}
        self.loaded = False
        self.load_seconds: float | None = None
        # Inference is not re-entrant across threads for hook-based Grad-CAM,
        # so one lock per network serialises access without blocking the router.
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
        for aux in AUX_BRANCHES:
            self._load_aux(aux)
        self._load_knee_ensemble()
        self._load_router()
        self._load_scope_gate()
        self._load_column_model()
        self.describer = Describer.load(settings.weights_dir / DESCRIBER_CHECKPOINT, self.device)
        self._locks["describer"] = threading.Lock()
        if self.describer is None:
            logger.info("No %s — rejections will not name the image.", DESCRIBER_CHECKPOINT)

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

    def _read_checkpoint(self, key: str) -> dict | None:
        path = self._checkpoint_path(key)
        if not path.exists():
            return None
        try:
            return torch.load(path, map_location="cpu", weights_only=False)
        except Exception:  # noqa: BLE001 - a bad checkpoint must not block startup
            logger.exception("Failed to read checkpoint %s; falling back to untrained head.", path)
            return None

    def _load_branch(self, region: str) -> None:
        self._build_network(
            key=region,
            checkpoint=self._read_checkpoint(region),
            default_backbone=DEFAULT_BACKBONES[region],
            default_classes=SCALES[region].class_names,
            default_angle_head=(region == "spine"),
        )

    def _load_aux(self, key: str) -> None:
        """Load an optional auxiliary network; no checkpoint means 'not served'."""
        checkpoint = self._read_checkpoint(key)
        if checkpoint is None:
            logger.info("No %s checkpoint in %s — auxiliary network disabled.", key, settings.weights_dir)
            return
        self._build_network(
            key=key,
            checkpoint=checkpoint,
            default_backbone=AUX_DEFAULT_BACKBONE[key],
            default_classes=AUX_DEFAULT_CLASSES[key],
            default_angle_head=False,
        )

    def _build_network(
        self,
        *,
        key: str,
        checkpoint: dict | None,
        default_backbone: str,
        default_classes: list[str],
        default_angle_head: bool,
    ) -> None:
        path = self._checkpoint_path(key)
        backbone = (checkpoint or {}).get("backbone", default_backbone)
        class_codes = (checkpoint or {}).get("class_codes", default_classes)
        image_size = int(
            (checkpoint or {}).get("image_size") or DEFAULT_IMAGE_SIZE.get(key, self.image_size)
        )
        with_angle = bool((checkpoint or {}).get("with_angle_head", default_angle_head))

        model = build_model(
            "spine" if with_angle else "knee",  # the branch name only toggles the angle head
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

        self.models[key] = model
        self._locks[key] = threading.Lock()
        self.info[key] = BranchInfo(
            key=key,
            backbone=backbone,
            num_classes=len(class_codes),
            class_codes=class_codes,
            calibrated=calibrated,
            checkpoint=path.name if calibrated else None,
            trained_at=(checkpoint or {}).get("trained_at"),
            metrics=(checkpoint or {}).get("metrics", {}),
            dataset=(checkpoint or {}).get("dataset", {}),
            parameters=sum(p.numel() for p in model.parameters()),
            image_size=image_size,
            with_angle_head=with_angle,
            tta_hflip=bool((checkpoint or {}).get("tta_hflip", False)),
        )

    def _load_knee_ensemble(self) -> None:
        """Load the extra knee networks; any incompatibility disables the ensemble entirely."""
        self.ensembles.pop("knee", None)
        self.ensemble_info.pop("knee", None)
        directory = settings.weights_dir / KNEE_ENSEMBLE_DIR
        primary = self.info.get("knee")
        if not settings.knee_ensemble_enabled or primary is None or not primary.calibrated:
            return
        paths = sorted(directory.glob("*.pt")) if directory.is_dir() else []
        if not paths:
            logger.info("No knee ensemble in %s — serving the single knee network.", directory)
            return

        members: list[dict] = []
        described = [{"backbone": primary.backbone, "checkpoint": primary.checkpoint}]
        try:
            for path in paths:
                checkpoint = torch.load(path, map_location="cpu", weights_only=False)
                if checkpoint["class_codes"] != primary.class_codes:
                    raise ValueError(f"{path.name} does not match the primary knee network")
                model = build_model(
                    "knee", checkpoint["backbone"], len(primary.class_codes), pretrained=False
                )
                model.load_state_dict(checkpoint["state_dict"])
                model.eval().to(self.device)
                for param in model.parameters():
                    param.requires_grad_(False)
                members.append(
                    {
                        "model": model,
                        "image_size": int(checkpoint["image_size"]),
                        "tta_hflip": bool(checkpoint.get("tta_hflip", False)),
                    }
                )
                described.append(
                    {
                        "backbone": checkpoint["backbone"],
                        "checkpoint": path.name,
                        "image_size": int(checkpoint["image_size"]),
                    }
                )
        except Exception:  # noqa: BLE001 - a partial ensemble would not be the published one
            logger.exception("Knee ensemble could not be loaded; serving the single knee network.")
            return

        meta_path = directory / "ensemble.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.ensembles["knee"] = members
        self.ensemble_info["knee"] = {
            "name": meta.get("name", "knee ensemble"),
            "description": meta.get("description", "Soft vote over the trained knee networks"),
            "size": len(members) + 1,
            "members": described,
            "metrics": meta.get("metrics", {}),
        }
        self._locks["knee_ensemble"] = threading.Lock()
        logger.info("Knee ensemble ready: %d networks soft-voted.", len(members) + 1)

    def _load_router(self) -> None:
        path = self._checkpoint_path("router")
        checkpoint = self._read_checkpoint("router")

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
            dataset=(checkpoint or {}).get("dataset", {}),
            parameters=sum(p.numel() for p in router.parameters()),
            image_size=int((checkpoint or {}).get("image_size") or DEFAULT_IMAGE_SIZE["router"]),
        )

    def _load_scope_gate(self) -> None:
        """Load the input gate; it is only valid for the router it was fitted with."""
        self.scope_gate = None
        if not settings.scope_gate_enabled:
            logger.warning("Scope gate disabled by configuration — any image will be graded.")
            return
        gate = ScopeGate.load(settings.weights_dir / GATE_FILENAME, self.device)
        if gate is None:
            logger.warning(
                "No scope gate in %s — out-of-scope images will NOT be rejected. "
                "Run scripts/fit_scope_gate.py.",
                settings.weights_dir,
            )
            return
        if self.router is None or gate.router_fingerprint != router_fingerprint(self.router.state_dict()):
            logger.warning(
                "Scope gate was fitted with different router weights; ignoring it. "
                "Re-run scripts/fit_scope_gate.py."
            )
            return
        self.scope_gate = gate
        logger.info("Scope gate ready (%d reference radiographs).", int(gate.labels.numel()))

    def _load_column_model(self) -> None:
        self.column_model, self.column_info = None, {"enabled": False}
        path = settings.weights_dir / COLUMN_CHECKPOINT
        if not path.exists():
            logger.info("No %s — spine markings fall back to the geometric trace.", COLUMN_CHECKPOINT)
            return
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            model = SpineColumnNet(pretrained=False)
            model.load_state_dict(checkpoint["state_dict"])
        except Exception:  # noqa: BLE001
            logger.exception("Failed to load %s; using the geometric trace.", path.name)
            return
        model.eval().to(self.device)
        for param in model.parameters():
            param.requires_grad_(False)
        self.column_model = model
        self._locks["spine_column"] = threading.Lock()
        self.column_info = {
            "enabled": True,
            "backbone": checkpoint.get("backbone"),
            "image_size": int(checkpoint.get("image_size", 320)),
            "metrics": checkpoint.get("metrics", {}),
            "dataset": checkpoint.get("dataset", {}),
            "trained_at": checkpoint.get("trained_at"),
            "parameters": sum(p.numel() for p in model.parameters()),
        }
        logger.info("Spinal-column localiser ready.")

    # -- warmup -------------------------------------------------------------
    def warmup(self) -> None:
        """Run one dummy pass per network so the first real scan is not slow."""
        with torch.inference_mode():
            for key, model in self.models.items():
                size = self.info[key].image_size
                dummy = torch.zeros(1, 3, size, size, device=self.device)
                started = time.perf_counter()
                model(dummy)
                self.info[key].warm_latency_ms = round((time.perf_counter() - started) * 1000, 2)
            for members in self.ensembles.values():
                for member in members:
                    size = member["image_size"]
                    member["model"](torch.zeros(1, 3, size, size, device=self.device))
            if self.router is not None and self.router_info is not None:
                size = self.router_info.image_size
                dummy = torch.zeros(1, 3, size, size, device=self.device)
                started = time.perf_counter()
                self.router(dummy)
                self.router_info.warm_latency_ms = round((time.perf_counter() - started) * 1000, 2)
                if self.scope_gate is not None:
                    self.scope_gate.embed_imagenet(dummy)
            if self.column_model is not None:
                size = self.column_info["image_size"]
                self.column_model(torch.zeros(1, 3, size, size, device=self.device))
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    # -- accessors ----------------------------------------------------------
    def branch(self, key: str) -> OrthoNet:
        if not self.loaded:
            self.load()
        return self.models[key]

    def has(self, key: str) -> bool:
        return key in self.models

    def size_for(self, key: str) -> int:
        """Input side length the given network (or 'router') was trained at."""
        if key == "router" and self.router_info is not None:
            return self.router_info.image_size
        return self.info[key].image_size if key in self.info else self.image_size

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
            "image_sizes": {
                **{k: v.image_size for k, v in self.info.items()},
                "router": self.router_info.image_size if self.router_info else self.image_size,
            },
            "load_seconds": self.load_seconds,
            "any_calibrated": self.any_calibrated,
            "branches": {
                k: {**v.to_dict(), "ensemble": self.ensemble_info.get(k)} for k, v in self.info.items()
            },
            "router": self.router_info.to_dict() if self.router_info else None,
            "scope_gate": self.scope_gate.describe() if self.scope_gate else {"enabled": False},
            "spine_column": self.column_info,
            "describer": self.describer.info() if self.describer else {"enabled": False},
        }


registry = ModelRegistry()
