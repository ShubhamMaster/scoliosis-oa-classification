"""Input scope gate — refuses images the networks were never trained on.

A classifier always answers. Given a hand radiograph, a chest film or a holiday
photo, the spine/knee networks would still emit a grade with a confident-looking
score, because softmax confidence says nothing about whether the input resembles
the training data. The gate closes that hole *before* any grading happens:

    upload -> preprocess -> SCOPE GATE -> region router -> branch -> report
                               |
                               +--> rejected: HTTP 422, no grade, nothing stored

Method (deep nearest-neighbour out-of-distribution detection, Sun et al. 2022):
the image is embedded by two MobileNetV3-small trunks — the trained region
router and a generic ImageNet one — and each embedding is compared with a bank
of embeddings of real in-scope radiographs (knee crops, synthetic spines, real
spines). The distance to the nearest bank image is divided by a per-group
threshold calibrated on held-out in-scope images, and the two ratios are
averaged. A fused ratio above 1 means "further from everything we trained on
than 99.5 % of genuine spine/knee radiographs" and the upload is rejected.

The gate file is produced by `scripts/fit_scope_gate.py`. No out-of-scope data
is used to fit it, so it is not tuned to any particular kind of wrong image.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

logger = logging.getLogger(__name__)

GATE_FILENAME = "scope_gate.pt"
GATE_VERSION = 1

REASON_MESSAGES = {
    "not_radiograph": (
        "This image does not look like an X-ray. Only spinal and knee radiographs can be analysed."
    ),
    "unsupported_anatomy": (
        "This image is not recognised as a spine or knee radiograph (for example a hand, chest, "
        "skull or foot X-ray, or an unusual view or crop). No grade was produced. Upload a full "
        "posterior-anterior spine radiograph or a single-knee anterior-posterior joint radiograph."
    ),
    "region_uncertain": (
        "The system could not tell reliably whether this is a spine or a knee radiograph, so no "
        "grade was produced. Select the body region manually and analyse again."
    ),
    "region_mismatch": (
        "The selected body region does not match the image. Switch the region selector to "
        "Auto-detect or to the correct region and analyse again."
    ),
}


REASON_TITLES = {
    "not_radiograph": "This does not look like an X-ray",
    "unsupported_anatomy": "Not recognised as a spine or knee X-ray",
    "region_uncertain": "Could not tell spine from knee",
    "region_mismatch": "The selected body region does not match the image",
}


class UnsupportedImageError(Exception):
    """Raised when the scope gate refuses an upload."""

    def __init__(
        self,
        reason: str,
        decision: "GateDecision | None",
        message: str | None = None,
        *,
        title: str | None = None,
        description=None,          # describer.Description | None
        detail_code: str | None = None,
    ) -> None:
        self.reason = reason
        self.decision = decision
        self.message = message or REASON_MESSAGES[reason]
        self.title = title or REASON_TITLES.get(reason, "Image not analysed")
        self.description = description
        self.detail_code = detail_code
        self.suggestions: list = []   # crop_suggestions.Suggestion - parts that could be analysed
        super().__init__(self.message)

    def to_detail(self) -> dict:
        return {
            "code": "unsupported_image",
            "reason": self.reason,
            "detail": self.detail_code,
            "title": self.title,
            "message": self.message,
            # What the picture appears to be, when the describer is confident enough to say.
            "detected": self.description.to_dict() if self.description is not None else None,
            "gate": self.decision.to_dict() if self.decision is not None else None,
            # Regions of this picture that would be accepted; the UI offers them as one-click crops.
            "suggestions": [item.to_dict() for item in self.suggestions],
        }


@dataclass
class GateDecision:
    accepted: bool
    score: float                 # fused distance ratio; <= tolerance means in scope
    tolerance: float
    nearest_group: str           # bank group of the closest training image
    nearest_region: str          # "spine" | "knee"
    ratios: dict[str, float] = field(default_factory=dict)
    colourfulness: float = 0.0

    def to_dict(self) -> dict:
        return {
            "accepted": self.accepted,
            "score": round(self.score, 3),
            "tolerance": self.tolerance,
            "nearest_group": self.nearest_group,
            "nearest_region": self.nearest_region,
            "ratios": {k: round(v, 3) for k, v in self.ratios.items()},
            "colourfulness": round(self.colourfulness, 3),
        }


def router_fingerprint(state_dict: dict) -> str:
    """Identify the router weights a bank was built with (a retrained router invalidates it)."""
    digest = hashlib.sha256()
    for key in sorted(state_dict):
        if key.startswith("classifier.") and key.endswith("weight"):
            digest.update(state_dict[key].detach().cpu().float().numpy().tobytes())
    return digest.hexdigest()[:16]


def build_imagenet_trunk(state_dict: dict | None = None) -> nn.Module:
    """Generic MobileNetV3-small feature trunk (second, task-independent view of the image)."""
    if state_dict is None:
        net = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        return net.features.eval()
    trunk = models.mobilenet_v3_small(weights=None).features
    trunk.load_state_dict(state_dict)
    return trunk.eval()


def colourfulness(raw: bytes) -> float:
    """Share of strongly coloured pixels times their hue spread (0 for greyscale or one tint).

    Tinted radiographs (blue stock images) keep a single hue and score ~0; natural photos
    mix hues. Used only to word the rejection message, never to decide it.
    """
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return 0.0
    hsv = cv2.cvtColor(cv2.resize(image, (160, 160), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    mask = (hsv[..., 1] > 50) & (hsv[..., 2] > 40)
    if int(mask.sum()) < 20:
        return 0.0
    hue = hsv[..., 0][mask].astype(np.float32) * (2 * np.pi / 180.0)
    spread = 1.0 - float(np.hypot(np.cos(hue).mean(), np.sin(hue).mean()))
    return float(mask.mean()) * spread


def _normalise(vectors: torch.Tensor) -> torch.Tensor:
    return vectors / (vectors.norm(dim=-1, keepdim=True) + 1e-9)


class ScopeGate:
    """Loaded gate: two embedding banks plus their calibrated thresholds."""

    EXTRACTORS = ("router", "imagenet")

    def __init__(self, payload: dict, device: torch.device) -> None:
        self.device = device
        self.groups: list[dict] = payload["groups"]            # [{name, region, count}]
        self.labels = payload["labels"].to(device).long()      # bank row -> group index
        self.banks = {k: payload["banks"][k].to(device).float() for k in self.EXTRACTORS}
        self.thresholds = {k: [float(t) for t in payload["thresholds"][k]] for k in self.EXTRACTORS}
        self.image_size = int(payload.get("image_size", 224))
        self.router_fingerprint = payload.get("router_fingerprint")
        self.calibration = payload.get("calibration", {})
        self.validation = payload.get("validation", {})
        self.fitted_at = payload.get("fitted_at")
        self.imagenet = build_imagenet_trunk(payload["imagenet_state_dict"]).to(device)
        for param in self.imagenet.parameters():
            param.requires_grad_(False)

    @classmethod
    def load(cls, path: Path, device: torch.device) -> "ScopeGate | None":
        if not path.exists():
            return None
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
            if payload.get("version") != GATE_VERSION:
                logger.warning("Scope gate %s has an unsupported version; ignoring it.", path.name)
                return None
            return cls(payload, device)
        except Exception:  # noqa: BLE001 - a broken gate file must not block startup
            logger.exception("Failed to load scope gate %s.", path)
            return None

    # -- embedding ----------------------------------------------------------
    @torch.inference_mode()
    def embed_imagenet(self, tensor: torch.Tensor) -> torch.Tensor:
        return _normalise(self.imagenet(tensor).mean(dim=(2, 3)))

    # -- decision -----------------------------------------------------------
    def _nearest(self, extractor: str, embedding: torch.Tensor) -> tuple[float, int]:
        """Return (distance / threshold of the nearest image's group, that group's index)."""
        similarity = embedding @ self.banks[extractor].T                       # cosine, [1, N]
        best = int(similarity.argmax(dim=1))
        distance = float(torch.sqrt(torch.clamp(2 - 2 * similarity[0, best], min=0)))
        group = int(self.labels[best])
        return distance / self.thresholds[extractor][group], group

    @torch.inference_mode()
    def check(
        self,
        *,
        router_pooled: torch.Tensor,
        tensor: torch.Tensor,
        raw: bytes,
        tolerance: float = 1.0,
    ) -> GateDecision:
        """Decide whether the image is close enough to the training radiographs."""
        ratio_router, group = self._nearest("router", _normalise(router_pooled))
        ratio_imagenet, _ = self._nearest("imagenet", self.embed_imagenet(tensor))
        score = (ratio_router + ratio_imagenet) / 2.0
        return GateDecision(
            accepted=score <= tolerance,
            score=score,
            tolerance=tolerance,
            nearest_group=self.groups[group]["name"],
            nearest_region=self.groups[group]["region"],
            ratios={"router": ratio_router, "imagenet": ratio_imagenet},
            colourfulness=colourfulness(raw),
        )

    @torch.inference_mode()
    def score_batch(self, router_pooled: torch.Tensor, tensors: torch.Tensor) -> list[tuple[float, str]]:
        """Fused score and nearest region for a batch of crops (used to search for sub-images)."""
        out = []
        router = _normalise(router_pooled) @ self.banks["router"].T
        generic = self.embed_imagenet(tensors) @ self.banks["imagenet"].T
        for row_router, row_generic in zip(router, generic):
            ratios, group = [], 0
            for name, row in (("router", row_router), ("imagenet", row_generic)):
                best = int(row.argmax())
                distance = float(torch.sqrt(torch.clamp(2 - 2 * row[best], min=0)))
                index = int(self.labels[best])
                ratios.append(distance / self.thresholds[name][index])
                if name == "router":
                    group = index
            out.append((sum(ratios) / len(ratios), self.groups[group]["region"]))
        return out

    def describe(self) -> dict:
        return {
            "enabled": True,
            "method": "deep nearest-neighbour (router + ImageNet MobileNetV3 embeddings)",
            "bank_images": int(self.labels.numel()),
            "groups": self.groups,
            "fitted_at": self.fitted_at,
            "calibration": self.calibration,
            "validation": self.validation,
        }


# Above this colourfulness a rejected image is described as "not an X-ray" rather than
# "unsupported anatomy". Every in-scope training radiograph scores below 0.11.
PHOTO_COLOURFULNESS = 0.12


def rejection_reason(decision: GateDecision) -> str:
    return "not_radiograph" if decision.colourfulness > PHOTO_COLOURFULNESS else "unsupported_anatomy"
