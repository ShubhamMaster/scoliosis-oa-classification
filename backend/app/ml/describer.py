"""Image describer — tells the user what a rejected upload actually is.

The scope gate answers one question: "does this look like the spine and knee radiographs the
networks were trained on?". When the answer is no, "not supported" is a poor explanation. The
describer names the picture — a hand X-ray, a chest X-ray, an MRI slice, an ordinary photograph,
a screenshot — so the rejection can say what was seen and what to upload instead.

It is a linear classifier on the features of an ImageNet-pretrained backbone, fitted by
`scripts/fit_describer.py` on freely licensed images from Wikimedia Commons plus samples of the
project's own spine and knee data. It never decides whether an image is graded (the gate does);
it only words the explanation, and stays silent when it is not confident.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

logger = logging.getLogger(__name__)

CHECKPOINT_NAME = "describer.pt"
INPUT_SIZE = 224
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# code -> (how to say it, kind)
#   in_scope        a view the system analyses
#   other_view      spine/knee, but not a view the networks handle
#   other_xray      a radiograph of another body part
#   other_modality  medical image that is not a plain radiograph
#   not_medical     not a medical image at all
LABELS: dict[str, tuple[str, str]] = {
    "spine_frontal": ("a front-view spine X-ray", "in_scope"),
    "knee": ("a knee X-ray", "in_scope"),
    "spine_lateral": ("a side-view (lateral) spine X-ray", "other_view"),
    "hand": ("a hand or wrist X-ray", "other_xray"),
    "chest": ("a chest X-ray", "other_xray"),
    "foot_ankle": ("a foot or ankle X-ray", "other_xray"),
    "skull": ("a skull X-ray", "other_xray"),
    "pelvis_hip": ("a pelvis or hip X-ray", "other_xray"),
    "shoulder_elbow": ("a shoulder or elbow X-ray", "other_xray"),
    "dental": ("a dental X-ray", "other_xray"),
    "ct_mri": ("an MRI or CT scan", "other_modality"),
    "photo": ("an ordinary photograph", "not_medical"),
    "document": ("a document, chart or screenshot", "not_medical"),
}

# Below this the describer does not name the picture.
NAMING_CONFIDENCE = 0.55


@dataclass
class Description:
    label: str
    name: str            # "a hand or wrist X-ray"
    kind: str
    confidence: float
    confident: bool
    top: list[dict]      # three most likely labels

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "name": self.name,
            "kind": self.kind,
            "confidence": round(self.confidence, 3),
            "confident": self.confident,
            "top": self.top,
        }


def build_backbone(name: str, *, pretrained: bool) -> tuple[nn.Module, int]:
    """Feature trunk (global-pooled) and its feature size."""
    if name == "convnext_tiny":
        net = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
        return nn.Sequential(net.features, nn.AdaptiveAvgPool2d(1), nn.Flatten()), 768
    if name == "efficientnet_b0":
        net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        return nn.Sequential(net.features, nn.AdaptiveAvgPool2d(1), nn.Flatten()), 1280
    if name == "resnet50":
        net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        return nn.Sequential(*list(net.children())[:-1], nn.Flatten()), 2048
    raise ValueError(f"Unsupported describer backbone {name!r}")


def to_input(raw: bytes) -> np.ndarray | None:
    """Colour image -> (3, 224, 224) ImageNet-normalised array. Colour is kept: it is a cue."""
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None
    image = cv2.cvtColor(cv2.resize(image, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    array = (image.astype(np.float32) / 255.0 - _MEAN) / _STD
    return np.ascontiguousarray(array.transpose(2, 0, 1))


class Describer:
    def __init__(self, payload: dict, device: torch.device) -> None:
        self.device = device
        self.classes: list[str] = payload["classes"]
        self.backbone_name: str = payload["backbone"]
        self.backbone, _ = build_backbone(self.backbone_name, pretrained=False)
        self.backbone.load_state_dict(payload["backbone_state_dict"])
        self.backbone.eval().to(device)
        for param in self.backbone.parameters():
            param.requires_grad_(False)
        self.weight = payload["weight"].float().to(device)     # [classes, features]
        self.bias = payload["bias"].float().to(device)
        self.metrics: dict = payload.get("metrics", {})
        self.fitted_at = payload.get("fitted_at")

    @classmethod
    def load(cls, path: Path, device: torch.device) -> "Describer | None":
        if not path.exists():
            return None
        try:
            return cls(torch.load(path, map_location="cpu", weights_only=False), device)
        except Exception:  # noqa: BLE001 - the describer is optional
            logger.exception("Failed to load describer %s.", path)
            return None

    @torch.inference_mode()
    def embed(self, array: np.ndarray) -> torch.Tensor:
        features = self.backbone(torch.from_numpy(array).unsqueeze(0).to(self.device))
        return features / (features.norm(dim=1, keepdim=True) + 1e-9)

    @torch.inference_mode()
    def describe(self, raw: bytes) -> Description | None:
        array = to_input(raw)
        if array is None:
            return None
        probs = torch.softmax(self.embed(array) @ self.weight.T + self.bias, dim=1)[0].cpu().numpy()
        order = np.argsort(probs)[::-1]
        best = self.classes[int(order[0])]
        name, kind = LABELS.get(best, (best.replace("_", " "), "other_xray"))
        return Description(
            label=best,
            name=name,
            kind=kind,
            confidence=float(probs[order[0]]),
            confident=bool(probs[order[0]] >= NAMING_CONFIDENCE),
            top=[
                {"label": self.classes[int(i)], "name": LABELS.get(self.classes[int(i)], ("", ""))[0],
                 "probability": round(float(probs[i]), 3)}
                for i in order[:3]
            ],
        )

    def info(self) -> dict:
        return {
            "enabled": True,
            "backbone": self.backbone_name,
            "classes": self.classes,
            "metrics": self.metrics,
            "fitted_at": self.fitted_at,
        }
