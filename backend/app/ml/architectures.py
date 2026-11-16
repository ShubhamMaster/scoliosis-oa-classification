"""Transfer-learning CNN architectures for both diagnostic branches.

A single `OrthoNet` wrapper adapts any supported torchvision backbone so that
the branches differ only in configuration, never in code:

* spine branch  -> classification head (4 Cobb severity bands) + angle head
                   (direct scalar regression of the Cobb angle in degrees)
* knee branch   -> classification head (5 Kellgren-Lawrence grades)

The wrapper also exposes `gradcam_target_layer`, the last convolutional block,
which is where Grad-CAM attaches.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torchvision import models


SUPPORTED_BACKBONES = (
    "resnet50",
    "densenet121",
    "efficientnet_b0",
    "vgg16",
    "convnext_tiny",
    "convnext_small",
    "efficientnet_v2_s",
)


@dataclass
class BackboneBundle:
    features: nn.Module
    out_channels: int
    target_layer: nn.Module


def disable_inplace_activations(module: nn.Module) -> None:
    """Turn off in-place activations throughout a module.

    Grad-CAM registers a full backward hook on a convolutional block. If the
    very next op rewrites that block's output buffer in place, autograd raises
    "Output 0 of BackwardHookFunctionBackward is a view and is being modified
    inplace". Every torchvision backbone except ResNet does exactly that, so
    the serving copies of the models are built with in-place disabled.

    Training keeps in-place activations for the memory saving — it never
    registers these hooks.
    """
    for child in module.modules():
        if hasattr(child, "inplace"):
            child.inplace = False


def _build_backbone(name: str, pretrained: bool) -> BackboneBundle:
    """Return the convolutional trunk of a torchvision model, head removed."""
    if name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        net = models.resnet50(weights=weights)
        features = nn.Sequential(*list(net.children())[:-2])
        return BackboneBundle(features, 2048, features[-1][-1])

    if name == "densenet121":
        weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.densenet121(weights=weights)
        # torchvision applies the final ReLU in `forward`, not in `features`;
        # append it so the trunk is self-contained for pooling and Grad-CAM.
        target = net.features.norm5
        features = nn.Sequential(*list(net.features.children()), nn.ReLU(inplace=True))
        return BackboneBundle(features, 1024, target)

    if name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.efficientnet_b0(weights=weights)
        features = net.features
        return BackboneBundle(features, 1280, features[-1])

    if name in ("convnext_tiny", "convnext_small"):
        if name == "convnext_tiny":
            weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.convnext_tiny(weights=weights)
        else:
            weights = models.ConvNeXt_Small_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.convnext_small(weights=weights)
        features = net.features
        return BackboneBundle(features, 768, features[-1])

    if name == "efficientnet_v2_s":
        weights = models.EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.efficientnet_v2_s(weights=weights)
        features = net.features
        return BackboneBundle(features, 1280, features[-1])

    if name == "vgg16":
        weights = models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.vgg16(weights=weights)
        features = net.features
        # index 28 is the final conv, 29 its ReLU — hook the activation so the
        # saliency map reflects post-nonlinearity features.
        return BackboneBundle(features, 512, features[29])

    raise ValueError(f"Unsupported backbone {name!r}. Choose from {SUPPORTED_BACKBONES}.")


class OrthoNet(nn.Module):
    """Shared trunk + task heads for one diagnostic branch."""

    def __init__(
        self,
        backbone: str = "resnet50",
        num_classes: int = 4,
        *,
        pretrained: bool = True,
        dropout: float = 0.3,
        with_angle_head: bool = False,
        gradcam_safe: bool = False,
    ) -> None:
        super().__init__()
        bundle = _build_backbone(backbone, pretrained)
        if gradcam_safe:
            disable_inplace_activations(bundle.features)

        self.backbone_name = backbone
        self.num_classes = num_classes
        self.with_angle_head = with_angle_head

        self.features = bundle.features
        self.gradcam_target_layer = bundle.target_layer
        self.pool = nn.AdaptiveAvgPool2d(1)

        # Dropout before the head is the cheapest effective regulariser on the
        # small, class-imbalanced datasets typical of medical imaging.
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(bundle.out_channels, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.6),
            nn.Linear(512, num_classes),
        )

        # Softplus keeps the predicted Cobb angle non-negative without the dead
        # gradients a ReLU would introduce near zero.
        self.angle_head = (
            nn.Sequential(
                nn.Flatten(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(bundle.out_channels, 256),
                nn.ReLU(inplace=True),
                nn.Linear(256, 1),
                nn.Softplus(),
            )
            if with_angle_head
            else None
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feature_map = self.features(x)
        pooled = self.pool(feature_map)
        out: dict[str, torch.Tensor] = {"logits": self.classifier(pooled)}
        if self.angle_head is not None:
            out["angle"] = self.angle_head(pooled).squeeze(-1)
        return out

    def freeze_backbone(self) -> None:
        for param in self.features.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        for param in self.features.parameters():
            param.requires_grad = True

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class RegionRouter(nn.Module):
    """Lightweight gate that decides whether an x-ray is a spine or a knee.

    Running this first means the clinician never has to tell the system which
    body part they uploaded, and a mismatched image is rejected instead of
    being silently graded by the wrong branch.
    """

    def __init__(self, num_regions: int = 2, *, pretrained: bool = True) -> None:
        super().__init__()
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.mobilenet_v3_small(weights=weights)
        self.features = net.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(576, 128),
            nn.Hardswish(inplace=True),
            nn.Linear(128, num_regions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


def build_model(
    branch: str,
    backbone: str,
    num_classes: int,
    *,
    pretrained: bool = True,
    gradcam_safe: bool = False,
) -> OrthoNet:
    """Factory used identically by the training script and the server.

    `gradcam_safe` is set by the serving registry only; see
    `disable_inplace_activations`.
    """
    return OrthoNet(
        backbone=backbone,
        num_classes=num_classes,
        pretrained=pretrained,
        with_angle_head=(branch == "spine"),
        gradcam_safe=gradcam_safe,
    )
