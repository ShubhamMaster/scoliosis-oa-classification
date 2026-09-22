"""Grad-CAM explainability.

Implemented directly against PyTorch hooks rather than pulling in a third-party
package: the whole technique is ~40 lines, and owning it means the heatmap
resolution, normalisation and colour mapping stay under our control.

Reference: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks
via Gradient-based Localization", ICCV 2017.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    """Attach to one convolutional layer and produce class-conditional maps."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._register()

    def _register(self) -> None:
        def forward_hook(_module, _inputs, output):
            self._activations = output

        def backward_hook(_module, _grad_input, grad_output):
            self._gradients = grad_output[0]

        self._handles.append(self.target_layer.register_forward_hook(forward_hook))
        self._handles.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *_exc) -> None:
        self.remove()

    def forward(self, input_tensor: torch.Tensor) -> dict | torch.Tensor:
        """Run the model once with gradients enabled, capturing activations.

        Callers that need both the prediction and the explanation use this and
        then `explain_captured()`, so the network is only evaluated once per
        scan instead of once for the logits and again for the heatmap.
        """
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            return self.model(input_tensor)

    def explain_captured(
        self,
        outputs: dict | torch.Tensor,
        class_index: int,
        *,
        output_size: int,
    ) -> np.ndarray:
        """Backprop the chosen class through the activations captured by `forward`."""
        logits = outputs["logits"] if isinstance(outputs, dict) else outputs
        with torch.enable_grad():
            logits[:, class_index].sum().backward()
        return self._build_map(output_size)

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_index: int,
        *,
        output_size: int | None = None,
    ) -> np.ndarray:
        """Convenience path: forward + backward in one call."""
        outputs = self.forward(input_tensor)
        return self.explain_captured(
            outputs, class_index, output_size=output_size or input_tensor.shape[-1]
        )

    def _build_map(self, target: int) -> np.ndarray:
        """Return a (H, W) float32 saliency map normalised to [0, 1]."""
        if self._activations is None or self._gradients is None:  # pragma: no cover
            raise RuntimeError("Grad-CAM hooks did not capture activations.")

        activations = self._activations.detach()          # (B, C, h, w)
        gradients = self._gradients.detach()              # (B, C, h, w)

        # Channel importance = global-average-pooled gradient.
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * activations).sum(dim=1, keepdim=True))

        cam = F.interpolate(cam, size=(target, target), mode="bilinear", align_corners=False)
        cam = cam[0, 0].cpu().numpy().astype(np.float32)

        peak = float(cam.max())
        if peak <= 1e-8:
            return np.zeros_like(cam)
        cam -= float(cam.min())
        denominator = float(cam.max())
        return cam / denominator if denominator > 1e-8 else np.zeros_like(cam)


def colorise(cam: np.ndarray) -> np.ndarray:
    """Map a [0,1] saliency field to a BGR heatmap (JET — clinical convention)."""
    return cv2.applyColorMap(np.uint8(np.clip(cam, 0, 1) * 255), cv2.COLORMAP_JET)


def overlay_heatmap(
    gray: np.ndarray,
    cam: np.ndarray,
    *,
    alpha: float = 0.42,
    focus_threshold: float = 0.25,
) -> np.ndarray:
    """Blend the saliency map over the radiograph.

    Only regions above `focus_threshold` are tinted, so the untouched anatomy
    stays diagnostically readable instead of being washed in blue.
    """
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if cam.shape != gray.shape:
        cam = cv2.resize(cam, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)

    heat = colorise(cam)
    # Per-pixel alpha ramps in from the threshold — no hard edge artefacts.
    mask = np.clip((cam - focus_threshold) / max(1e-6, 1.0 - focus_threshold), 0.0, 1.0)
    weight = (mask * alpha)[:, :, None]
    blended = base.astype(np.float32) * (1.0 - weight) + heat.astype(np.float32) * weight
    return np.clip(blended, 0, 255).astype(np.uint8)


def focus_regions(cam: np.ndarray, *, threshold: float = 0.55, max_regions: int = 3) -> list[dict]:
    """Extract the bounding boxes the model actually attended to.

    Returned as fractions of image size so the frontend can draw them over a
    responsively scaled image without knowing the pixel dimensions.
    """
    height, width = cam.shape
    mask = (cam >= threshold).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions: list[dict] = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:max_regions]:
        area = cv2.contourArea(contour)
        if area < (height * width) * 0.002:  # ignore speckle
            continue
        x, y, w, h = cv2.boundingRect(contour)
        patch = cam[y : y + h, x : x + w]
        regions.append(
            {
                "x": round(x / width, 4),
                "y": round(y / height, 4),
                "width": round(w / width, 4),
                "height": round(h / height, 4),
                "intensity": round(float(patch.max()), 4),
                "area_fraction": round(float(area / (height * width)), 4),
            }
        )
    return regions
