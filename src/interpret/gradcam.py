"""Grad-CAM and Grad-CAM++ for the image branch of the multimodal model."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    """Grad-CAM / Grad-CAM++ targeting a single conv layer.

    Works with the multi-input model; only the image-branch target layer's
    activations and gradients are used.
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module, mode: str = "gradcampp"):
        self.model = model
        self.target_layer = target_layer
        self.mode = mode
        self.activation = None
        self.gradient = None
        self._fwd = target_layer.register_forward_hook(self._save_activation)
        self._bwd = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _m, _i, out):
        self.activation = out

    def _save_gradient(self, _m, _gi, go):
        self.gradient = go[0]

    def remove(self):
        self._fwd.remove()
        self._bwd.remove()

    def __call__(self, image, spectrum, abundance, target_class: int, **kwargs) -> np.ndarray:
        self.model.eval()
        self.model.zero_grad()
        logits = self.model(image=image, spectrum=spectrum, abundance=abundance, **kwargs)
        score = logits[:, target_class].sum()
        score.backward(retain_graph=False)

        acts = self.activation  # [B, C, H, W]
        grads = self.gradient  # [B, C, H, W]

        if self.mode == "gradcampp":
            weights = self._gradcampp_weights(grads, acts)
        else:
            weights = grads.mean(dim=(2, 3), keepdim=True)

        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(
            cam, size=image.shape[-2:], mode="bilinear", align_corners=False
        )
        cam = cam[0, 0].detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

    @staticmethod
    def _gradcampp_weights(grads, acts):
        grads2 = grads.pow(2)
        grads3 = grads2 * grads
        sum_acts = acts.sum(dim=(2, 3), keepdim=True)
        denom = 2 * grads2 + sum_acts * grads3
        denom = torch.where(denom != 0, denom, torch.ones_like(denom))
        alpha = grads2 / denom
        weights = (alpha * F.relu(grads)).sum(dim=(2, 3), keepdim=True)
        return weights


def save_gradcam_overlay(
    image_2d: np.ndarray,
    cam: np.ndarray,
    out_path: str | Path,
    title: str = "",
    dpi: int = 300,
) -> None:
    """Overlay the CAM heatmap on the grayscale ROI image."""
    img = image_2d.astype(np.float32)
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    fig, ax = plt.subplots(figsize=(3, 3))
    ax.imshow(img, cmap="gray")
    ax.imshow(cam, cmap="jet", alpha=0.45)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
