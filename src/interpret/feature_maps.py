"""Intermediate feature-map visualization via forward hooks."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


class FeatureMapExtractor:
    """Capture activations of named submodules during a forward pass."""

    def __init__(self, model: torch.nn.Module, layer_names: list[str]):
        self.model = model
        self.layer_names = layer_names
        self.activations: dict[str, torch.Tensor] = {}
        self._handles = []
        named = dict(model.named_modules())
        for name in layer_names:
            if name in named:
                self._handles.append(
                    named[name].register_forward_hook(self._make_hook(name))
                )

    def _make_hook(self, name):
        def hook(_module, _inp, out):
            self.activations[name] = out.detach()

        return hook

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []


def save_feature_maps(
    activation: torch.Tensor,
    out_path: str | Path,
    num_channels: int = 8,
    title: str = "",
    dpi: int = 300,
) -> None:
    """Save a grid of the top-``num_channels`` (by mean activation) channels."""
    act = activation[0]  # [C, H, W]
    energy = act.flatten(1).abs().mean(dim=1)
    top = torch.argsort(energy, descending=True)[:num_channels]
    n = len(top)
    cols = min(n, 4)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
    axes = np.atleast_1d(axes).ravel()
    for i, ch in enumerate(top):
        fmap = act[ch].cpu().numpy()
        lo, hi = fmap.min(), fmap.max()
        fmap = (fmap - lo) / (hi - lo + 1e-8)
        axes[i].imshow(fmap, cmap="viridis")
        axes[i].set_title(f"ch{int(ch)}", fontsize=8)
        axes[i].axis("off")
    for j in range(n, len(axes)):
        axes[j].axis("off")
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
