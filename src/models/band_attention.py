"""Learnable band attention over a (band-selected) spectrum.

Applies a per-band gate to the input spectrum so the network can further
re-weight the chi2-selected bands (the ``chi2_attention`` main configuration).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class LearnableBandAttention(nn.Module):
    def __init__(self, num_bands: int, hidden: int = 128):
        super().__init__()
        self.num_bands = num_bands
        self.net = nn.Sequential(
            nn.Linear(num_bands, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_bands),
        )
        self.last_weights: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: ``[B, 1, K]`` -> gated ``[B, 1, K]``."""
        b, c, k = x.shape
        flat = x.reshape(b, c * k) if c == 1 else x.mean(dim=1)
        weights = torch.sigmoid(self.net(flat))  # [B, K]
        self.last_weights = weights.detach()
        return x * weights.unsqueeze(1)
