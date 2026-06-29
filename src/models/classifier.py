"""Classification head: ``feature_dim -> 128 -> num_classes``."""
from __future__ import annotations

import torch.nn as nn


class ClassifierHead(nn.Module):
    def __init__(self, feature_dim: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)
