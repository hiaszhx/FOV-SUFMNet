"""Distinct single-modal spectral baselines (MLP and plain 1D-CNN).

These accept the same ``forward(image, spectrum, abundance)`` signature as the
main model (ignoring the unused inputs) so they plug into the shared trainer.
The "Spectral Transformer" baseline is the main spectral encoder used with
``modality="spectrum"`` (see :func:`src.models.build.build_model`).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .classifier import ClassifierHead


class MLPSpectrum(nn.Module):
    """Plain MLP over the (band-selected) spectrum vector."""

    def __init__(self, num_bands: int, num_classes: int, dropout: float = 0.3, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_bands, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, image=None, spectrum=None, abundance=None):
        x = spectrum.flatten(1)
        return self.net(x)


class CNN1DSpectrum(nn.Module):
    """1D-CNN (no Transformer) over the spectrum, GAP + linear head."""

    def __init__(self, num_bands: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, 7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
        )
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.head = ClassifierHead(128, num_classes, dropout)

    def forward(self, image=None, spectrum=None, abundance=None):
        x = self.conv(spectrum)
        x = self.gap(x).flatten(1)
        return self.head(x)


def build_single_modal(name: str, num_bands: int, num_classes: int, dropout: float = 0.3):
    name = name.lower()
    if name == "mlp":
        return MLPSpectrum(num_bands, num_classes, dropout)
    if name in ("cnn1d", "cnn", "1dcnn"):
        return CNN1DSpectrum(num_bands, num_classes, dropout)
    raise ValueError(f"unknown single-modal baseline: {name}")
