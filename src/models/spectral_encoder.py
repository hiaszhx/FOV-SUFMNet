"""1D-CNN + Transformer spectral encoder with NMF abundance branch.

Input:
    spectrum:  ``[B, 1, K]``
    abundance: ``[B, n_components]`` (optional)
Output:
    ``F_spec`` ``[B, feature_dim]``
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .band_attention import LearnableBandAttention


def continuous_band_segments(wave, indices):
    """Break at omitted native bands, reversals, or holes within the native axis."""
    spacing, steps = np.diff(wave), np.diff(indices)
    positive = (spacing > 0) & (steps > 0)
    pitch = np.median(spacing[positive] / steps[positive]) if positive.any() else np.inf
    breaks = (steps != 1) | (spacing <= 0) | (spacing > 3 * pitch)
    return np.split(np.arange(len(indices)), np.flatnonzero(breaks) + 1)


class SpectralPhysDecompStem(nn.Module):
    """Fold-specific, gap-aware local quadratic derivatives followed by FiLM."""

    def __init__(self, num_bands: int, channels: int = 8):
        super().__init__()
        self.register_buffer("neighbors", torch.zeros(num_bands, 5, dtype=torch.long))
        self.register_buffer("coefficients", torch.zeros(3, num_bands, 5))
        self.register_buffer("orders", torch.zeros(num_bands, dtype=torch.long))
        self.high = nn.Sequential(nn.Conv1d(2, channels, 1), nn.GELU())
        self.film = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Conv1d(1, 2 * channels, 1))
        self.project = nn.Conv1d(channels, 1, 1)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)
        self.axis_ready = False

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        if prefix + "coefficients" in state_dict:
            self.axis_ready = True

    def set_axis(self, axis, indices):
        wave = np.asarray(axis, dtype=np.float64)
        idx = np.asarray(indices, dtype=np.int64)
        if wave.shape != (len(self.orders),) or idx.shape != wave.shape:
            raise ValueError("physical derivatives require one wavenumber and native index per band")
        if not np.isfinite(wave).all() or np.any(np.diff(idx) <= 0):
            raise ValueError("invalid selected band axis")
        neighbors = np.zeros((len(idx), 5), dtype=np.int64)
        weights = np.zeros((3, len(idx), 5), dtype=np.float64)
        orders = np.zeros(len(idx), dtype=np.int64)
        for segment in continuous_band_segments(wave, idx):
            width = min(len(segment), 5)
            degree = min(width - 1, 2)
            for offset, band in enumerate(segment):
                start = min(max(offset - width // 2, 0), len(segment) - width)
                window = segment[start:start + width]
                coords = wave[window] - wave[band]
                inverse = np.linalg.pinv(np.vander(coords, degree + 1, increasing=True))
                neighbors[band, :] = band
                neighbors[band, :width] = window
                weights[:degree + 1, band, :width] = inverse
                weights[2, band, :] *= 2
                orders[band] = degree
        self.neighbors.copy_(torch.from_numpy(neighbors))
        self.coefficients.copy_(torch.from_numpy(weights))
        self.orders.copy_(torch.from_numpy(orders))
        self.axis_ready = True

    def decompose(self, x):
        if not self.axis_ready:
            raise ValueError("initialize spectral derivatives from the fitted pipeline or checkpoint")
        # Center each stencil before applying the derivative to avoid DC cancellation errors.
        delta = x[:, 0, self.neighbors] - x[:, 0, :, None]
        components = (delta[:, None] * self.coefficients).sum(dim=-1)
        return x + components[:, :1], components[:, 1:2], components[:, 2:3]

    def forward(self, x):
        smooth, slope, curvature = self.decompose(x)
        high = self.high(torch.cat((slope, curvature), dim=1))
        gamma, beta = self.film(smooth).chunk(2, dim=1)
        return x + self.project((1 + gamma) * high + beta)


class SpectralCNNTransformerEncoder(nn.Module):
    def __init__(
        self,
        num_bands: int,
        feature_dim: int = 256,
        abundance_dim: int = 0,
        use_band_attention: bool = True,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.3,
        max_tokens: int = 256,
        spectral_phys_decomp: bool = False,
    ):
        super().__init__()
        self.num_bands = num_bands
        self.abundance_dim = abundance_dim
        self.use_band_attention = use_band_attention
        self.phys_stem = SpectralPhysDecompStem(num_bands) if spectral_phys_decomp else None

        self.band_attention = (
            LearnableBandAttention(num_bands) if use_band_attention else None
        )

        # 1D conv stack: 1 -> 32 -> 64 -> 128, with pooling to shorten the
        # token sequence (important for large K such as ~16000 full spectrum).
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(64, d_model, kernel_size=3, padding=1),
            nn.BatchNorm1d(d_model),
            nn.ReLU(inplace=True),
        )
        # Adaptively cap the token count fed to the Transformer (downsample only).
        self.max_tokens = max_tokens
        self.token_pool = nn.AdaptiveAvgPool1d(max_tokens)
        self.d_model = d_model

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        spec_feat_dim = d_model
        if abundance_dim > 0:
            self.abundance_mlp = nn.Sequential(
                nn.Linear(abundance_dim, 64),
                nn.ReLU(inplace=True),
                nn.Linear(64, 64),
            )
            fused_in = spec_feat_dim + 64
        else:
            self.abundance_mlp = None
            fused_in = spec_feat_dim

        self.proj = nn.Sequential(
            nn.Linear(fused_in, feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.feature_dim = feature_dim

    def forward(
        self, spectrum: torch.Tensor, abundance: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = self.phys_stem(spectrum) if self.phys_stem is not None else spectrum
        if self.band_attention is not None and x.shape[-1] == self.num_bands:
            x = self.band_attention(x)
        x = self.conv(x)  # [B, d_model, L]
        if x.shape[-1] > self.max_tokens:
            x = self.token_pool(x)
        tokens = x.transpose(1, 2)  # [B, L, d_model]
        tokens = self.transformer(tokens)
        feat = tokens.mean(dim=1)  # GAP over tokens -> [B, d_model]

        if self.abundance_mlp is not None and abundance is not None:
            ab = self.abundance_mlp(abundance)
            feat = torch.cat([feat, ab], dim=1)
        return self.proj(feat)
