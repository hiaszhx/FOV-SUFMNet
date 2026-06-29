"""1D-CNN + Transformer spectral encoder with NMF abundance branch.

Input:
    spectrum:  ``[B, 1, K]``
    abundance: ``[B, n_components]`` (optional)
Output:
    ``F_spec`` ``[B, feature_dim]``
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .band_attention import LearnableBandAttention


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
    ):
        super().__init__()
        self.num_bands = num_bands
        self.abundance_dim = abundance_dim
        self.use_band_attention = use_band_attention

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
        x = spectrum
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
