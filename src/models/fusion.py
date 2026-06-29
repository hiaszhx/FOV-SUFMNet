"""Multimodal fusion modules.

All feature-level fusions take ``(F_img, F_spec)`` each ``[B, D]`` and return a
fused feature ``[B, D]``. ``late`` fusion is handled at the model level since it
combines per-modality logits rather than features.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ConcatFusion(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.3):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, f_img, f_spec):
        return self.proj(torch.cat([f_img, f_spec], dim=1))


class GatedFusion(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.3):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid(),
        )
        self.dropout = nn.Dropout(dropout)
        self.last_gate: torch.Tensor | None = None

    def forward(self, f_img, f_spec):
        gate = self.gate(torch.cat([f_img, f_spec], dim=1))
        self.last_gate = gate.detach()
        fused = gate * f_img + (1 - gate) * f_spec
        return self.dropout(fused)


class GatedCrossAttentionFusion(nn.Module):
    """Tokenize the two modality features, cross-attend, then gate-combine."""

    def __init__(self, dim: int, nhead: int = 4, dropout: float = 0.3):
        super().__init__()
        self.img_proj = nn.Linear(dim, dim)
        self.spec_proj = nn.Linear(dim, dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=nhead, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(dim)
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid(),
        )
        self.dropout = nn.Dropout(dropout)
        self.last_gate: torch.Tensor | None = None

    def forward(self, f_img, f_spec):
        img_t = self.img_proj(f_img).unsqueeze(1)  # [B, 1, D]
        spec_t = self.spec_proj(f_spec).unsqueeze(1)  # [B, 1, D]
        tokens = torch.cat([img_t, spec_t], dim=1)  # [B, 2, D]
        attended, _ = self.attn(tokens, tokens, tokens)
        tokens = self.norm(tokens + attended)
        img_e, spec_e = tokens[:, 0], tokens[:, 1]
        gate = self.gate(torch.cat([img_e, spec_e], dim=1))
        self.last_gate = gate.detach()
        fused = gate * img_e + (1 - gate) * spec_e
        return self.dropout(fused)


def build_fusion(name: str, dim: int, dropout: float = 0.3) -> nn.Module:
    name = name.lower()
    if name == "concat":
        return ConcatFusion(dim, dropout)
    if name == "gated":
        return GatedFusion(dim, dropout)
    if name in ("gated_cross_attention", "cross_attention"):
        return GatedCrossAttentionFusion(dim, dropout=dropout)
    raise ValueError(f"unknown feature fusion: {name}")
