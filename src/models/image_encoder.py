"""Lightweight ResNet image encoder with SE / CBAM attention.

Input:  ``[B, 1, 64, 64]``
Output: ``F_img`` ``[B, feature_dim]``

Named stages (``stage2`` / ``stage3``) and ``last_conv`` are exposed so that
feature-map hooks and Grad-CAM can target them later.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class CBAM(nn.Module):
    """Convolutional Block Attention Module (channel + spatial)."""

    def __init__(self, channels: int, reduction: int = 8, spatial_kernel: int = 7):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        padding = spatial_kernel // 2
        self.spatial = nn.Conv2d(2, 1, spatial_kernel, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        ca = self.sigmoid(self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x)))
        x = x * ca
        avg_out = x.mean(dim=1, keepdim=True)
        max_out = x.max(dim=1, keepdim=True)[0]
        sa = self.sigmoid(self.spatial(torch.cat([avg_out, max_out], dim=1)))
        return x * sa


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.downsample = None

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class LightweightResNetEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        feature_dim: int = 256,
        attention: str = "cbam",
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.stage1 = ResBlock(32, 32, stride=1)
        self.stage2 = ResBlock(32, 64, stride=2)
        self.stage3 = ResBlock(64, 128, stride=2)

        if attention == "cbam":
            self.attn = CBAM(128)
        elif attention == "se":
            self.attn = SEBlock(128)
        else:
            self.attn = nn.Identity()

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(128, feature_dim)
        self.feature_dim = feature_dim

    @property
    def last_conv(self) -> nn.Module:
        """Target conv layer for Grad-CAM (last conv of stage3)."""
        return self.stage3.conv2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.attn(x)
        x = self.gap(x).flatten(1)
        return self.head(x)
