"""Lightweight ResNet image encoder with SE / CBAM attention.

Input:  ``[B, 1, 64, 64]``
Output: ``F_img`` ``[B, feature_dim]``

Named stages (``stage2`` / ``stage3``) and ``last_conv`` are exposed so that
feature-map hooks and Grad-CAM can target them later.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MixStyle(nn.Module):
    """Training-only feature-statistics mixing for domain generalization.

    The operation changes channel-wise style statistics while preserving each
    sample's normalized spatial content. It is an identity in evaluation mode,
    so deployed predictions remain strictly sample independent.
    """

    def __init__(self, p: float = 0.5, alpha: float = 0.1):
        super().__init__()
        self.p = float(p)
        self.alpha = float(alpha)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or x.shape[0] < 2:
            return x
        if torch.rand((), device=x.device) > self.p:
            return x
        mu = x.mean(dim=(2, 3), keepdim=True)
        var = x.var(dim=(2, 3), keepdim=True, unbiased=False)
        sigma = (var + 1e-6).sqrt()
        normalized = (x - mu) / sigma
        beta = torch.distributions.Beta(self.alpha, self.alpha)
        lam = beta.sample((x.shape[0], 1, 1, 1)).to(x.device, x.dtype)
        permutation = torch.randperm(x.shape[0], device=x.device)
        mixed_mu = lam * mu + (1.0 - lam) * mu[permutation]
        mixed_sigma = lam * sigma + (1.0 - lam) * sigma[permutation]
        return normalized * mixed_sigma + mixed_mu


class TorchvisionResNet18Encoder(nn.Module):
    """ImageNet-initialized ResNet-18 adapted to grayscale infrared ROIs.

    The RGB stem weights are averaged for a one-channel input (or repeated and
    variance-corrected for multi-scale channels).  The local weight path keeps
    experiments reproducible and avoids any network access during training.
    """

    def __init__(
        self,
        in_channels: int = 1,
        feature_dim: int = 256,
        pretrained_path: str | None = None,
        freeze_stem: bool = False,
    ):
        super().__init__()
        from torchvision.models import resnet18

        backbone = resnet18(weights=None)
        if pretrained_path:
            state = torch.load(pretrained_path, map_location="cpu", weights_only=True)
            backbone.load_state_dict(state)

        old_conv = backbone.conv1
        new_conv = nn.Conv2d(
            in_channels,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        with torch.no_grad():
            rgb_mean = old_conv.weight.mean(dim=1, keepdim=True)
            if in_channels == 1:
                new_conv.weight.copy_(rgb_mean)
            else:
                new_conv.weight.copy_(rgb_mean.repeat(1, in_channels, 1, 1) / in_channels)

        self.stem = nn.Sequential(new_conv, backbone.bn1, backbone.relu, backbone.maxpool)
        self.stage1 = backbone.layer1
        self.stage2 = backbone.layer2
        self.stage3 = backbone.layer3
        self.stage4 = backbone.layer4
        self.gap = backbone.avgpool
        self.head = nn.Linear(backbone.fc.in_features, feature_dim)
        self.feature_dim = feature_dim

        if freeze_stem:
            for module in (self.stem, self.stage1):
                for parameter in module.parameters():
                    parameter.requires_grad = False

    @property
    def last_conv(self) -> nn.Module:
        return self.stage4[-1].conv2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.gap(x).flatten(1)
        return self.head(x)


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


class LocalDetailResidual(nn.Module):
    """Project the signed change in shared shallow features after smoothing one ROI patch."""

    def __init__(self, location: str, feature_dim: int):
        super().__init__()
        self.origin = {"center": 24, "periphery": 8}[location]
        axis = torch.arange(-4, 5, dtype=torch.float32)
        gaussian = torch.softmax(-axis.square() / 8, dim=0)
        self.register_buffer("kernel", (gaussian[:, None] * gaussian[None, :])[None, None])
        edge = torch.hann_window(18, periodic=False)[1:-1]
        taper = edge[:, None] * edge[None, :]
        self.register_buffer("taper", taper / taper.max())
        # Zero initialization preserves the baseline prediction and its random initialization.
        self.weight = nn.Parameter(torch.zeros(feature_dim, 32 * 2 * 2))

    def forward(self, image, stem_weight):
        lo, hi = self.origin, self.origin + 16
        core = image[:, :, lo:hi, lo:hi]
        blurred = F.conv2d(image[:, :, lo-4:hi+4, lo-4:hi+4], self.kernel)
        change = F.pad(self.taper * (blurred - core), (1, 1, 1, 1))
        # One pixel of real context yields the same 3x3 responses as the full ROI.
        patch = image[:, :, lo-1:hi+1, lo-1:hi+1]
        original = F.relu(F.conv2d(patch, stem_weight))
        smooth = F.relu(F.conv2d(patch + change, stem_weight))
        detail = F.avg_pool2d(original - smooth, 8).flatten(1)
        return F.linear(detail, self.weight)


class LightweightResNetEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        feature_dim: int = 256,
        attention: str = "cbam",
        mixstyle_enabled: bool = False,
        mixstyle_p: float = 0.5,
        mixstyle_alpha: float = 0.1,
        roi_detail: str = "none",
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
        self.mixstyle1 = (
            MixStyle(mixstyle_p, mixstyle_alpha)
            if mixstyle_enabled
            else nn.Identity()
        )
        self.mixstyle2 = (
            MixStyle(mixstyle_p, mixstyle_alpha)
            if mixstyle_enabled
            else nn.Identity()
        )

        if attention == "cbam":
            self.attn = CBAM(128)
        elif attention == "se":
            self.attn = SEBlock(128)
        else:
            self.attn = nn.Identity()

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(128, feature_dim)
        self.feature_dim = feature_dim
        self.detail = LocalDetailResidual(roi_detail, feature_dim) if roi_detail != "none" else None

    @property
    def last_conv(self) -> nn.Module:
        """Target conv layer for Grad-CAM (last conv of stage3)."""
        return self.stage3.conv2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        detail = self.detail(x, self.stem[0].weight) if self.detail is not None else None
        x = self.stem(x)
        x = self.stage1(x)
        x = self.mixstyle1(x)
        x = self.stage2(x)
        x = self.mixstyle2(x)
        x = self.stage3(x)
        x = self.attn(x)
        x = self.gap(x).flatten(1)
        feature = self.head(x)
        return feature if detail is None else feature + detail
