"""FOV-SUFMNet: field-of-view matched image + spectrum fusion network.

Supports modality ablations (``both`` / ``image`` / ``spectrum``) and fusion
ablations (``concat`` / ``late`` / ``gated`` / ``gated_cross_attention``) while
keeping a single ``forward(image, spectrum, abundance)`` signature for Grad-CAM.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .classifier import ClassifierHead
from .fusion import build_fusion
from .image_encoder import LightweightResNetEncoder, TorchvisionResNet18Encoder
from .spectral_encoder import SpectralCNNTransformerEncoder


class FOVSUFMNet(nn.Module):
    def __init__(
        self,
        num_bands: int,
        num_classes: int = 2,
        feature_dim: int = 256,
        abundance_dim: int = 0,
        fusion: str = "gated_cross_attention",
        modality: str = "both",
        dropout: float = 0.3,
        image_attention: str = "cbam",
        image_encoder: str = "lightweight_resnet_cbam",
        image_pretrained_path: str | None = None,
        image_freeze_stem: bool = False,
        image_mixstyle_enabled: bool = False,
        image_mixstyle_p: float = 0.5,
        image_mixstyle_alpha: float = 0.1,
        use_band_attention: bool = True,
        in_channels: int = 1,
        spectral_prior_dim: int = 0,
        image_stats_dim: int = 0,
        context_dim: int = 0,
    ):
        super().__init__()
        self.modality = modality
        self.fusion_name = fusion
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.spectral_prior_dim = spectral_prior_dim
        self.image_stats_dim = image_stats_dim
        self.context_dim = context_dim

        image_encoder_name = str(image_encoder).lower()
        if image_encoder_name in ("resnet18_pretrained", "torchvision_resnet18"):
            self.image_encoder = TorchvisionResNet18Encoder(
                in_channels=in_channels,
                feature_dim=feature_dim,
                pretrained_path=image_pretrained_path,
                freeze_stem=image_freeze_stem,
            )
        else:
            self.image_encoder = LightweightResNetEncoder(
                in_channels=in_channels,
                feature_dim=feature_dim,
                attention=image_attention,
                mixstyle_enabled=image_mixstyle_enabled,
                mixstyle_p=image_mixstyle_p,
                mixstyle_alpha=image_mixstyle_alpha,
            )
        if image_stats_dim > 0:
            self.image_stats_encoder = nn.Sequential(
                nn.Linear(image_stats_dim, 64),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(64, feature_dim),
            )
        else:
            self.image_stats_encoder = None
        if context_dim > 0:
            self.context_encoder = nn.Sequential(
                nn.Linear(context_dim, 64),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(64, feature_dim),
            )
        else:
            self.context_encoder = None
        self.spectral_encoder = SpectralCNNTransformerEncoder(
            num_bands=num_bands,
            feature_dim=feature_dim,
            abundance_dim=abundance_dim,
            use_band_attention=use_band_attention,
            dropout=dropout,
        )
        if spectral_prior_dim > 0:
            self.prior_encoder = nn.Sequential(
                nn.Linear(spectral_prior_dim, feature_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(feature_dim, feature_dim),
            )
            self.prior_logits = nn.Linear(spectral_prior_dim, num_classes, bias=False)
            if spectral_prior_dim == num_classes:
                nn.init.eye_(self.prior_logits.weight)
            else:
                nn.init.xavier_uniform_(self.prior_logits.weight)
            self.prior_logit_scale = nn.Parameter(torch.tensor(0.25))
        else:
            self.prior_encoder = None
            self.prior_logits = None
            self.prior_logit_scale = None

        if modality == "image":
            self.classifier = ClassifierHead(feature_dim, num_classes, dropout)
        elif modality == "spectrum":
            self.classifier = ClassifierHead(feature_dim, num_classes, dropout)
        elif modality == "both":
            if fusion == "late":
                self.classifier_img = ClassifierHead(feature_dim, num_classes, dropout)
                self.classifier_spec = ClassifierHead(feature_dim, num_classes, dropout)
                self.alpha = nn.Parameter(torch.tensor(0.5))
                self.fusion = None
            else:
                self.fusion = build_fusion(fusion, feature_dim, dropout)
                self.classifier = ClassifierHead(feature_dim, num_classes, dropout)
        else:
            raise ValueError(f"unknown modality: {modality}")

    def forward(
        self,
        image: torch.Tensor | None = None,
        image_stats: torch.Tensor | None = None,
        spectrum: torch.Tensor | None = None,
        abundance: torch.Tensor | None = None,
        spectral_prior: torch.Tensor | None = None,
        context: torch.Tensor | None = None,
        return_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if self.modality == "image":
            f_img = self._apply_image_stats(self.image_encoder(image), image_stats)
            f_img = self._apply_context(f_img, context)
            logits = self.classifier(f_img)
            if return_features:
                return logits, {"image": f_img, "fused": f_img}
            return logits
        if self.modality == "spectrum":
            f_spec = self._apply_spectral_prior(
                self.spectral_encoder(spectrum, abundance), spectral_prior
            )
            f_spec = self._apply_context(f_spec, context)
            logits = self.classifier(f_spec)
            logits = self._apply_prior_logits(logits, spectral_prior)
            if return_features:
                return logits, {"spectrum": f_spec, "fused": f_spec}
            return logits

        f_img = self._apply_image_stats(self.image_encoder(image), image_stats)
        f_img = self._apply_context(f_img, context)
        f_spec = self._apply_spectral_prior(
            self.spectral_encoder(spectrum, abundance), spectral_prior
        )
        f_spec = self._apply_context(f_spec, context)

        if self.fusion_name == "late":
            logits_img = self.classifier_img(f_img)
            logits_spec = self.classifier_spec(f_spec)
            alpha = torch.sigmoid(self.alpha)
            logits = alpha * logits_img + (1 - alpha) * logits_spec
            logits = self._apply_prior_logits(logits, spectral_prior)
            if return_features:
                fused = alpha * f_img + (1 - alpha) * f_spec
                return logits, {"image": f_img, "spectrum": f_spec, "fused": fused}
            return logits

        fused = self.fusion(f_img, f_spec)
        logits = self.classifier(fused)
        logits = self._apply_prior_logits(logits, spectral_prior)
        if return_features:
            return logits, {"image": f_img, "spectrum": f_spec, "fused": fused}
        return logits

    def _apply_spectral_prior(
        self, f_spec: torch.Tensor, spectral_prior: torch.Tensor | None
    ) -> torch.Tensor:
        if (
            self.prior_encoder is None
            or spectral_prior is None
            or spectral_prior.shape[-1] == 0
        ):
            return f_spec
        return f_spec + self.prior_encoder(spectral_prior)

    def _apply_image_stats(
        self, f_img: torch.Tensor, image_stats: torch.Tensor | None
    ) -> torch.Tensor:
        if (
            self.image_stats_encoder is None
            or image_stats is None
            or image_stats.shape[-1] == 0
        ):
            return f_img
        return f_img + self.image_stats_encoder(image_stats)

    def _apply_context(
        self, feature: torch.Tensor, context: torch.Tensor | None
    ) -> torch.Tensor:
        if (
            self.context_encoder is None
            or context is None
            or context.shape[-1] == 0
        ):
            return feature
        return feature + self.context_encoder(context)

    def _apply_prior_logits(
        self, logits: torch.Tensor, spectral_prior: torch.Tensor | None
    ) -> torch.Tensor:
        if (
            self.prior_logits is None
            or self.prior_logit_scale is None
            or spectral_prior is None
            or spectral_prior.shape[-1] == 0
        ):
            return logits
        prior = spectral_prior.clamp_min(1e-6).log()
        scale = torch.nn.functional.softplus(self.prior_logit_scale)
        return logits + scale * self.prior_logits(prior)
