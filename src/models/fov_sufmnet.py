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
from .image_encoder import LightweightResNetEncoder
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
        use_band_attention: bool = True,
        in_channels: int = 1,
    ):
        super().__init__()
        self.modality = modality
        self.fusion_name = fusion
        self.num_classes = num_classes
        self.feature_dim = feature_dim

        self.image_encoder = LightweightResNetEncoder(
            in_channels=in_channels,
            feature_dim=feature_dim,
            attention=image_attention,
        )
        self.spectral_encoder = SpectralCNNTransformerEncoder(
            num_bands=num_bands,
            feature_dim=feature_dim,
            abundance_dim=abundance_dim,
            use_band_attention=use_band_attention,
            dropout=dropout,
        )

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
        spectrum: torch.Tensor | None = None,
        abundance: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.modality == "image":
            return self.classifier(self.image_encoder(image))
        if self.modality == "spectrum":
            return self.classifier(self.spectral_encoder(spectrum, abundance))

        f_img = self.image_encoder(image)
        f_spec = self.spectral_encoder(spectrum, abundance)

        if self.fusion_name == "late":
            logits_img = self.classifier_img(f_img)
            logits_spec = self.classifier_spec(f_spec)
            alpha = torch.sigmoid(self.alpha)
            return alpha * logits_img + (1 - alpha) * logits_spec

        fused = self.fusion(f_img, f_spec)
        return self.classifier(fused)
