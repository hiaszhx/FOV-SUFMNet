"""Model factory: build a :class:`FOVSUFMNet` from config + data dimensions."""
from __future__ import annotations

from ..config import Config
from .fov_sufmnet import FOVSUFMNet


def build_model(
    cfg: Config,
    num_bands: int,
    abundance_dim: int,
    modality: str | None = None,
    fusion: str | None = None,
) -> FOVSUFMNet:
    """Construct the model.

    ``modality`` / ``fusion`` override config values (used by ablations).
    """
    mcfg = cfg.model
    attention = "cbam" if "cbam" in str(mcfg.image_encoder).lower() else "se"
    use_abundance = bool(cfg.unmixing.enabled) and abundance_dim > 0
    return FOVSUFMNet(
        num_bands=num_bands,
        num_classes=int(cfg.data.num_classes),
        feature_dim=int(mcfg.feature_dim),
        abundance_dim=abundance_dim if use_abundance else 0,
        fusion=fusion or mcfg.fusion,
        modality=modality or "both",
        dropout=float(mcfg.dropout),
        image_attention=attention,
        use_band_attention=bool(mcfg.get("use_band_attention", True)),
        in_channels=int(cfg.image.channels),
    )
