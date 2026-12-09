"""Model factory: build a :class:`FOVSUFMNet` from config + data dimensions."""
from __future__ import annotations

from ..config import Config
from .fov_sufmnet import FOVSUFMNet


def build_model(
    cfg: Config,
    num_bands: int,
    abundance_dim: int,
    spectral_prior_dim: int = 0,
    modality: str | None = None,
    fusion: str | None = None,
    pipeline=None,
) -> FOVSUFMNet:
    """Construct the model.

    ``modality`` / ``fusion`` override config values (used by ablations).
    """
    mcfg = cfg.model
    attention = "cbam" if "cbam" in str(mcfg.image_encoder).lower() else "se"
    use_abundance = bool(cfg.unmixing.enabled) and abundance_dim > 0
    in_channels = int(cfg.image.channels)
    main_roi_channel = 0
    if bool(cfg.image.get("multi_scale_enabled", False)):
        sizes = list(cfg.image.get("multi_scale_sizes", [cfg.image.roi_size]))
        if int(cfg.image.roi_size) not in [int(s) for s in sizes]:
            sizes = [cfg.image.roi_size] + sizes
        in_channels = len(sizes)
        main_roi_channel = [int(s) for s in sizes].index(int(cfg.image.roi_size))
    if bool(cfg.image.get("local_contrast_enabled", False)):
        in_channels += len(list(cfg.image.get("local_contrast_sigmas", [1.5, 3.0, 6.0])))
    roi_detail = mcfg.get("roi_detail", "none")
    if roi_detail != "none" and (in_channels != 1 or cfg.image.resize_to != 64):
        raise ValueError("ROI detail requires a single-channel 64 x 64 input")
    model = FOVSUFMNet(
        num_bands=num_bands,
        num_classes=int(cfg.data.num_classes),
        feature_dim=int(mcfg.feature_dim),
        abundance_dim=abundance_dim if use_abundance else 0,
        fusion=fusion or mcfg.fusion,
        modality=modality or "both",
        dropout=float(mcfg.dropout),
        image_attention=attention,
        image_encoder=str(mcfg.image_encoder),
        image_pretrained_path=mcfg.get("image_pretrained_path", None),
        image_freeze_stem=bool(mcfg.get("image_freeze_stem", False)),
        image_mixstyle_enabled=bool(mcfg.get("mixstyle_enabled", False)),
        image_mixstyle_p=float(mcfg.get("mixstyle_p", 0.5)),
        image_mixstyle_alpha=float(mcfg.get("mixstyle_alpha", 0.1)),
        use_band_attention=bool(mcfg.get("use_band_attention", True)),
        in_channels=in_channels,
        spectral_prior_dim=spectral_prior_dim
        if bool(mcfg.get("use_spectral_prior", False))
        else 0,
        image_stats_dim=10 if bool(mcfg.get("use_image_stats", False)) else 0,
        context_dim=5 if bool(mcfg.get("use_context", False)) else 0,
        spectral_phys_decomp=bool(mcfg.get("spectral_phys_decomp", False)),
        main_roi_channel=main_roi_channel,
        roi_detail=roi_detail,
        roi_phase_average=bool(mcfg.get("roi_phase_average", False)),
    )
    stem = model.spectral_encoder.phys_stem
    if pipeline is not None and stem is not None:
        if pipeline.selected_wavenumbers_ is None:
            raise ValueError("physical derivatives require selected physical bands")
        stem.set_axis(pipeline.selected_wavenumbers_, pipeline.band_selector_.selected_indices_)
    return model
