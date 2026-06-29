"""Reusable interpretability driver.

``generate_visualizations`` works directly on an in-memory model + fitted
pipeline + test split, so it can be called during training (independent of
checkpoint saving) or from the standalone ``visualize_main.py`` script.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..config import Config
from ..train.datamodule import build_dataset
from ..utils.logging import get_logger
from ..utils.paths import resolve_path
from .feature_maps import FeatureMapExtractor, save_feature_maps
from .gradcam import GradCAM, save_gradcam_overlay
from .spectral_viz import (
    save_abundance_bar,
    save_band_attention,
    save_band_importance,
    save_endmembers,
)

logger = get_logger()


def _select_samples(df, y_true, y_pred, classes, n_correct, n_wrong):
    chosen = []
    for cid, cname in enumerate(classes):
        idx = np.where(y_true == cid)[0]
        correct = [i for i in idx if y_pred[i] == cid][:n_correct]
        wrong = [i for i in idx if y_pred[i] != cid][:n_wrong]
        for i in correct:
            chosen.append((i, cname, True))
        for i in wrong:
            chosen.append((i, cname, False))
    return chosen


def generate_visualizations(
    cfg: Config,
    model: torch.nn.Module,
    pipeline,
    test_df: pd.DataFrame,
    device: str,
    seed: int,
) -> None:
    """Produce feature maps, Grad-CAM overlays, and spectral plots."""
    classes = list(cfg.data.classes)
    fig_root = Path(resolve_path(cfg.output.figures))
    dpi = int(cfg.visualization.save_dpi)
    n_per_class = int(cfg.visualization.num_samples_per_class)
    n_wrong = 2 if bool(cfg.visualization.include_misclassified) else 0

    test_df = test_df.reset_index(drop=True)
    ds = build_dataset(cfg, test_df, pipeline, train=False)
    model.to(device).eval()

    band_attn = getattr(getattr(model, "spectral_encoder", None), "band_attention", None)
    attn_sum = None
    attn_count = 0

    y_true = test_df["label_id"].to_numpy()
    y_pred = np.zeros(len(ds), dtype=int)
    with torch.no_grad():
        for i in range(len(ds)):
            s = ds[i]
            logits = model(
                image=s["image"].unsqueeze(0).to(device),
                spectrum=s["spectrum"].unsqueeze(0).to(device),
                abundance=s["abundance"].unsqueeze(0).to(device),
            )
            y_pred[i] = int(logits.argmax(1).item())
            if band_attn is not None and band_attn.last_weights is not None:
                w = band_attn.last_weights[0].cpu().numpy()
                attn_sum = w if attn_sum is None else attn_sum + w
                attn_count += 1

    chosen = _select_samples(test_df, y_true, y_pred, classes, n_per_class, n_wrong)
    logger.info("Visualizing %d samples (feature maps + Grad-CAM)", len(chosen))

    layer_names = list(cfg.visualization.feature_map_layers)
    fm_channels = int(cfg.visualization.feature_map_channels)
    gradcam_mode = (
        "gradcampp" if "plus" in str(cfg.visualization.gradcam_method) else "gradcam"
    )

    for idx, cname, correct in chosen:
        s = ds[idx]
        sid = s["sample_id"]
        tag = "correct" if correct else f"wrong_as_{classes[y_pred[idx]]}"
        image = s["image"].unsqueeze(0).to(device)
        spectrum = s["spectrum"].unsqueeze(0).to(device)
        abundance = s["abundance"].unsqueeze(0).to(device)

        extractor = FeatureMapExtractor(model, layer_names)
        with torch.no_grad():
            model(image=image, spectrum=spectrum, abundance=abundance)
        for lname in layer_names:
            if lname in extractor.activations:
                short = lname.split(".")[-1]
                save_feature_maps(
                    extractor.activations[lname],
                    fig_root / "feature_maps" / f"featuremap_{cname}_{sid}_{short}.png",
                    num_channels=fm_channels,
                    title=f"{cname} {short}",
                    dpi=dpi,
                )
        extractor.remove()

        try:
            cam_engine = GradCAM(model, model.image_encoder.last_conv, mode=gradcam_mode)
            cam = cam_engine(image, spectrum, abundance, target_class=int(y_true[idx]))
            cam_engine.remove()
            save_gradcam_overlay(
                s["image"][0].cpu().numpy(),
                cam,
                fig_root / "gradcam" / f"gradcam_{cname}_{sid}_{tag}.png",
                title=f"{cname} ({tag})",
                dpi=dpi,
            )
        except Exception as exc:  # pragma: no cover - encoder may lack last_conv
            logger.warning("Grad-CAM skipped for %s: %s", sid, exc)

        if pipeline.abundance_dim > 0:
            save_abundance_bar(
                s["abundance"].cpu().numpy(),
                fig_root / "spectra" / f"abundance_{cname}_{sid}.png",
                title=f"{cname} abundance",
                dpi=dpi,
            )

    # Global spectral plots.
    bs = pipeline.band_selector_
    if bs is not None and bs.is_index_based and pipeline.reference_axis_ is not None:
        save_band_importance(
            pipeline.reference_axis_,
            np.asarray(bs.scores_),
            bs.selected_indices_,
            fig_root / "band_importance" / f"selected_bands_seed_{seed}.png",
            out_csv=fig_root / "band_importance" / f"selected_bands_seed_{seed}.csv",
            dpi=dpi,
        )
    if pipeline.unmixer_ is not None and pipeline.unmixer_.endmembers_ is not None:
        save_endmembers(
            pipeline.selected_wavenumbers_,
            pipeline.unmixer_.endmembers_,
            fig_root / "spectra" / f"nmf_endmembers_seed_{seed}.png",
            dpi=dpi,
        )
    if attn_sum is not None and attn_count > 0:
        save_band_attention(
            pipeline.selected_wavenumbers_,
            attn_sum / attn_count,
            fig_root / "band_importance" / f"band_attention_seed_{seed}.png",
            out_csv=fig_root / "band_importance" / f"band_attention_seed_{seed}.csv",
            dpi=dpi,
        )

    logger.info("Visualization outputs written under %s", fig_root)
