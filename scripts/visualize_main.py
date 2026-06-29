"""Interpretability outputs for the trained main model.

Produces (for a few samples per class, plus a few misclassified):
  * intermediate feature maps (stage2 / stage3)
  * Grad-CAM / Grad-CAM++ overlays on the ROI
  * spectral band importance, NMF endmembers, and per-sample abundance bars

Usage:
    python scripts/visualize_main.py --config configs/default.yaml \
        --checkpoint outputs/checkpoints/best_macro_f1.pth
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.features.pipeline import PreprocessPipeline  # noqa: E402
from src.interpret.feature_maps import FeatureMapExtractor, save_feature_maps  # noqa: E402
from src.interpret.gradcam import GradCAM, save_gradcam_overlay  # noqa: E402
from src.interpret.spectral_viz import (  # noqa: E402
    save_abundance_bar,
    save_band_importance,
    save_endmembers,
)
from src.models.build import build_model  # noqa: E402
from src.train.datamodule import build_dataset  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.utils.paths import resolve_path, select_device  # noqa: E402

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default="outputs/checkpoints/best_macro_f1.pth")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = select_device(cfg.project.device)
    classes = list(cfg.data.classes)
    fig_root = Path(resolve_path(cfg.output.figures))
    dpi = int(cfg.visualization.save_dpi)
    n_per_class = int(cfg.visualization.num_samples_per_class)
    n_wrong = 2 if bool(cfg.visualization.include_misclassified) else 0

    ckpt = torch.load(resolve_path(args.checkpoint), map_location=device, weights_only=False)
    seed = int(ckpt.get("seed", cfg.project.seed))
    num_bands = int(ckpt["num_bands"])
    abundance_dim = int(ckpt["abundance_dim"])

    cache_dir = Path(resolve_path(cfg.output.cache))
    pipeline = PreprocessPipeline.load(cache_dir / f"pipeline_seed{seed}.joblib")
    test_df = pd.read_csv(
        cache_dir / f"split_test_seed{seed}.csv", dtype={"angle": str, "distance": str}
    )

    ds = build_dataset(cfg, test_df, pipeline, train=False)
    model = build_model(cfg, num_bands=num_bands, abundance_dim=abundance_dim)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    # Predictions over the full test split.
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

    chosen = _select_samples(test_df, y_true, y_pred, classes, n_per_class, n_wrong)
    logger.info("Selected %d samples for visualization", len(chosen))

    layer_names = list(cfg.visualization.feature_map_layers)
    fm_channels = int(cfg.visualization.feature_map_channels)
    gradcam_mode = "gradcampp" if "plus" in str(cfg.visualization.gradcam_method) else "gradcam"

    # ----- per-sample feature maps + Grad-CAM -----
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

        if pipeline.abundance_dim > 0:
            save_abundance_bar(
                s["abundance"].cpu().numpy(),
                fig_root / "spectra" / f"abundance_{cname}_{sid}.png",
                title=f"{cname} abundance",
                dpi=dpi,
            )

    # ----- global spectral plots -----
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

    logger.info("Visualization outputs written under %s", fig_root)


if __name__ == "__main__":
    main()
