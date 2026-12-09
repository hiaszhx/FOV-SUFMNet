"""Standalone interpretability outputs for a trained checkpoint.

Requires artifacts saved by ``train_main.py --save-checkpoints``. (Note: the same
visualizations are also produced automatically during training; this script is
only needed to regenerate them from a saved checkpoint.)

Usage:
    python scripts/visualize_main.py --config configs/default.yaml \
        --checkpoint outputs/checkpoints/best_macro_f1.pth
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import deep_update, load_config  # noqa: E402
from src.features.pipeline import PreprocessPipeline  # noqa: E402
from src.interpret.visualize import generate_visualizations  # noqa: E402
from src.models.build import build_model  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.utils.paths import checkpoint_suffix, resolve_path, select_device  # noqa: E402

logger = get_logger()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default="outputs/checkpoints/best_macro_f1.pth")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = select_device(cfg.project.device)

    ckpt = torch.load(resolve_path(args.checkpoint), map_location=device, weights_only=False)
    cfg = deep_update(cfg, ckpt.get("config", {}))
    seed = int(ckpt.get("seed", cfg.project.seed))
    num_bands = int(ckpt["num_bands"])
    abundance_dim = int(ckpt["abundance_dim"])
    spectral_prior_dim = int(ckpt.get("spectral_prior_dim", 0))
    context_dim = int(ckpt.get("context_dim", 0))
    cfg.model.use_context = context_dim > 0

    cache_dir = Path(resolve_path(cfg.output.cache))
    suffix = checkpoint_suffix(ckpt)
    pipeline = PreprocessPipeline.load(cache_dir / f"pipeline_seed{seed}{suffix}.joblib")
    test_df = pd.read_csv(
        cache_dir / f"split_test_seed{seed}{suffix}.csv", dtype={"angle": str, "distance": str}
    )

    model = build_model(
        cfg,
        num_bands=num_bands,
        abundance_dim=abundance_dim,
        spectral_prior_dim=spectral_prior_dim,
    )
    model.load_state_dict(ckpt["model_state"])

    generate_visualizations(cfg, model, pipeline, test_df, device, seed, prior_alpha=ckpt.get("prior_alpha", 1.0))


if __name__ == "__main__":
    main()
