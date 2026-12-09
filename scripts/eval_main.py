"""Evaluate a trained checkpoint on its held-out test split.

Usage:
    python scripts/eval_main.py --config configs/default.yaml \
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

from src.config import deep_update, load_config  # noqa: E402
from src.data.build_metadata import load_metadata  # noqa: E402
from src.features.pipeline import PreprocessPipeline  # noqa: E402
from src.models.build import build_model  # noqa: E402
from src.train.datamodule import build_dataset, build_loader, make_splits  # noqa: E402
from src.train.trainer import evaluate  # noqa: E402
from src.train.inference import inference_precision  # noqa: E402
from src.train.metrics import plot_confusion_matrix  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.utils.paths import checkpoint_suffix, ensure_dir, resolve_path, select_device  # noqa: E402

logger = get_logger()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--checkpoint", default="outputs/checkpoints/best_macro_f1.pth"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = select_device(cfg.project.device)

    ckpt = torch.load(resolve_path(args.checkpoint), map_location=device, weights_only=False)
    cfg = deep_update(cfg, ckpt.get("config", {}))
    seed = int(ckpt.get("seed", cfg.project.seed))
    fold = ckpt.get("fold")
    num_bands = int(ckpt["num_bands"])
    abundance_dim = int(ckpt["abundance_dim"])
    spectral_prior_dim = int(ckpt.get("spectral_prior_dim", 0))
    context_dim = int(ckpt.get("context_dim", 0))
    cfg.model.use_context = context_dim > 0

    cache_dir = Path(resolve_path(cfg.output.cache))
    suffix = checkpoint_suffix(ckpt)
    pipeline_path = cache_dir / f"pipeline_seed{seed}{suffix}.joblib"
    pipeline = PreprocessPipeline.load(pipeline_path)

    test_path = cache_dir / f"split_test_seed{seed}{suffix}.csv"
    fallback_test_path = cache_dir / f"split_test_seed{seed}.csv"
    if test_path.exists():
        test_df = pd.read_csv(test_path, dtype={"angle": str, "distance": str})
    elif fallback_test_path.exists():
        test_df = pd.read_csv(fallback_test_path, dtype={"angle": str, "distance": str})
    else:
        df = load_metadata(cfg)
        test_df = make_splits(cfg, df, seed)["test"]
        logger.info("Rebuilt deterministic test split from metadata for seed %d.", seed)

    test_ds = build_dataset(cfg, test_df, pipeline, train=False)
    loader_seed = seed + int(fold) if fold is not None else seed
    test_loader = build_loader(test_ds, cfg, shuffle=False, seed=loader_seed)

    model = build_model(
        cfg,
        num_bands=num_bands,
        abundance_dim=abundance_dim,
        spectral_prior_dim=spectral_prior_dim,
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device)

    with inference_precision(device):
        metrics = evaluate(model, test_loader, device, int(cfg.data.num_classes),
                           prior_alpha=float(ckpt.get("prior_alpha", 1.0)))
    logger.info(
        "TEST | acc %.4f | precision %.4f | recall %.4f | f1 %.4f | auc %.4f",
        metrics["accuracy"],
        metrics["precision"],
        metrics["recall"],
        metrics["macro_f1"],
        metrics["auc"],
    )

    tables_dir = ensure_dir(cfg.output.tables)
    row = {k: metrics[k] for k in ["accuracy", "precision", "recall", "macro_f1", "auc"]}
    row["seed"] = seed
    if fold is not None:
        row["fold"] = int(fold)
    pd.DataFrame([row]).to_csv(Path(tables_dir) / "eval_main.csv", index=False)

    fig_path = (
        Path(resolve_path(cfg.output.figures))
        / "confusion_matrix"
        / "main_confusion_matrix.png"
    )
    plot_confusion_matrix(
        np.asarray(metrics["confusion_matrix"]),
        list(cfg.data.classes),
        fig_path,
        title="FOV-SUFMNet (test)",
        dpi=int(cfg.visualization.save_dpi),
    )
    logger.info("Saved confusion matrix -> %s", fig_path)


if __name__ == "__main__":
    main()
