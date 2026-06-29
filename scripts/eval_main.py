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

from src.config import load_config  # noqa: E402
from src.features.pipeline import PreprocessPipeline  # noqa: E402
from src.models.build import build_model  # noqa: E402
from src.train.datamodule import build_dataset, build_loader  # noqa: E402
from src.train.trainer import evaluate  # noqa: E402
from src.train.metrics import plot_confusion_matrix  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.utils.paths import ensure_dir, resolve_path, select_device  # noqa: E402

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
    seed = int(ckpt.get("seed", cfg.project.seed))
    num_bands = int(ckpt["num_bands"])
    abundance_dim = int(ckpt["abundance_dim"])

    cache_dir = Path(resolve_path(cfg.output.cache))
    pipeline = PreprocessPipeline.load(cache_dir / f"pipeline_seed{seed}.joblib")
    test_df = pd.read_csv(
        cache_dir / f"split_test_seed{seed}.csv", dtype={"angle": str, "distance": str}
    )

    test_ds = build_dataset(cfg, test_df, pipeline, train=False)
    test_loader = build_loader(test_ds, cfg, shuffle=False, seed=seed)

    model = build_model(cfg, num_bands=num_bands, abundance_dim=abundance_dim)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)

    metrics = evaluate(model, test_loader, device, int(cfg.data.num_classes))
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
