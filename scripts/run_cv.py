"""5-fold stratified cross-validation for the main model (supplementary, AGENTS 6.2).

Each fold is used once as the held-out test set; a small stratified validation
split is carved from the remaining folds for early stopping. The pipeline is
fit on the training portion only (no leakage).

Usage:
    python scripts/run_cv.py --config configs/default.yaml
Outputs:
    outputs/tables/cv_results.csv  (per-fold + mean +/- std)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.data.build_metadata import load_metadata  # noqa: E402
from src.data.split import kfold_splits  # noqa: E402
from src.experiments.common import METRIC_KEYS, train_eval_dl  # noqa: E402
from src.features.pipeline import PreprocessPipeline  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.utils.paths import ensure_dir, select_device  # noqa: E402
from src.utils.progress import Progress  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

logger = get_logger()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--k-folds", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = select_device(cfg.project.device)
    df = load_metadata(cfg)
    seed = int(cfg.project.seed)
    k = args.k_folds if args.k_folds is not None else int(cfg.split.k_folds)

    set_seed(seed)
    progress = Progress(k, title="交叉验证")
    rows = []
    for fold, train_full, test_fold in kfold_splits(df, label_col="label_id", k=k, seed=seed):
        progress.step(desc=f"fold={fold + 1}/{k}")
        # Carve a stratified validation split from the training folds.
        val_frac = float(cfg.split.val_ratio) / (
            float(cfg.split.train_ratio) + float(cfg.split.val_ratio)
        )
        tr_idx, val_idx = train_test_split(
            np.arange(len(train_full)),
            test_size=val_frac,
            stratify=train_full["label_id"].to_numpy(),
            random_state=seed,
        )
        splits = {
            "train": train_full.iloc[tr_idx].reset_index(drop=True),
            "val": train_full.iloc[val_idx].reset_index(drop=True),
            "test": test_fold.reset_index(drop=True),
        }
        pipeline = PreprocessPipeline(cfg).fit(splits["train"])
        metrics = train_eval_dl(
            cfg, df, seed, modality="both", device=device,
            splits=splits, pipeline=pipeline,
        )
        metrics["fold"] = fold
        rows.append(metrics)
        logger.info("fold %d | f1=%.4f acc=%.4f", fold, metrics["macro_f1"], metrics["accuracy"])
    progress.done()

    results = pd.DataFrame(rows)
    summary = {"fold": "mean+/-std"}
    for key in METRIC_KEYS:
        summary[key] = f"{results[key].mean():.4f}+/-{results[key].std():.4f}"
    out_df = pd.concat([results[["fold"] + METRIC_KEYS], pd.DataFrame([summary])], ignore_index=True)

    out_path = Path(ensure_dir(cfg.output.tables)) / "cv_results.csv"
    out_df.to_csv(out_path, index=False)
    logger.info("Wrote %s", out_path)
    for key in METRIC_KEYS:
        logger.info("%-10s %s", key, summary[key])


if __name__ == "__main__":
    main()
