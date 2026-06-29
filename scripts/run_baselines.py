"""Run classical + deep baselines under the same split/pipeline as the main model.

Usage:
    python scripts/run_baselines.py --config configs/default.yaml
Outputs:
    outputs/tables/baselines.csv  (per-method mean +/- std over seeds)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.data.build_metadata import load_metadata  # noqa: E402
from src.models.baselines import run_sklearn_baseline  # noqa: E402
from src.experiments.common import (  # noqa: E402
    METRIC_KEYS,
    aggregate,
    prepare,
    split_features,
    train_eval_dl,
)
from src.utils.logging import get_logger  # noqa: E402
from src.utils.paths import ensure_dir, select_device  # noqa: E402
from src.utils.progress import Progress  # noqa: E402

logger = get_logger()

SKLEARN_BASELINES = [
    ("SVM (spectrum)", "svm"),
    ("RF (spectrum)", "rf"),
    ("KNN (spectrum)", "knn"),
    ("PCA+SVM", "pca_svm"),
    ("chi2+SVM", "chi2_svm"),
    ("NMF abundance+SVM", "nmf_svm"),
]

# Each entry: display name + kwargs forwarded to train_eval_dl.
DL_BASELINES = [
    ("MLP (spectrum)", {"single_modal": "mlp"}),
    ("1D-CNN (spectrum)", {"single_modal": "cnn1d"}),
    ("Spectral Transformer (spectrum)", {"modality": "spectrum"}),
    ("LightweightResNet (ROI)", {"modality": "image"}),
    ("ResNet18 (ROI)", {"modality": "image", "image_encoder": "resnet18"}),
    ("Concat Fusion", {"modality": "both", "fusion": "concat"}),
    ("Late Fusion", {"modality": "both", "fusion": "late"}),
    ("Gated Fusion", {"modality": "both", "fusion": "gated"}),
    ("Gated Cross-Attention", {"modality": "both", "fusion": "gated_cross_attention"}),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--num-seeds", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = select_device(cfg.project.device)
    df = load_metadata(cfg)
    base = int(cfg.project.seed)
    num_seeds = args.num_seeds if args.num_seeds is not None else int(cfg.split.num_seeds)
    seeds = [base + i for i in range(num_seeds)]
    num_classes = int(cfg.data.num_classes)

    table = []
    total = (len(SKLEARN_BASELINES) + len(DL_BASELINES)) * len(seeds)
    progress = Progress(total, title="对比实验")

    # Classical baselines (precompute features per seed once).
    feats_per_seed = []
    for seed in seeds:
        splits, pipeline = prepare(cfg, df, seed)
        feats_per_seed.append((seed, splits, pipeline, split_features(pipeline, splits)))

    for disp, key in SKLEARN_BASELINES:
        rows = []
        for seed, _, _, feats in feats_per_seed:
            progress.step(desc=f"{disp} | seed={seed}")
            rows.append(run_sklearn_baseline(key, feats, num_classes))
        summary = aggregate(rows)
        summary["method"] = disp
        summary["params"] = ""
        table.append(summary)
        logger.info("%-30s f1=%s", disp, summary.get("macro_f1"))

    # Deep baselines (reuse the prepared split/pipeline per seed).
    for disp, kwargs in DL_BASELINES:
        rows = []
        for seed, splits, pipeline, _ in feats_per_seed:
            progress.step(desc=f"{disp} | seed={seed}")
            rows.append(
                train_eval_dl(
                    cfg, df, seed, device=device,
                    splits=splits, pipeline=pipeline, **kwargs,
                )
            )
        summary = aggregate(rows)
        summary["method"] = disp
        summary["params"] = int(rows[0].get("params", 0))
        table.append(summary)
        logger.info(
            "%-30s f1=%s params=%s", disp, summary.get("macro_f1"), summary.get("params")
        )

    progress.done()

    out = pd.DataFrame(table)[["method"] + METRIC_KEYS + ["params"]]
    tables_dir = ensure_dir(cfg.output.tables)
    out_path = Path(tables_dir) / "baselines.csv"
    out.to_csv(out_path, index=False)
    logger.info("Wrote %s", out_path)


if __name__ == "__main__":
    main()
