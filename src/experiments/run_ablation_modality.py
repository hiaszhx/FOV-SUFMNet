"""Modality-contribution ablation: image-only / spectrum-only / fusion variants.

Usage:
    python -m src.experiments.run_ablation_modality --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import deep_update, load_config  # noqa: E402
from src.data.build_metadata import load_metadata  # noqa: E402
from src.experiments.common import (  # noqa: E402
    METRIC_KEYS,
    aggregate,
    prepare,
    train_eval_dl,
)
from src.utils.logging import get_logger  # noqa: E402
from src.utils.paths import ensure_dir, select_device  # noqa: E402
from src.utils.progress import Progress  # noqa: E402

logger = get_logger()

# (label, modality, unmixing_enabled)
SETTINGS = [
    ("image_only", "image", True),
    ("spectrum_only", "spectrum", True),
    ("image+selected_spectrum", "both", False),
    ("image+spectrum+unmixing(full)", "both", True),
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

    table = []
    progress = Progress(len(SETTINGS) * len(seeds), title="模态消融")
    for label, modality, unmix in SETTINGS:
        sub = deep_update(cfg, {"unmixing": {"enabled": unmix}})
        rows = []
        for seed in seeds:
            progress.step(desc=f"{label} | seed={seed}")
            splits, pipeline = prepare(sub, df, seed)
            rows.append(
                train_eval_dl(
                    sub, df, seed, modality=modality,
                    device=device, splits=splits, pipeline=pipeline,
                )
            )
        summary = aggregate(rows)
        summary["setting"] = label
        table.append(summary)
        logger.info("%-32s f1=%s", label, summary.get("macro_f1"))
    progress.done()

    out = pd.DataFrame(table)[["setting"] + METRIC_KEYS]
    out_path = Path(ensure_dir(cfg.output.tables)) / "ablation_modality.csv"
    out.to_csv(out_path, index=False)
    logger.info("Wrote %s", out_path)


if __name__ == "__main__":
    main()
