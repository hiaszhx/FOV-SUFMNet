"""Augmentation ablation: none / image-only / spectrum-only / both.

Usage:
    python -m src.experiments.run_ablation_augment --config configs/default.yaml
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

# (label, image_aug, spectrum_aug)
SETTINGS = [
    ("no_augmentation", False, False),
    ("image_only", True, False),
    ("spectrum_only", False, True),
    ("image+spectrum", True, True),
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

    # Pipeline is independent of augmentation, so reuse per seed.
    prepared = [(s, *prepare(cfg, df, s)) for s in seeds]

    table = []
    progress = Progress(len(SETTINGS) * len(seeds), title="增强消融")
    for label, img_on, spec_on in SETTINGS:
        sub = deep_update(
            cfg,
            {"augmentation": {"image": {"enabled": img_on}, "spectrum": {"enabled": spec_on}}},
        )
        rows = []
        for seed, splits, pipeline in prepared:
            progress.step(desc=f"{label} | seed={seed}")
            rows.append(
                train_eval_dl(
                    sub, df, seed, modality="both", use_augment=True,
                    device=device, splits=splits, pipeline=pipeline,
                )
            )
        summary = aggregate(rows)
        summary["setting"] = label
        table.append(summary)
        logger.info("%-20s f1=%s", label, summary.get("macro_f1"))
    progress.done()

    out = pd.DataFrame(table)[["setting"] + METRIC_KEYS]
    out_path = Path(ensure_dir(cfg.output.tables)) / "ablation_augment.csv"
    out.to_csv(out_path, index=False)
    logger.info("Wrote %s", out_path)


if __name__ == "__main__":
    main()
