"""ROI-size ablation (48 / 58 / 64 / 72) for the main fusion model.

Usage:
    python -m src.experiments.run_ablation_roi --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import load_config  # noqa: E402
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
    roi_sizes = [int(s) for s in cfg.image.roi_ablation_sizes]

    # The pipeline (spectral side) is independent of ROI size, so reuse it.
    prepared = [(s, *prepare(cfg, df, s)) for s in seeds]

    table = []
    progress = Progress(len(roi_sizes) * len(seeds), title="ROI消融")
    for roi in roi_sizes:
        rows = []
        for seed, splits, pipeline in prepared:
            progress.step(desc=f"roi={roi} | seed={seed}")
            rows.append(
                train_eval_dl(
                    cfg, df, seed, modality="both", roi_size=roi,
                    device=device, splits=splits, pipeline=pipeline,
                )
            )
        summary = aggregate(rows)
        summary["roi_size"] = roi
        table.append(summary)
        logger.info("roi=%d f1=%s", roi, summary.get("macro_f1"))
    progress.done()

    out = pd.DataFrame(table)[["roi_size"] + METRIC_KEYS]
    out_path = Path(ensure_dir(cfg.output.tables)) / "ablation_roi.csv"
    out.to_csv(out_path, index=False)
    logger.info("Wrote %s", out_path)


if __name__ == "__main__":
    main()
