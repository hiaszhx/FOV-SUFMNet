"""Band-selection ablation: method comparison + K sweep.

The pipeline must be refit per setting because band selection changes the
spectral features.

Usage:
    python -m src.experiments.run_ablation_band --config configs/default.yaml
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

METHODS = ["none", "pca", "chi2", "mutual_info"]


def _run(cfg, df, seeds, device, label_key, label_val, progress=None):
    rows = []
    for seed in seeds:
        if progress is not None:
            progress.step(desc=f"{label_val} | seed={seed}")
        splits, pipeline = prepare(cfg, df, seed)
        rows.append(
            train_eval_dl(
                cfg, df, seed, modality="both",
                device=device, splits=splits, pipeline=pipeline,
            )
        )
    summary = aggregate(rows)
    summary[label_key] = label_val
    return summary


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
    top_k = int(cfg.band_selection.top_k)

    k_list = [int(x) for x in cfg.band_selection.top_k_list]
    total = (len(METHODS) + len(k_list)) * len(seeds)
    progress = Progress(total, title="波段消融")

    table = []
    # Method comparison at the main K.
    for method in METHODS:
        enabled = method != "none"
        sub = deep_update(
            cfg, {"band_selection": {"enabled": enabled, "method": method, "top_k": top_k}}
        )
        summary = _run(sub, df, seeds, device, "setting", f"{method}@{top_k}", progress)
        table.append(summary)
        logger.info("band method=%-12s f1=%s", method, summary.get("macro_f1"))

    # K sweep for chi2.
    for k in k_list:
        sub = deep_update(
            cfg, {"band_selection": {"enabled": True, "method": "chi2", "top_k": k}}
        )
        summary = _run(sub, df, seeds, device, "setting", f"chi2@{k}", progress)
        table.append(summary)
        logger.info("band chi2 K=%-5d f1=%s", k, summary.get("macro_f1"))
    progress.done()

    out = pd.DataFrame(table)[["setting"] + METRIC_KEYS]
    out_path = Path(ensure_dir(cfg.output.tables)) / "ablation_band.csv"
    out.to_csv(out_path, index=False)
    logger.info("Wrote %s", out_path)


if __name__ == "__main__":
    main()
