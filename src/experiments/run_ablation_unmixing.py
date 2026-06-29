"""Spectral-unmixing ablation: without unmixing, with NMF, and n_components sweep.

Usage:
    python -m src.experiments.run_ablation_unmixing --config configs/default.yaml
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


def _run(cfg, df, seeds, device, label, progress=None):
    rows = []
    for seed in seeds:
        if progress is not None:
            progress.step(desc=f"{label} | seed={seed}")
        splits, pipeline = prepare(cfg, df, seed)
        rows.append(
            train_eval_dl(
                cfg, df, seed, modality="both",
                device=device, splits=splits, pipeline=pipeline,
            )
        )
    summary = aggregate(rows)
    summary["setting"] = label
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

    n_list = [int(x) for x in cfg.unmixing.n_components_list]
    progress = Progress((1 + len(n_list)) * len(seeds), title="解混消融")

    table = []

    sub = deep_update(cfg, {"unmixing": {"enabled": False}})
    table.append(_run(sub, df, seeds, device, "without_unmixing", progress))
    logger.info("without_unmixing f1=%s", table[-1].get("macro_f1"))

    for n in n_list:
        sub = deep_update(cfg, {"unmixing": {"enabled": True, "n_components": n}})
        table.append(_run(sub, df, seeds, device, f"nmf_n{n}", progress))
        logger.info("nmf n=%d f1=%s", n, table[-1].get("macro_f1"))
    progress.done()

    out = pd.DataFrame(table)[["setting"] + METRIC_KEYS]
    out_path = Path(ensure_dir(cfg.output.tables)) / "ablation_unmixing.csv"
    out.to_csv(out_path, index=False)
    logger.info("Wrote %s", out_path)


if __name__ == "__main__":
    main()
