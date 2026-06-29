"""Train the main FOV-SUFMNet model (multi-seed) and report mean +/- std.

Usage:
    python scripts/train_main.py --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config, to_plain_dict  # noqa: E402
from src.data.augment import build_augmenters  # noqa: E402
from src.data.build_metadata import load_metadata  # noqa: E402
from src.interpret.visualize import generate_visualizations  # noqa: E402
from src.models.build import build_model  # noqa: E402
from src.train.datamodule import (  # noqa: E402
    build_dataset,
    build_loader,
    fit_pipeline,
    make_splits,
)
from src.train.trainer import Trainer, evaluate  # noqa: E402
from src.train.metrics import plot_confusion_matrix  # noqa: E402
from src.train.profiling import profile_model  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.utils.paths import ensure_dir, resolve_path  # noqa: E402
from src.utils.progress import Progress  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

logger = get_logger()

METRIC_KEYS = ["accuracy", "precision", "recall", "macro_f1", "auc"]


def run_seed(cfg, df, seed, device, save_artifacts: bool, save_checkpoints: bool, visualize: bool):
    set_seed(seed)
    splits = make_splits(cfg, df, seed)
    pipeline = fit_pipeline(cfg, splits["train"])

    img_aug, spec_aug = build_augmenters(cfg)
    train_ds = build_dataset(
        cfg,
        splits["train"],
        pipeline,
        train=True,
        image_augmenter=img_aug,
        spectrum_augmenter=spec_aug,
    )
    val_ds = build_dataset(cfg, splits["val"], pipeline, train=False)
    test_ds = build_dataset(cfg, splits["test"], pipeline, train=False)

    train_loader = build_loader(train_ds, cfg, shuffle=True, seed=seed)
    val_loader = build_loader(val_ds, cfg, shuffle=False, seed=seed)
    test_loader = build_loader(test_ds, cfg, shuffle=False, seed=seed)

    model = build_model(
        cfg,
        num_bands=pipeline.spectrum_dim,
        abundance_dim=pipeline.abundance_dim,
    )
    logger.info(
        "seed %d | train=%d val=%d test=%d | bands=%d abundance=%d",
        seed,
        len(train_ds),
        len(val_ds),
        len(test_ds),
        pipeline.spectrum_dim,
        pipeline.abundance_dim,
    )

    trainer = Trainer(model, cfg, device)
    trainer.fit(train_loader, val_loader)
    test_metrics = evaluate(model, test_loader, device, int(cfg.data.num_classes))

    logger.info(
        "seed %d TEST | acc %.4f | f1 %.4f | auc %.4f",
        seed,
        test_metrics["accuracy"],
        test_metrics["macro_f1"],
        test_metrics["auc"],
    )

    if save_artifacts:
        # The confusion matrix is a result figure and is always saved.
        fig_path = (
            Path(resolve_path(cfg.output.figures))
            / "confusion_matrix"
            / "main_confusion_matrix.png"
        )
        plot_confusion_matrix(
            np.asarray(test_metrics["confusion_matrix"]),
            list(cfg.data.classes),
            fig_path,
            title=f"FOV-SUFMNet (seed {seed})",
            dpi=int(cfg.visualization.save_dpi),
        )
        logger.info("Saved confusion matrix -> %s", fig_path)

        # Efficiency metrics (params / FLOPs / inference latency).
        try:
            sample = test_ds[0]
            sample_inputs = (
                sample["image"].unsqueeze(0).to(device),
                sample["spectrum"].unsqueeze(0).to(device),
                sample["abundance"].unsqueeze(0).to(device),
            )
            eff = profile_model(model, sample_inputs, device)
            eff_row = {
                "model": cfg.model.name,
                "params": eff["params"],
                "flops": eff["flops"],
                "latency_ms": eff["latency_ms"],
            }
            pd.DataFrame([eff_row]).to_csv(
                Path(ensure_dir(cfg.output.tables)) / "efficiency.csv", index=False
            )
            logger.info(
                "Efficiency | params=%s FLOPs=%s latency=%.3fms",
                eff["params"],
                eff["flops"],
                eff["latency_ms"] if eff["latency_ms"] is not None else float("nan"),
            )
        except Exception as exc:
            logger.warning("Profiling failed (continuing): %s", exc)

        # Interpretability runs on the in-memory model, independent of checkpoint saving.
        if visualize:
            try:
                generate_visualizations(cfg, model, pipeline, splits["test"], device, seed)
            except Exception as exc:
                logger.warning("Visualization failed (continuing): %s", exc)

        if save_checkpoints:
            ckpt_dir = ensure_dir(cfg.output.checkpoints)
            cache_dir = ensure_dir(cfg.output.cache)
            trainer.save_checkpoint(
                Path(ckpt_dir) / "best_macro_f1.pth",
                extra={
                    "num_bands": pipeline.spectrum_dim,
                    "abundance_dim": pipeline.abundance_dim,
                    "num_classes": int(cfg.data.num_classes),
                    "fusion": cfg.model.fusion,
                    "seed": seed,
                    "config": to_plain_dict(cfg),
                },
            )
            trainer.save_checkpoint(Path(ckpt_dir) / "last.pth")
            pipeline.save(Path(cache_dir) / f"pipeline_seed{seed}.joblib")
            for name, part in splits.items():
                part.to_csv(Path(cache_dir) / f"split_{name}_seed{seed}.csv", index=False)
            logger.info("Saved checkpoint, pipeline, and splits (save_checkpoints=true).")
        else:
            logger.info("save_checkpoints=false -> not persisting checkpoint/pipeline/splits.")

    return {k: test_metrics[k] for k in METRIC_KEYS}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--num-seeds", type=int, default=None)
    parser.add_argument(
        "--save-checkpoints",
        action="store_true",
        help="Persist checkpoint/pipeline/splits (overrides config; needed for standalone eval/visualize).",
    )
    parser.add_argument(
        "--no-visualize",
        action="store_true",
        help="Disable the interpretability visualizations produced during training.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    save_checkpoints = bool(args.save_checkpoints or cfg.output.get("save_checkpoints", False))
    visualize = (not args.no_visualize) and bool(
        cfg.visualization.get("run_during_train", True)
    )
    device = _select_device(cfg)
    logger.info("Device: %s", device)

    df = load_metadata(cfg)
    base = int(cfg.project.seed)
    num_seeds = args.num_seeds if args.num_seeds is not None else int(cfg.split.num_seeds)
    seeds = [base + i for i in range(num_seeds)]

    rows = []
    progress = Progress(len(seeds), title="主模型训练")
    for i, seed in enumerate(seeds):
        progress.step(desc=f"seed={seed}")
        metrics = run_seed(
            cfg, df, seed, device,
            save_artifacts=(i == 0),
            save_checkpoints=save_checkpoints,
            visualize=visualize,
        )
        metrics["seed"] = seed
        rows.append(metrics)
    progress.done()

    results = pd.DataFrame(rows)
    summary = {"seed": "mean+/-std"}
    for k in METRIC_KEYS:
        summary[k] = f"{results[k].mean():.4f}+/-{results[k].std():.4f}"
    results_out = pd.concat([results, pd.DataFrame([summary])], ignore_index=True)

    tables_dir = ensure_dir(cfg.output.tables)
    out_path = Path(tables_dir) / "main_results.csv"
    results_out.to_csv(out_path, index=False)
    logger.info("Wrote %s", out_path)
    for k in METRIC_KEYS:
        logger.info("%-10s %s", k, summary[k])


def _select_device(cfg) -> str:
    from src.utils.paths import select_device

    return select_device(cfg.project.device)


if __name__ == "__main__":
    main()
