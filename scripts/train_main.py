"""Train the main FOV-SUFMNet model (multi-seed) and report mean +/- std.

Usage:
    python scripts/train_main.py --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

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
from src.train.inference import calibrated_probability
from src.train.metrics import compute_metrics, plot_confusion_matrix  # noqa: E402
from src.train.profiling import profile_model  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.utils.paths import ensure_dir, resolve_path  # noqa: E402
from src.utils.progress import Progress  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

logger = get_logger()

METRIC_KEYS = ["accuracy", "precision", "recall", "macro_f1", "auc"]


def _artifact_tag(cfg) -> str:
    tag = str(cfg.output.get("artifact_tag", "")).strip()
    if tag and re.fullmatch(r"[A-Za-z0-9_-]+", tag) is None:
        raise ValueError("output.artifact_tag must contain only letters, digits, _ or -")
    return tag


def _tag_suffix(cfg) -> str:
    tag = _artifact_tag(cfg)
    return f"_{tag}" if tag else ""


def _sample_inputs_from_batch(sample: dict, device: str, physics: bool = False) -> tuple:
    inputs = (
        sample["image"].unsqueeze(0).to(device),
        sample["image_stats"].unsqueeze(0).to(device)
        if "image_stats" in sample
        else None,
        sample["spectrum"].unsqueeze(0).to(device),
        sample["abundance"].unsqueeze(0).to(device),
        sample["spectral_prior"].unsqueeze(0).to(device)
        if "spectral_prior" in sample
        else None,
        sample["context"].unsqueeze(0).to(device)
        if "context" in sample
        else None,
    )
    if physics:
        inputs += (False, sample["spectral_phys_cues"].unsqueeze(0).to(device))
    return inputs


def _collect_prior_prob(loader) -> np.ndarray:
    rows = []
    for batch in loader:
        prior = batch.get("spectral_prior")
        if prior is None:
            return np.zeros((0, 0), dtype=np.float32)
        rows.append(prior.numpy())
    return np.concatenate(rows, axis=0) if rows else np.zeros((0, 0), dtype=np.float32)


def _fuse_deep_and_prior(deep_prob: np.ndarray, prior_prob: np.ndarray, alpha: float) -> np.ndarray:
    if prior_prob.size == 0 or prior_prob.shape != deep_prob.shape:
        return deep_prob
    return calibrated_probability(deep_prob, prior_prob, alpha)


def _select_prior_fusion_alpha(cfg, val_metrics: dict, val_prior: np.ndarray) -> float:
    if not bool(cfg.get("calibration", {}).get("prior_probability_fusion", False)):
        return 1.0
    y_true = val_metrics["_y_true"]
    deep_prob = val_metrics["_y_prob"]
    if val_prior.size == 0 or val_prior.shape != deep_prob.shape:
        return 1.0
    grid = list(cfg.calibration.get("alpha_grid", [1.0]))
    best_alpha = 1.0
    best_key = (-1.0, -1.0, -1.0)
    for alpha in grid:
        fused = _fuse_deep_and_prior(deep_prob, val_prior, float(alpha))
        m = _metrics_from_prob(y_true, fused, int(cfg.data.num_classes))
        key = (m["macro_f1"], m["accuracy"], -abs(float(alpha) - 0.5))
        if key > best_key:
            best_key = key
            best_alpha = float(alpha)
    return best_alpha


def _build_checkpoint_selection_fn(cfg, val_prior: np.ndarray):
    metric = str(cfg.train.get("checkpoint_metric", "deep_macro_f1")).lower()
    if metric in ("deep_macro_f1", "macro_f1", "deep_f1"):
        return None
    if metric not in ("fused_macro_f1", "fused_f1"):
        raise ValueError(f"unknown train.checkpoint_metric: {metric}")

    def select_with_fused_prob(val_metrics: dict) -> dict:
        alpha = _select_prior_fusion_alpha(cfg, val_metrics, val_prior)
        fused = _fuse_deep_and_prior(val_metrics["_y_prob"], val_prior, alpha)
        return _metrics_from_prob(
            val_metrics["_y_true"], fused, int(cfg.data.num_classes)
        )

    return select_with_fused_prob


def _write_single_seed_predictions(
    cfg,
    test_ds,
    test_deep_metrics: dict,
    test_prob: np.ndarray,
    test_prior: np.ndarray,
    seed: int,
    alpha: float,
) -> None:
    pred_df = test_ds.df.copy()
    pred_df["y_true"] = test_deep_metrics["_y_true"]
    pred_df["y_pred"] = np.asarray(test_prob).argmax(axis=1)
    pred_df["correct"] = pred_df["y_true"].eq(pred_df["y_pred"])
    pred_df["prior_alpha"] = alpha
    classes = list(cfg.data.classes)
    for idx, cls in enumerate(classes):
        pred_df[f"deep_prob_{cls}"] = test_deep_metrics["_y_prob"][:, idx]
        pred_df[f"prob_{cls}"] = test_prob[:, idx]
        if test_prior.size and test_prior.shape == test_prob.shape:
            pred_df[f"prior_prob_{cls}"] = test_prior[:, idx]
    suffix = _tag_suffix(cfg)
    out = Path(ensure_dir(cfg.output.tables)) / f"main_predictions_seed{seed}{suffix}.csv"
    pred_df.to_csv(out, index=False)
    if not suffix:
        stable_out = (
            Path(ensure_dir(cfg.output.tables))
            / f"main_predictions_seed{seed}_single.csv"
        )
        pred_df.to_csv(stable_out, index=False)
    logger.info("Saved test prediction details -> %s", out)


def _write_validation_predictions(
    cfg,
    val_ds,
    val_metrics: dict,
    val_prior: np.ndarray,
    seed: int,
    alpha: float,
) -> None:
    val_prob = _fuse_deep_and_prior(val_metrics["_y_prob"], val_prior, alpha)
    frame = val_ds.df.copy()
    frame["y_true"] = val_metrics["_y_true"]
    frame["y_pred"] = val_prob.argmax(axis=1)
    frame["correct"] = frame.y_true.eq(frame.y_pred)
    frame["prior_alpha"] = alpha
    for idx, cls in enumerate(list(cfg.data.classes)):
        frame[f"deep_prob_{cls}"] = val_metrics["_y_prob"][:, idx]
        frame[f"prob_{cls}"] = val_prob[:, idx]
        if val_prior.size and val_prior.shape == val_prob.shape:
            frame[f"prior_prob_{cls}"] = val_prior[:, idx]
    out = Path(ensure_dir(cfg.output.tables)) / (
        f"validation_predictions_seed{seed}{_tag_suffix(cfg)}.csv"
    )
    frame.to_csv(out, index=False)
    logger.info("Saved validation prediction details -> %s", out)


def _write_ensemble_predictions(cfg, test_df, y_true, y_prob, seed: int, ensemble_folds: int) -> None:
    pred_df = test_df.copy()
    pred_df["y_true"] = y_true
    pred_df["y_pred"] = np.asarray(y_prob).argmax(axis=1)
    pred_df["correct"] = pred_df["y_true"].eq(pred_df["y_pred"])
    pred_df["ensemble_folds"] = ensemble_folds
    for idx, cls in enumerate(list(cfg.data.classes)):
        pred_df[f"prob_{cls}"] = y_prob[:, idx]
    out = Path(ensure_dir(cfg.output.tables)) / (
        f"main_predictions_seed{seed}_ensemble{ensemble_folds}.csv"
    )
    pred_df.to_csv(out, index=False)
    logger.info("Saved ensemble prediction details -> %s", out)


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
        spectral_prior_dim=pipeline.spectral_prior_dim,
        pipeline=pipeline,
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
    val_prior = _collect_prior_prob(val_loader)
    trainer.fit(
        train_loader,
        val_loader,
        selection_metrics_fn=_build_checkpoint_selection_fn(cfg, val_prior),
    )
    val_metrics = evaluate(model, val_loader, device, int(cfg.data.num_classes))
    test_deep_metrics = evaluate(model, test_loader, device, int(cfg.data.num_classes))
    alpha = _select_prior_fusion_alpha(cfg, val_metrics, val_prior)
    test_prior = _collect_prior_prob(test_loader)
    test_prob = _fuse_deep_and_prior(test_deep_metrics["_y_prob"], test_prior, alpha)
    test_metrics = _metrics_from_prob(
        test_deep_metrics["_y_true"], test_prob, int(cfg.data.num_classes)
    )

    logger.info(
        "seed %d TEST | acc %.4f | f1 %.4f | auc %.4f | prior_alpha %.2f",
        seed,
        test_metrics["accuracy"],
        test_metrics["macro_f1"],
        test_metrics["auc"],
        alpha,
    )

    _write_single_seed_predictions(
        cfg,
        test_ds,
        test_deep_metrics,
        test_prob,
        test_prior,
        seed,
        alpha,
    )
    _write_validation_predictions(cfg, val_ds, val_metrics, val_prior, seed, alpha)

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
            sample_inputs = _sample_inputs_from_batch(sample, device, model.fusion_name == "physics_gated_cross_attention")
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
                generate_visualizations(cfg, model, pipeline, splits["test"], device, seed, prior_alpha=alpha)
            except Exception as exc:
                logger.warning("Visualization failed (continuing): %s", exc)

    if save_checkpoints:
        ckpt_dir = ensure_dir(cfg.output.checkpoints)
        cache_dir = ensure_dir(cfg.output.cache)
        suffix = _tag_suffix(cfg)
        extra = {
            "num_bands": pipeline.spectrum_dim,
            "abundance_dim": pipeline.abundance_dim,
            "spectral_prior_dim": pipeline.spectral_prior_dim,
            "context_dim": 5 if bool(cfg.model.get("use_context", False)) else 0,
            "num_classes": int(cfg.data.num_classes),
            "fusion": cfg.model.fusion,
            "seed": seed,
            "prior_alpha": alpha,
            "artifact_tag": _artifact_tag(cfg),
            "config": to_plain_dict(cfg),
        }
        trainer.save_checkpoint(
            Path(ckpt_dir) / f"best_macro_f1_seed{seed}{suffix}.pth", extra=extra
        )
        trainer.save_checkpoint(
            Path(ckpt_dir) / f"last_seed{seed}{suffix}.pth", extra=extra
        )
        pipeline.save(Path(cache_dir) / f"pipeline_seed{seed}{suffix}.joblib")
        for name, part in splits.items():
            part.to_csv(
                Path(cache_dir) / f"split_{name}_seed{seed}{suffix}.csv", index=False
            )
        logger.info("Saved seed-specific checkpoint, pipeline, and splits.")
    else:
        logger.info("save_checkpoints=false -> not persisting checkpoint/pipeline/splits.")

    return {k: test_metrics[k] for k in METRIC_KEYS}


def _metrics_from_prob(y_true: np.ndarray, y_prob: np.ndarray, num_classes: int) -> dict:
    y_pred = np.asarray(y_prob).argmax(axis=1)
    metrics = compute_metrics(y_true, y_pred, y_prob, num_classes=num_classes)
    metrics["_y_true"] = y_true
    metrics["_y_pred"] = y_pred
    metrics["_y_prob"] = y_prob
    return metrics


def run_seed_ensemble(
    cfg,
    df,
    seed,
    device,
    ensemble_folds: int,
    save_artifacts: bool,
    save_checkpoints: bool,
    visualize: bool,
    only_fold: int | None = None,
):
    """Train an inner train+val K-fold ensemble and evaluate on held-out test."""
    set_seed(seed)
    splits = make_splits(cfg, df, seed)
    trainval_df = pd.concat([splits["train"], splits["val"]], ignore_index=True)
    test_df = splits["test"].reset_index(drop=True)
    y_test = test_df["label_id"].to_numpy()
    labels = trainval_df["label_id"].to_numpy()

    skf = StratifiedKFold(n_splits=ensemble_folds, shuffle=True, random_state=seed)
    fold_probs = []
    last_model = None
    last_pipeline = None
    last_test_ds = None

    for fold, (train_idx, val_idx) in enumerate(skf.split(trainval_df, labels)):
        if only_fold is not None and fold != only_fold:
            continue
        fold_seed = seed + fold
        set_seed(fold_seed)
        fold_train = trainval_df.iloc[train_idx].reset_index(drop=True)
        fold_val = trainval_df.iloc[val_idx].reset_index(drop=True)
        pipeline = fit_pipeline(cfg, fold_train)

        img_aug, spec_aug = build_augmenters(cfg)
        train_ds = build_dataset(
            cfg,
            fold_train,
            pipeline,
            train=True,
            image_augmenter=img_aug,
            spectrum_augmenter=spec_aug,
        )
        val_ds = build_dataset(cfg, fold_val, pipeline, train=False)
        test_ds = build_dataset(cfg, test_df, pipeline, train=False)

        train_loader = build_loader(train_ds, cfg, shuffle=True, seed=fold_seed)
        val_loader = build_loader(val_ds, cfg, shuffle=False, seed=fold_seed)
        test_loader = build_loader(test_ds, cfg, shuffle=False, seed=fold_seed)

        model = build_model(
            cfg,
            num_bands=pipeline.spectrum_dim,
            abundance_dim=pipeline.abundance_dim,
            spectral_prior_dim=pipeline.spectral_prior_dim,
        )
        logger.info(
            "seed %d fold %d/%d | train=%d val=%d test=%d | bands=%d abundance=%d prior=%d",
            seed,
            fold + 1,
            ensemble_folds,
            len(train_ds),
            len(val_ds),
            len(test_ds),
            pipeline.spectrum_dim,
            pipeline.abundance_dim,
            pipeline.spectral_prior_dim,
        )

        trainer = Trainer(model, cfg, device)
        val_prior = _collect_prior_prob(val_loader)
        trainer.fit(
            train_loader,
            val_loader,
            selection_metrics_fn=_build_checkpoint_selection_fn(cfg, val_prior),
        )
        fold_metrics = evaluate(model, test_loader, device, int(cfg.data.num_classes))
        val_metrics = evaluate(model, val_loader, device, int(cfg.data.num_classes))
        alpha = _select_prior_fusion_alpha(cfg, val_metrics, val_prior)
        fold_prob = _fuse_deep_and_prior(
            fold_metrics["_y_prob"], _collect_prior_prob(test_loader), alpha
        )
        fold_probs.append(fold_prob)
        logger.info(
            "seed %d fold %d TEST | acc %.4f | f1 %.4f | auc %.4f | prior_alpha %.2f",
            seed,
            fold + 1,
            _metrics_from_prob(
                fold_metrics["_y_true"], fold_prob, int(cfg.data.num_classes)
            )["accuracy"],
            _metrics_from_prob(
                fold_metrics["_y_true"], fold_prob, int(cfg.data.num_classes)
            )["macro_f1"],
            _metrics_from_prob(
                fold_metrics["_y_true"], fold_prob, int(cfg.data.num_classes)
            )["auc"],
            alpha,
        )

        if save_checkpoints:
            ckpt_dir = ensure_dir(cfg.output.checkpoints)
            cache_dir = ensure_dir(cfg.output.cache)
            trainer.save_checkpoint(
                Path(ckpt_dir) / f"best_macro_f1_seed{seed}_fold{fold}.pth",
                extra={
                    "num_bands": pipeline.spectrum_dim,
                    "abundance_dim": pipeline.abundance_dim,
                    "spectral_prior_dim": pipeline.spectral_prior_dim,
                    "context_dim": 5 if bool(cfg.model.get("use_context", False)) else 0,
                    "num_classes": int(cfg.data.num_classes),
                    "fusion": cfg.model.fusion,
                    "seed": seed,
                    "fold": fold,
                    "config": to_plain_dict(cfg),
                },
            )
            pipeline.save(Path(cache_dir) / f"pipeline_seed{seed}_fold{fold}.joblib")
            fold_train.to_csv(
                Path(cache_dir) / f"split_train_seed{seed}_fold{fold}.csv", index=False
            )
            fold_val.to_csv(
                Path(cache_dir) / f"split_val_seed{seed}_fold{fold}.csv", index=False
            )
            test_df.to_csv(
                Path(cache_dir) / f"split_test_seed{seed}_fold{fold}.csv", index=False
            )

        last_model = model
        last_pipeline = pipeline
        last_test_ds = test_ds

    y_prob = np.mean(np.stack(fold_probs, axis=0), axis=0)
    test_metrics = _metrics_from_prob(y_test, y_prob, int(cfg.data.num_classes))
    logger.info(
        "seed %d ENSEMBLE TEST | acc %.4f | f1 %.4f | auc %.4f",
        seed,
        test_metrics["accuracy"],
        test_metrics["macro_f1"],
        test_metrics["auc"],
    )

    _write_ensemble_predictions(cfg, test_df, y_test, y_prob, seed, ensemble_folds)

    if save_artifacts:
        fig_path = (
            Path(resolve_path(cfg.output.figures))
            / "confusion_matrix"
            / "main_confusion_matrix.png"
        )
        plot_confusion_matrix(
            np.asarray(test_metrics["confusion_matrix"]),
            list(cfg.data.classes),
            fig_path,
            title=f"FOV-SUFMNet ensemble (seed {seed})",
            dpi=int(cfg.visualization.save_dpi),
        )
        logger.info("Saved confusion matrix -> %s", fig_path)

        try:
            assert last_model is not None and last_test_ds is not None
            sample = last_test_ds[0]
            sample_inputs = _sample_inputs_from_batch(sample, device)
            eff = profile_model(last_model, sample_inputs, device)
            eff_row = {
                "model": f"{cfg.model.name}_ensemble{ensemble_folds}",
                "params": eff["params"] * ensemble_folds,
                "flops": eff["flops"] * ensemble_folds
                if eff["flops"] is not None
                else None,
                "latency_ms": eff["latency_ms"] * ensemble_folds
                if eff["latency_ms"] is not None
                else None,
            }
            pd.DataFrame([eff_row]).to_csv(
                Path(ensure_dir(cfg.output.tables)) / "efficiency.csv", index=False
            )
        except Exception as exc:
            logger.warning("Profiling failed (continuing): %s", exc)

        if visualize and last_model is not None and last_pipeline is not None:
            try:
                generate_visualizations(cfg, last_model, last_pipeline, test_df, device, seed)
            except Exception as exc:
                logger.warning("Visualization failed (continuing): %s", exc)

    return {k: test_metrics[k] for k in METRIC_KEYS}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--num-seeds", type=int, default=None)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Run one explicit split/training seed (useful for controlled diagnostics).",
    )
    parser.add_argument(
        "--ensemble-folds",
        type=int,
        default=None,
        help="Inner train+val ensemble folds; use 1 for the single-model path.",
    )
    parser.add_argument(
        "--ensemble-fold-index",
        type=int,
        default=None,
        help="Train only this zero-based fold (resume/repair use; requires ensemble-folds > 1).",
    )
    parser.add_argument(
        "--contrastive-weight",
        type=float,
        default=None,
        help="Override train.supervised_contrastive_weight for this run.",
    )
    parser.add_argument(
        "--cross-modal-contrastive-weight",
        type=float,
        default=None,
        help="Override train.cross_modal_contrastive_weight for this run.",
    )
    parser.add_argument(
        "--image-encoder",
        default=None,
        help="Override model.image_encoder for a controlled backbone experiment.",
    )
    parser.add_argument(
        "--image-pretrained-path",
        default=None,
        help="Local torchvision-compatible state_dict used by a pretrained image encoder.",
    )
    parser.add_argument(
        "--image-freeze-stem",
        action="store_true",
        help="Freeze the pretrained image stem and first residual stage.",
    )
    parser.add_argument(
        "--mixstyle",
        action="store_true",
        help="Enable training-only image feature MixStyle domain generalization.",
    )
    parser.add_argument(
        "--resize-to",
        type=int,
        default=None,
        help="Override the square ROI resize used for this run.",
    )
    parser.add_argument(
        "--multi-scale-sizes",
        type=int,
        nargs="+",
        default=None,
        help="Enable coherent nested FOV channels with the listed ROI sizes.",
    )
    parser.add_argument(
        "--local-contrast-sigmas",
        type=float,
        nargs="+",
        default=None,
        help="Enable per-sample infrared local-contrast channels at these Gaussian sigmas.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Override train.lr for a controlled optimization experiment.",
    )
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
    parser.add_argument(
        "--artifact-tag",
        default=None,
        help="Suffix all prediction/checkpoint/cache/result artifacts for this variant.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.artifact_tag is not None:
        cfg.output.artifact_tag = str(args.artifact_tag)
    _artifact_tag(cfg)
    if args.contrastive_weight is not None:
        cfg.train.supervised_contrastive_weight = float(args.contrastive_weight)
    if args.cross_modal_contrastive_weight is not None:
        cfg.train.cross_modal_contrastive_weight = float(
            args.cross_modal_contrastive_weight
        )
    if args.image_encoder is not None:
        cfg.model.image_encoder = str(args.image_encoder)
    if args.image_pretrained_path is not None:
        cfg.model.image_pretrained_path = str(args.image_pretrained_path)
    if args.image_freeze_stem:
        cfg.model.image_freeze_stem = True
    if args.mixstyle:
        cfg.model.mixstyle_enabled = True
    if args.resize_to is not None:
        cfg.image.resize_to = int(args.resize_to)
    if args.multi_scale_sizes is not None:
        cfg.image.multi_scale_enabled = True
        cfg.image.multi_scale_sizes = [int(v) for v in args.multi_scale_sizes]
    if args.local_contrast_sigmas is not None:
        cfg.image.local_contrast_enabled = True
        cfg.image.local_contrast_sigmas = [float(v) for v in args.local_contrast_sigmas]
    if args.lr is not None:
        cfg.train.lr = float(args.lr)
    save_checkpoints = bool(args.save_checkpoints or cfg.output.get("save_checkpoints", False))
    visualize = (not args.no_visualize) and bool(
        cfg.visualization.get("run_during_train", True)
    )
    device = _select_device(cfg)
    logger.info("Device: %s", device)

    df = load_metadata(cfg)
    base = int(cfg.project.seed)
    num_seeds = args.num_seeds if args.num_seeds is not None else int(cfg.split.num_seeds)
    seeds = [int(args.seed)] if args.seed is not None else [base + i for i in range(num_seeds)]
    ensemble_folds = (
        args.ensemble_folds
        if args.ensemble_folds is not None
        else int(cfg.train.get("ensemble_folds", 1))
    )
    if args.ensemble_fold_index is not None and not (
        0 <= int(args.ensemble_fold_index) < ensemble_folds
    ):
        raise ValueError("ensemble-fold-index must be in [0, ensemble_folds)")

    rows = []
    progress = Progress(len(seeds), title="主模型训练")
    for i, seed in enumerate(seeds):
        progress.step(desc=f"seed={seed}")
        if ensemble_folds > 1:
            metrics = run_seed_ensemble(
                cfg,
                df,
                seed,
                device,
                ensemble_folds=ensemble_folds,
                save_artifacts=(i == 0),
                save_checkpoints=save_checkpoints,
                visualize=visualize,
                only_fold=args.ensemble_fold_index,
            )
        else:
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
    tag = _artifact_tag(cfg)
    out_path = Path(tables_dir) / (f"main_results_{tag}.csv" if tag else "main_results.csv")
    results_out.to_csv(out_path, index=False)
    variant = "single" if ensemble_folds <= 1 else f"ensemble{ensemble_folds}"
    variant_path = Path(tables_dir) / (
        f"main_results_{tag}_{variant}.csv" if tag else f"main_results_{variant}.csv"
    )
    results_out.to_csv(variant_path, index=False)
    logger.info("Wrote %s", out_path)
    for k in METRIC_KEYS:
        logger.info("%-10s %s", k, summary[k])


def _select_device(cfg) -> str:
    from src.utils.paths import select_device

    return select_device(cfg.project.device)


if __name__ == "__main__":
    main()
