"""Checkpoint-level evaluation of Style-CrossFit FOV-SUFMNet."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate_samplewise_ensemble import (  # noqa: E402
    _apply_calibrator,
    _fit_oof_calibrator,
    _load_expert,
    _samplewise_weights,
)
from src.config import deep_update, load_config  # noqa: E402
from src.features.pipeline import PreprocessPipeline  # noqa: E402
from src.models.build import build_model  # noqa: E402
from src.train.datamodule import build_dataset, build_loader  # noqa: E402
from src.train.metrics import compute_metrics  # noqa: E402
from src.train.trainer import evaluate  # noqa: E402
from src.utils.paths import ensure_dir, resolve_path, select_device  # noqa: E402


METRICS = ["accuracy", "precision", "recall", "macro_f1", "auc"]


def _prior_probability(loader) -> np.ndarray:
    rows = []
    for batch in loader:
        prior = batch.get("spectral_prior")
        if prior is None:
            return np.zeros((0, 0), dtype=np.float32)
        rows.append(prior.numpy())
    return np.concatenate(rows, axis=0)


def _fuse(deep: np.ndarray, prior: np.ndarray, alpha: float) -> np.ndarray:
    if prior.size == 0 or prior.shape != deep.shape:
        return deep
    probability = alpha * deep + (1.0 - alpha) * prior
    return probability / probability.sum(axis=1, keepdims=True)


def _tagged_stream(base_cfg, seed: int, tag: str, device: str):
    checkpoint_path = Path(resolve_path(base_cfg.output.checkpoints)) / (
        f"best_macro_f1_seed{seed}_{tag}.pth"
    )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = deep_update(base_cfg, checkpoint["config"])
    cache = Path(resolve_path(cfg.output.cache))
    pipeline = PreprocessPipeline.load(cache / f"pipeline_seed{seed}_{tag}.joblib")
    if getattr(pipeline, "spectral_prior_", None) is not None:
        pipeline.spectral_prior_.n_jobs = 1
    test_df = pd.read_csv(cache / f"split_test_seed{seed}_{tag}.csv")
    dataset = build_dataset(cfg, test_df, pipeline, train=False)
    loader = build_loader(dataset, cfg, shuffle=False, seed=seed)
    model = build_model(
        cfg,
        num_bands=int(checkpoint["num_bands"]),
        abundance_dim=int(checkpoint["abundance_dim"]),
        spectral_prior_dim=int(checkpoint.get("spectral_prior_dim", 0)),
    )
    state = {
        key: value
        for key, value in checkpoint["model_state"].items()
        if not key.endswith(".total_ops")
        and not key.endswith(".total_params")
        and key not in ("total_ops", "total_params")
    }
    model.load_state_dict(state)
    model.to(device)
    deep_metrics = evaluate(model, loader, device, int(cfg.data.num_classes))
    prior = _prior_probability(loader)
    probability = _fuse(
        deep_metrics["_y_prob"], prior, float(checkpoint.get("prior_alpha", 1.0))
    )
    return test_df.reset_index(drop=True), deep_metrics["_y_true"], probability, model


def _crossfit_stream(base_cfg, seed: int, device: str, expected_folds: int):
    checkpoint_dir = Path(resolve_path(base_cfg.output.checkpoints))
    checkpoints = [
        checkpoint_dir / f"best_macro_f1_seed{seed}_fold{fold}.pth"
        for fold in range(expected_folds)
    ]
    missing = [str(path) for path in checkpoints if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"seed {seed}: missing frozen cross-fit checkpoints: {missing}"
        )
    test_probabilities, oof_probabilities, oof_labels, nlls = [], [], [], []
    test_df, y_test = None, None
    num_classes = int(base_cfg.data.num_classes)
    models = []
    for checkpoint_path in checkpoints:
        cfg, fold_test_df, val_metrics, test_metrics = _load_expert(
            checkpoint_path, base_cfg, device
        )
        num_classes = int(cfg.data.num_classes)
        test_probabilities.append(test_metrics["_y_prob"])
        oof_probabilities.append(val_metrics["_y_prob"])
        oof_labels.append(val_metrics["_y_true"])
        nlls.append(
            log_loss(
                val_metrics["_y_true"],
                val_metrics["_y_prob"],
                labels=np.arange(num_classes),
            )
        )
        if y_test is None:
            y_test = test_metrics["_y_true"]
            test_df = fold_test_df.reset_index(drop=True)
        elif not np.array_equal(y_test, test_metrics["_y_true"]):
            raise RuntimeError(f"seed {seed}: cross-fit test order differs")

    expert_probability = np.stack(test_probabilities, axis=0)
    weights = _samplewise_weights(expert_probability, np.asarray(nlls))
    raw = (expert_probability * weights[..., None]).sum(axis=0)
    raw /= weights.sum(axis=0)[:, None]
    calibrator = _fit_oof_calibrator(
        np.concatenate(oof_probabilities), np.concatenate(oof_labels)
    )
    probability = _apply_calibrator(calibrator, raw, num_classes)
    return test_df, y_test, probability, len(checkpoints)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--reference-tolerance", type=float, default=2e-6)
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    style_cfg = base_cfg.style_crossfit
    device = select_device(base_cfg.project.device)
    tables = Path(ensure_dir(base_cfg.output.tables))
    classes = list(base_cfg.data.classes)
    rows = []

    for seed in args.seeds:
        standard_df, standard_y, standard_prob, standard_model = _tagged_stream(
            base_cfg, seed, str(style_cfg.standard_tag), device
        )
        mix_df, mix_y, mix_prob, mix_model = _tagged_stream(
            base_cfg, seed, str(style_cfg.mixstyle_tag), device
        )
        cross_df, cross_y, cross_prob, fold_count = _crossfit_stream(
            base_cfg, seed, device, int(style_cfg.crossfit_folds)
        )
        ids = standard_df.sample_id.astype(str).to_numpy()
        if not (
            np.array_equal(ids, mix_df.sample_id.astype(str).to_numpy())
            and np.array_equal(ids, cross_df.sample_id.astype(str).to_numpy())
            and np.array_equal(standard_y, mix_y)
            and np.array_equal(standard_y, cross_y)
        ):
            raise RuntimeError(f"seed {seed}: stream sample order/labels differ")

        stream_names = ["standard", "mixstyle", "crossfit"]
        weights = np.asarray(
            [float(style_cfg.stream_weights[name]) for name in stream_names],
            dtype=np.float64,
        )
        if np.any(weights < 0) or not np.isfinite(weights).all() or weights.sum() <= 0:
            raise ValueError("style_crossfit.stream_weights must be finite and non-negative")
        weights /= weights.sum()
        probability = np.average(
            np.stack([standard_prob, mix_prob, cross_prob]), axis=0, weights=weights
        )
        probability /= probability.sum(axis=1, keepdims=True)
        prediction = probability.argmax(axis=1)
        metrics = compute_metrics(standard_y, prediction, probability, len(classes))

        reference_path = tables / f"style_crossfit_predictions_seed{seed}.csv"
        reference = pd.read_csv(reference_path)
        reference_prob = reference[[f"prob_{name}" for name in classes]].to_numpy()
        max_error = float(np.max(np.abs(reference_prob - probability)))
        if max_error > args.reference_tolerance:
            raise AssertionError(
                f"seed {seed}: checkpoint probability mismatch {max_error:.3e} "
                f"> {args.reference_tolerance:.3e}"
            )

        output = pd.DataFrame(
            {"sample_id": ids, "y_true": standard_y, "y_pred": prediction}
        )
        output["correct"] = output.y_true.eq(output.y_pred)
        for idx, name in enumerate(classes):
            output[f"prob_{name}"] = probability[:, idx]
        output["checkpoint_reference_max_abs_error"] = max_error
        output.to_csv(
            tables / f"style_crossfit_checkpoint_predictions_seed{seed}.csv",
            index=False,
        )
        parameter_count = sum(p.numel() for p in standard_model.parameters())
        parameter_count += sum(p.numel() for p in mix_model.parameters())
        parameter_count += fold_count * sum(p.numel() for p in standard_model.parameters())
        rows.append(
            {
                **{key: metrics[key] for key in METRICS},
                "seed": seed,
                "model": "Style-CrossFit FOV-SUFMNet",
                "num_models": 2 + fold_count,
                "total_params": parameter_count,
                "reference_max_abs_error": max_error,
                "inference_scope": "sample_only",
            }
        )

    results = pd.DataFrame(rows)
    summary = {
        "seed": "mean+/-std",
        "model": "Style-CrossFit FOV-SUFMNet",
        "num_models": results.num_models.mean(),
        "total_params": results.total_params.mean(),
        "reference_max_abs_error": results.reference_max_abs_error.max(),
        "inference_scope": "sample_only",
    }
    for key in METRICS:
        summary[key] = f"{results[key].mean():.4f}+/-{results[key].std():.4f}"
    final = pd.concat([results, pd.DataFrame([summary])], ignore_index=True)
    final.to_csv(tables / "style_crossfit_checkpoint_results.csv", index=False)
    final.to_csv(tables / "main_results.csv", index=False)
    single_result = tables / f"main_results_{style_cfg.standard_tag}.csv"
    if single_result.exists():
        pd.read_csv(single_result).to_csv(
            tables / "main_results_single.csv", index=False
        )
    print(final.to_string(index=False))


if __name__ == "__main__":
    main()
