"""Compose the fixed, sample-wise Style-CrossFit probability ensemble.

The three probability streams are:
  1. standard FOV-SUFMNet;
  2. the same architecture trained with MixStyle;
  3. validation-only calibrated cross-fit experts.

Every class probability is the arithmetic mean of the three streams. No
target-batch statistic, class prior/quota, metadata feature, or adaptive model
selection is permitted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.train.metrics import compute_metrics, plot_confusion_matrix  # noqa: E402
from src.utils.paths import ensure_dir  # noqa: E402


METRICS = ["accuracy", "precision", "recall", "macro_f1", "auc"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_stream(path: Path, classes: list[str], prefix: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = ["sample_id", "y_true", *[f"prob_{name}" for name in classes]]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    if frame.sample_id.duplicated().any():
        raise ValueError(f"{path} contains duplicate sample_id rows")
    keep = frame[required].copy()
    return keep.rename(
        columns={
            **{f"prob_{name}": f"{prefix}_prob_{name}" for name in classes},
            "y_true": f"{prefix}_y_true",
        }
    )


def _compose_configured(seed: int, table_dir: Path, classes: list[str], cfg):
    style_cfg = cfg.style_crossfit
    paths = {
        "standard": table_dir
        / f"main_predictions_seed{seed}_{style_cfg.standard_tag}.csv",
        "mixstyle": table_dir
        / f"main_predictions_seed{seed}_{style_cfg.mixstyle_tag}.csv",
        "crossfit": table_dir / f"samplewise_ensemble_predictions_seed{seed}.csv",
    }
    streams = [_load_stream(path, classes, name) for name, path in paths.items()]
    merged = streams[0]
    for stream in streams[1:]:
        merged = merged.merge(stream, on="sample_id", how="inner", validate="one_to_one")
    expected = len(streams[0])
    if len(merged) != expected:
        raise RuntimeError(f"seed {seed}: stream sample sets differ ({len(merged)} != {expected})")

    truth_columns = [f"{name}_y_true" for name in paths]
    truth = merged[truth_columns[0]].to_numpy(dtype=int)
    for column in truth_columns[1:]:
        if not np.array_equal(truth, merged[column].to_numpy(dtype=int)):
            raise RuntimeError(f"seed {seed}: labels differ between probability streams")

    probabilities = []
    for name in paths:
        probabilities.append(
            merged[[f"{name}_prob_{cls}" for cls in classes]].to_numpy(dtype=np.float64)
        )
    stacked = np.stack(probabilities, axis=0)
    weights = np.asarray(
        [float(style_cfg.stream_weights[name]) for name in paths], dtype=np.float64
    )
    if np.any(weights < 0) or not np.isfinite(weights).all() or weights.sum() <= 0:
        raise ValueError("style_crossfit.stream_weights must be finite and non-negative")
    weights /= weights.sum()
    ensemble_prob = np.average(stacked, axis=0, weights=weights)
    ensemble_prob /= ensemble_prob.sum(axis=1, keepdims=True)
    prediction = ensemble_prob.argmax(axis=1)
    metrics = compute_metrics(truth, prediction, ensemble_prob, len(classes))

    output = pd.DataFrame({"sample_id": merged.sample_id, "y_true": truth, "y_pred": prediction})
    output["correct"] = output.y_true.eq(output.y_pred)
    for class_idx, class_name in enumerate(classes):
        output[f"prob_{class_name}"] = ensemble_prob[:, class_idx]
        for stream_idx, stream_name in enumerate(paths):
            output[f"{stream_name}_prob_{class_name}"] = stacked[
                stream_idx, :, class_idx
            ]
    output["fusion_rule"] = "fixed_weighted_mean"
    output["inference_scope"] = "sample_only"

    # The row-wise arithmetic mean must be exactly invariant to chunks/order.
    permutation = np.random.default_rng(20260716 + seed).permutation(len(output))
    permuted = stacked[:, permutation]
    chunked_parts = []
    for start in range(0, len(output), 7):
        part = np.average(
            permuted[:, start : start + 7], axis=0, weights=weights
        )
        part /= part.sum(axis=1, keepdims=True)
        chunked_parts.append(part)
    chunked = np.concatenate(chunked_parts, axis=0)
    restored = np.empty_like(chunked)
    restored[permutation] = chunked
    max_error = float(np.max(np.abs(restored - ensemble_prob)))
    if max_error > 1e-12:
        raise AssertionError(f"seed {seed}: batch/order invariance failed ({max_error:.3e})")

    manifest = {
        "seed": seed,
        "streams": {
            name: {"path": str(path), "sha256": _sha256(path)}
            for name, path in paths.items()
        },
        "stream_weights": {name: float(weights[idx]) for idx, name in enumerate(paths)},
        "fusion_rule": "fixed row-wise weighted probability mean",
        "inference_scope": "current sample only",
        "crossfit_folds": int(style_cfg.crossfit_folds),
        "uses_target_batch_statistics": False,
        "uses_class_ratio_prior": False,
        "uses_metadata_features": False,
        "batch_order_max_abs_error": max_error,
    }
    return output, metrics, manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    cfg = load_config(args.config)
    classes = list(cfg.data.classes)
    table_dir = Path(ensure_dir(cfg.output.tables))
    figure_dir = Path(ensure_dir(Path(cfg.output.figures) / "confusion_matrix"))
    rows, manifests = [], []
    aggregate_truth, aggregate_prediction = [], []

    for seed in args.seeds:
        output, metrics, manifest = _compose_configured(
            seed, table_dir, classes, cfg
        )
        output.to_csv(table_dir / f"style_crossfit_predictions_seed{seed}.csv", index=False)
        plot_confusion_matrix(
            np.asarray(metrics["confusion_matrix"]),
            classes,
            figure_dir / f"style_crossfit_confusion_matrix_seed{seed}.png",
            title=f"Style-CrossFit FOV-SUFMNet (seed {seed})",
            dpi=int(cfg.visualization.save_dpi),
        )
        rows.append(
            {
                **{key: metrics[key] for key in METRICS},
                "seed": seed,
                "model": "Style-CrossFit FOV-SUFMNet",
                "num_models": 2 + int(cfg.style_crossfit.crossfit_folds),
                "inference_scope": "sample_only",
            }
        )
        aggregate_truth.append(output["y_true"].to_numpy(dtype=int))
        aggregate_prediction.append(output["y_pred"].to_numpy(dtype=int))
        manifests.append(manifest)

    results = pd.DataFrame(rows)
    summary = {
        "seed": "mean+/-std",
        "model": "Style-CrossFit FOV-SUFMNet",
        "num_models": 2 + int(cfg.style_crossfit.crossfit_folds),
        "inference_scope": "sample_only",
    }
    for key in METRICS:
        summary[key] = f"{results[key].mean():.4f}+/-{results[key].std():.4f}"
    final = pd.concat([results, pd.DataFrame([summary])], ignore_index=True)
    final.to_csv(table_dir / "style_crossfit_results.csv", index=False)
    (table_dir / "style_crossfit_manifest.json").write_text(
        json.dumps(manifests, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    aggregate_metrics = compute_metrics(
        np.concatenate(aggregate_truth),
        np.concatenate(aggregate_prediction),
        np.concatenate(
            [
                pd.read_csv(table_dir / f"style_crossfit_predictions_seed{seed}.csv")[
                    [f"prob_{name}" for name in classes]
                ].to_numpy()
                for seed in args.seeds
            ]
        ),
        len(classes),
    )
    plot_confusion_matrix(
        np.asarray(aggregate_metrics["confusion_matrix"]),
        classes,
        figure_dir / "main_confusion_matrix.png",
        title="Style-CrossFit FOV-SUFMNet (all seeds)",
        dpi=int(cfg.visualization.save_dpi),
    )
    print(final.to_string(index=False))


if __name__ == "__main__":
    main()
