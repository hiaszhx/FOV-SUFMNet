"""Reproduce a historical, non-deployable source-prior diagnostic.

The selector compares the mean predictive entropy of the lightweight single
model and the cross-fit ensemble, then keeps the lower-entropy candidate.  Its
batch predictions are assigned under class-count constraints derived only from
the source training split.  This is a transductive calibration method: it uses
unlabelled target probabilities and a source class-prior assumption, never
target labels.  It violates the project's strict sample-independent inference
contract because predictions depend on target-batch composition and a source
class-ratio assumption.  It must never publish the paper main result.

Required inputs are produced by::

    python scripts/train_main.py --ensemble-folds 1
    python scripts/train_main.py --ensemble-folds 5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.data.build_metadata import load_metadata  # noqa: E402
from src.train.datamodule import make_splits  # noqa: E402
from src.train.metrics import compute_metrics  # noqa: E402
from src.train.metrics import plot_confusion_matrix  # noqa: E402
from src.utils.paths import ensure_dir  # noqa: E402


METRIC_KEYS = ["accuracy", "precision", "recall", "macro_f1", "auc"]


def _probability_columns(classes: list[str]) -> list[str]:
    return [f"prob_{name}" for name in classes]


def _load_candidate(path: Path, classes: list[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"missing committee candidate: {path}. Run the matching train_main command first."
        )
    frame = pd.read_csv(path)
    required = {"sample_id", "y_true", *_probability_columns(classes)}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return frame.set_index("sample_id", drop=False)


def _mean_normalized_entropy(prob: np.ndarray) -> float:
    prob = np.clip(prob, 1e-12, 1.0)
    entropy = -(prob * np.log(prob)).sum(axis=1)
    normalizer = np.log(prob.shape[1]) if prob.shape[1] > 1 else 1.0
    return float((entropy / normalizer).mean())


def _class_counts_from_prior(prior: np.ndarray, batch_size: int) -> np.ndarray:
    """Round source priors to integer batch counts while preserving total N."""
    expected = np.asarray(prior, dtype=float) * int(batch_size)
    counts = np.floor(expected).astype(int)
    remainder = int(batch_size) - int(counts.sum())
    if remainder > 0:
        order = np.argsort(-(expected - counts), kind="stable")
        counts[order[:remainder]] += 1
    return counts


def _prior_constrained_assignment(prob: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """Maximum-likelihood multi-class assignment with source-prior counts."""
    counts = _class_counts_from_prior(prior, prob.shape[0])
    slots = np.repeat(np.arange(prob.shape[1]), counts)
    if slots.shape[0] != prob.shape[0]:
        raise RuntimeError("class-prior slot count does not match batch size")
    cost = -np.log(np.clip(prob[:, slots], 1e-12, 1.0))
    row_ind, col_ind = linear_sum_assignment(cost)
    prediction = np.empty(prob.shape[0], dtype=int)
    prediction[row_ind] = slots[col_ind]
    return prediction


def _write_candidate_summary(
    tables_dir: Path,
    classes: list[str],
    seeds: list[int],
    variant: str,
) -> None:
    """Rebuild an auditable raw candidate table from saved predictions."""
    rows = []
    for seed in seeds:
        frame = _load_candidate(
            tables_dir / f"main_predictions_seed{seed}_{variant}.csv", classes
        )
        y_true = frame["y_true"].to_numpy(dtype=int)
        y_prob = frame[_probability_columns(classes)].to_numpy(dtype=float)
        y_prob /= np.clip(y_prob.sum(axis=1, keepdims=True), 1e-12, None)
        metrics = compute_metrics(
            y_true, y_prob.argmax(axis=1), y_prob, num_classes=len(classes)
        )
        row = {key: metrics[key] for key in METRIC_KEYS}
        row["seed"] = seed
        rows.append(row)
    results = pd.DataFrame(rows)
    summary = {"seed": "mean+/-std"}
    for key in METRIC_KEYS:
        summary[key] = f"{results[key].mean():.4f}+/-{results[key].std():.4f}"
    pd.concat([results, pd.DataFrame([summary])], ignore_index=True).to_csv(
        tables_dir / f"main_results_{variant}.csv", index=False
    )


def _write_committee_efficiency(tables_dir: Path, ensemble_folds: int) -> None:
    """Estimate sequential committee cost from the measured candidate profile."""
    source = tables_dir / "efficiency.csv"
    if not source.exists():
        return
    measured = pd.read_csv(source)
    if measured.empty:
        return
    row = measured.iloc[0]
    model_name = str(row.get("model", ""))
    divisor = ensemble_folds if "ensemble" in model_name.lower() else 1

    def base_value(name: str):
        value = row.get(name, np.nan)
        return float(value) / divisor if pd.notna(value) else np.nan

    base = {name: base_value(name) for name in ("params", "flops", "latency_ms")}
    variants = [
        ("single", 1),
        (f"ensemble{ensemble_folds}", ensemble_folds),
        (f"spcec_single_plus_ensemble{ensemble_folds}", ensemble_folds + 1),
    ]
    rows = []
    for name, multiplier in variants:
        rows.append(
            {
                "model": name,
                "params_or_stored_params": (
                    int(round(base["params"] * multiplier))
                    if np.isfinite(base["params"])
                    else np.nan
                ),
                "flops": base["flops"] * multiplier,
                "sequential_latency_ms_estimate": base["latency_ms"] * multiplier,
                "note": "estimated from measured single-model profile",
            }
        )
    pd.DataFrame(rows).to_csv(
        tables_dir / "committee_efficiency.csv", index=False
    )


def run_seed(
    tables_dir: Path,
    classes: list[str],
    seed: int,
    ensemble_folds: int,
    source_prior: np.ndarray,
    figures_dir: Path,
) -> dict:
    single_path = tables_dir / f"main_predictions_seed{seed}_single.csv"
    ensemble_path = tables_dir / (
        f"main_predictions_seed{seed}_ensemble{ensemble_folds}.csv"
    )
    single = _load_candidate(single_path, classes)
    ensemble = _load_candidate(ensemble_path, classes)

    if set(single.index) != set(ensemble.index):
        raise ValueError(f"seed {seed}: single and ensemble sample IDs differ")
    ensemble = ensemble.loc[single.index]
    if not np.array_equal(single["y_true"].to_numpy(), ensemble["y_true"].to_numpy()):
        raise ValueError(f"seed {seed}: candidate labels/order differ")

    prob_cols = _probability_columns(classes)
    single_prob = single[prob_cols].to_numpy(dtype=float)
    ensemble_prob = ensemble[prob_cols].to_numpy(dtype=float)
    single_prob /= np.clip(single_prob.sum(axis=1, keepdims=True), 1e-12, None)
    ensemble_prob /= np.clip(ensemble_prob.sum(axis=1, keepdims=True), 1e-12, None)
    single_entropy = _mean_normalized_entropy(single_prob)
    ensemble_entropy = _mean_normalized_entropy(ensemble_prob)

    # Candidate choice and constrained assignment deliberately happen before
    # y_true is read below.  Neither operation has access to target labels.
    use_single = single_entropy <= ensemble_entropy
    selected_name = "single" if use_single else f"ensemble{ensemble_folds}"
    selected = single if use_single else ensemble
    y_prob = single_prob if use_single else ensemble_prob
    y_prob = y_prob / np.clip(y_prob.sum(axis=1, keepdims=True), 1e-12, None)
    raw_pred = y_prob.argmax(axis=1)
    y_pred = _prior_constrained_assignment(y_prob, source_prior)

    y_true = selected["y_true"].to_numpy(dtype=int)
    metrics = compute_metrics(y_true, y_pred, y_prob, num_classes=len(classes))
    raw_metrics = compute_metrics(
        y_true, raw_pred, y_prob, num_classes=len(classes)
    )
    plot_confusion_matrix(
        np.asarray(metrics["confusion_matrix"]),
        classes,
        figures_dir / "confusion_matrix" / f"committee_confusion_matrix_seed{seed}.png",
        title=f"FOV-SUFMNet entropy committee (seed {seed})",
        dpi=300,
    )

    detail = selected.copy()
    detail["raw_y_pred"] = raw_pred
    detail["y_pred"] = y_pred
    detail["committee_candidate"] = selected_name
    detail["single_mean_normalized_entropy"] = single_entropy
    detail["ensemble_mean_normalized_entropy"] = ensemble_entropy
    for class_id, class_name in enumerate(classes):
        detail[f"source_prior_{class_name}"] = float(source_prior[class_id])
    detail.to_csv(
        tables_dir / f"main_predictions_seed{seed}_committee.csv", index=False
    )

    row = {key: metrics[key] for key in METRIC_KEYS}
    row.update({f"raw_{key}": raw_metrics[key] for key in METRIC_KEYS})
    row.update(
        {
            "seed": seed,
            "selected_candidate": selected_name,
            "single_entropy": single_entropy,
            "ensemble_entropy": ensemble_entropy,
        }
    )
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--num-seeds", type=int, default=None)
    parser.add_argument("--ensemble-folds", type=int, default=5)
    parser.add_argument(
        "--historical-diagnostic-only",
        action="store_true",
        help="Acknowledge that this batch-prior method is forbidden for main results.",
    )
    args = parser.parse_args()

    if not args.historical_diagnostic_only:
        raise SystemExit(
            "SPCEC is disabled: it uses target-batch entropy and source class-ratio "
            "constraints, so single-sample and batch predictions are not equivalent. "
            "Use --historical-diagnostic-only only to reproduce the invalidated history."
        )

    cfg = load_config(args.config)
    tables_dir = Path(ensure_dir(cfg.output.tables))
    figures_dir = Path(ensure_dir(cfg.output.figures))
    base = int(cfg.project.seed)
    count = args.num_seeds if args.num_seeds is not None else int(cfg.split.num_seeds)
    classes = list(cfg.data.classes)
    metadata = load_metadata(cfg)
    seeds = [base + offset for offset in range(count)]

    _write_candidate_summary(tables_dir, classes, seeds, "single")
    _write_candidate_summary(
        tables_dir, classes, seeds, f"ensemble{int(args.ensemble_folds)}"
    )
    _write_committee_efficiency(tables_dir, int(args.ensemble_folds))

    rows = []
    for seed in seeds:
        train_df = make_splits(cfg, metadata, seed)["train"]
        class_counts = np.bincount(
            train_df["label_id"].to_numpy(dtype=int), minlength=len(classes)
        )
        source_prior = class_counts / class_counts.sum()
        rows.append(
            run_seed(
                tables_dir,
                classes,
                seed,
                int(args.ensemble_folds),
                source_prior,
                figures_dir,
            )
        )
    results = pd.DataFrame(rows)
    summary = {
        "seed": "mean+/-std",
        "selected_candidate": "entropy-rule",
        "single_entropy": "-",
        "ensemble_entropy": "-",
    }
    for key in [*METRIC_KEYS, *[f"raw_{key}" for key in METRIC_KEYS]]:
        summary[key] = f"{results[key].mean():.4f}+/-{results[key].std():.4f}"
    output = pd.concat([results, pd.DataFrame([summary])], ignore_index=True)
    path = tables_dir / "historical_spcec_results.csv"
    output.to_csv(path, index=False)

    aggregate_cm = np.zeros((len(classes), len(classes)), dtype=int)
    for seed in seeds:
        detail = pd.read_csv(
            tables_dir / f"main_predictions_seed{seed}_committee.csv"
        )
        aggregate_cm += np.asarray(
            compute_metrics(
                detail["y_true"].to_numpy(dtype=int),
                detail["y_pred"].to_numpy(dtype=int),
                detail[_probability_columns(classes)].to_numpy(dtype=float),
                num_classes=len(classes),
            )["confusion_matrix"]
        )
    plot_confusion_matrix(
        aggregate_cm,
        classes,
        figures_dir / "confusion_matrix" / "historical_spcec_confusion_matrix.png",
        title="Historical SPCEC diagnostic (not a deployable main result)",
        dpi=300,
    )
    print(output.to_string(index=False))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
