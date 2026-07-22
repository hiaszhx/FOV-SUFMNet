"""Evaluate a strictly sample-wise calibrated cross-fit ensemble.

Each expert is calibrated only with its own held-out validation fold.  At
deployment, expert weights depend only on fixed validation reliability and the
current sample's predictive entropy.  No target-batch statistic, class quota,
metadata feature, filename feature, or test label enters prediction.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import deep_update, load_config  # noqa: E402
from src.data.build_metadata import load_metadata  # noqa: E402
from src.models.build import build_model  # noqa: E402
from src.train.datamodule import build_dataset, build_loader, make_splits  # noqa: E402
from src.train.metrics import compute_metrics  # noqa: E402
from src.train.trainer import evaluate  # noqa: E402
from src.utils.paths import ensure_dir, resolve_path, select_device  # noqa: E402


def _fit_oof_calibrator(oof_prob: np.ndarray, oof_y: np.ndarray):
    """Fit one regularized calibrator on strictly out-of-fold predictions."""
    x_val = np.log(np.clip(oof_prob, 1e-6, 1.0))
    calibrator = LogisticRegression(C=0.1, max_iter=1000, random_state=0)
    calibrator.fit(x_val, oof_y)
    return calibrator


def _apply_calibrator(calibrator, prob: np.ndarray, num_classes: int) -> np.ndarray:
    x = np.log(np.clip(prob, 1e-6, 1.0))
    raw = calibrator.predict_proba(x)
    out = np.full((len(prob), num_classes), 1e-6, dtype=np.float64)
    for source_col, cls in enumerate(calibrator.classes_.astype(int)):
        out[:, cls] = raw[:, source_col]
    return out / out.sum(axis=1, keepdims=True)


def _samplewise_weights(prob: np.ndarray, validation_nll: np.ndarray) -> np.ndarray:
    """Return [experts, samples] weights without using companion samples."""
    num_classes = prob.shape[-1]
    entropy = -(prob * np.log(np.clip(prob, 1e-8, 1.0))).sum(axis=-1)
    confidence = 1.0 - entropy / max(np.log(num_classes), 1e-8)
    fixed_reliability = np.exp(-validation_nll)[:, None]
    return fixed_reliability * (0.05 + np.clip(confidence, 0.0, 1.0))


def _load_expert(checkpoint: Path, base_cfg, device: str):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = deep_update(base_cfg, ckpt.get("config", {}))
    seed = int(ckpt["seed"])
    fold = int(ckpt["fold"])
    cache = Path(resolve_path(cfg.output.cache))
    pipeline = joblib.load(cache / f"pipeline_seed{seed}_fold{fold}.joblib")
    if getattr(pipeline, "spectral_prior_", None) is not None:
        pipeline.spectral_prior_.n_jobs = 1
    val_df = pd.read_csv(cache / f"split_val_seed{seed}_fold{fold}.csv")
    full_df = load_metadata(cfg)
    test_df = make_splits(cfg, full_df, seed)["test"]

    val_ds = build_dataset(cfg, val_df, pipeline, train=False)
    test_ds = build_dataset(cfg, test_df, pipeline, train=False)
    val_loader = build_loader(val_ds, cfg, shuffle=False, seed=seed + fold)
    test_loader = build_loader(test_ds, cfg, shuffle=False, seed=seed + fold)
    model = build_model(
        cfg,
        num_bands=int(ckpt["num_bands"]),
        abundance_dim=int(ckpt["abundance_dim"]),
        spectral_prior_dim=int(ckpt.get("spectral_prior_dim", 0)),
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    val_metrics = evaluate(model, val_loader, device, int(cfg.data.num_classes))
    test_metrics = evaluate(model, test_loader, device, int(cfg.data.num_classes))
    return cfg, test_df, val_metrics, test_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    device = select_device(base_cfg.project.device)
    rows = []
    tables = Path(ensure_dir(base_cfg.output.tables))
    expected_folds = int(base_cfg.get_path("style_crossfit.crossfit_folds", 5))
    checkpoint_dir = Path(resolve_path(base_cfg.output.checkpoints))

    for seed in args.seeds:
        checkpoints = [
            checkpoint_dir / f"best_macro_f1_seed{seed}_fold{fold}.pth"
            for fold in range(expected_folds)
        ]
        missing = [str(path) for path in checkpoints if not path.exists()]
        if missing:
            raise FileNotFoundError(
                f"seed {seed}: missing frozen cross-fit checkpoints: {missing}"
            )

        expert_test_prob, oof_prob, oof_y, nlls = [], [], [], []
        test_df = None
        y_test = None
        num_classes = int(base_cfg.data.num_classes)
        for checkpoint in checkpoints:
            cfg, fold_test_df, val_m, test_m = _load_expert(checkpoint, base_cfg, device)
            num_classes = int(cfg.data.num_classes)
            expert_test_prob.append(test_m["_y_prob"])
            oof_prob.append(val_m["_y_prob"])
            oof_y.append(val_m["_y_true"])
            nlls.append(
                log_loss(
                    val_m["_y_true"],
                    val_m["_y_prob"],
                    labels=np.arange(num_classes),
                )
            )
            if y_test is None:
                y_test = test_m["_y_true"]
                test_df = fold_test_df.reset_index(drop=True)
            elif not np.array_equal(y_test, test_m["_y_true"]):
                raise RuntimeError("test order differs across fold experts")

        expert_prob = np.stack(expert_test_prob, axis=0)
        weights = _samplewise_weights(expert_prob, np.asarray(nlls))
        raw_ensemble_prob = (expert_prob * weights[..., None]).sum(axis=0)
        raw_ensemble_prob /= weights.sum(axis=0, keepdims=False)[:, None]
        calibrator = _fit_oof_calibrator(
            np.concatenate(oof_prob, axis=0), np.concatenate(oof_y, axis=0)
        )
        ensemble_prob = _apply_calibrator(calibrator, raw_ensemble_prob, num_classes)
        y_pred = ensemble_prob.argmax(axis=1)
        metrics = compute_metrics(y_test, y_pred, ensemble_prob, num_classes)
        rows.append(
            {
                **{k: metrics[k] for k in ["accuracy", "precision", "recall", "macro_f1", "auc"]},
                "seed": seed,
                "num_experts": len(checkpoints),
                "inference_scope": "sample_only",
            }
        )

        pred = test_df.copy()
        pred["y_true"] = y_test
        pred["y_pred"] = y_pred
        pred["correct"] = y_test == y_pred
        for cls, name in enumerate(list(cfg.data.classes)):
            pred[f"prob_{name}"] = ensemble_prob[:, cls]
        pred.to_csv(tables / f"samplewise_ensemble_predictions_seed{seed}.csv", index=False)

    result = pd.DataFrame(rows)
    summary = {"seed": "mean+/-std", "num_experts": result.num_experts.mean(), "inference_scope": "sample_only"}
    for key in ["accuracy", "precision", "recall", "macro_f1", "auc"]:
        summary[key] = f"{result[key].mean():.4f}+/-{result[key].std():.4f}"
    pd.concat([result, pd.DataFrame([summary])], ignore_index=True).to_csv(
        tables / "samplewise_ensemble_results.csv", index=False
    )
    print(pd.concat([result, pd.DataFrame([summary])], ignore_index=True).to_string(index=False))


if __name__ == "__main__":
    main()
