"""Audit pairing, near duplicates, and acquisition-domain label shortcuts.

This script is diagnostic only. Metadata and timestamps are never returned as
model features; they are used to detect leakage risk and to define audit groups.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.data.build_metadata import load_metadata  # noqa: E402
from src.data.image_io import crop_center_roi, load_grayscale, resize_image  # noqa: E402
from src.data.preprocess_spectrum import smooth_savgol, snv  # noqa: E402
from src.data.spectrum_io import align_to_reference, crop_range, read_spectrum_csv  # noqa: E402
from src.data.split import stratified_split  # noqa: E402
from src.utils.paths import ensure_dir, resolve_path  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _unit_rows(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    x -= x.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norm, 1e-12)


def _image_feature(path: str) -> tuple[np.ndarray, dict]:
    image_path = Path(resolve_path(path))
    with Image.open(image_path) as pil:
        mode, size = pil.mode, pil.size
    image = load_grayscale(image_path)
    roi = crop_center_roi(image, 80)
    roi = resize_image(roi, 32)
    smooth = cv2.GaussianBlur(roi, (0, 0), sigmaX=3.0, borderType=cv2.BORDER_REFLECT)
    highpass = roi - smooth
    center = highpass[10:22, 10:22]
    ring = highpass.copy()
    ring[10:22, 10:22] = np.nan
    ring_values = ring[np.isfinite(ring)]
    target_snr = (np.max(np.abs(center)) - np.median(np.abs(ring_values))) / (
        np.std(ring_values) + 1e-6
    )
    return highpass.reshape(-1), {
        "image_mode": mode,
        "image_width": int(size[0]),
        "image_height": int(size[1]),
        "image_sha256": _sha256(image_path),
        "center_target_snr": float(target_snr),
    }


def _spectrum_feature(path: str, cfg, reference_axis: np.ndarray | None):
    spectrum_path = Path(resolve_path(path))
    axis, intensity = read_spectrum_csv(
        spectrum_path,
        cfg.spectrum.csv_axis_column_candidates,
        cfg.spectrum.csv_value_column_candidates,
    )
    axis, intensity = crop_range(
        axis, intensity, float(cfg.spectrum.range_min), float(cfg.spectrum.range_max)
    )
    monotonic = bool(np.all(np.diff(axis) > 0))
    if reference_axis is None:
        reference_axis = axis.copy()
        aligned = intensity
        interpolated = False
    else:
        aligned, interpolated = align_to_reference(
            axis,
            intensity,
            reference_axis,
            tolerance=float(cfg.spectrum.get("axis_tolerance", 0.5)),
        )
    smooth_cfg = cfg.spectrum.smoothing
    if bool(smooth_cfg.enabled):
        aligned = smooth_savgol(
            aligned, int(smooth_cfg.window_length), int(smooth_cfg.polyorder)
        )
    normalized = snv(aligned)
    sample_idx = np.linspace(0, len(normalized) - 1, 1024).round().astype(int)
    return normalized[sample_idx], reference_axis, {
        "spectrum_bands": int(len(axis)),
        "axis_min": float(axis[0]),
        "axis_max": float(axis[-1]),
        "axis_monotonic": monotonic,
        "axis_interpolated": bool(interpolated),
        "spectrum_sha256": _sha256(spectrum_path),
    }


def _proxy_cv_accuracy(df: pd.DataFrame, columns: list[str], seed: int) -> dict:
    x = df[columns].astype(str)
    y = df["label_id"].to_numpy()
    encoder = ColumnTransformer(
        [("categorical", OneHotEncoder(handle_unknown="ignore"), columns)],
        remainder="drop",
    )
    model = make_pipeline(
        encoder,
        LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000),
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = cross_val_score(model, x, y, cv=cv, scoring="accuracy")
    return {"mean": float(scores.mean()), "std": float(scores.std(ddof=1))}


def _top_pairs(df: pd.DataFrame, image_sim: np.ndarray, spectrum_sim: np.ndarray):
    n = len(df)
    rows = []
    timestamp = pd.to_datetime(df["timestamp"], format="%Y%m%d_%H%M%S%f")
    for i in range(n):
        for j in range(i + 1, n):
            joint = float((image_sim[i, j] + spectrum_sim[i, j]) / 2.0)
            rows.append(
                {
                    "index_a": i,
                    "index_b": j,
                    "sample_id_a": df.iloc[i].sample_id,
                    "sample_id_b": df.iloc[j].sample_id,
                    "label_a": df.iloc[i].label,
                    "label_b": df.iloc[j].label,
                    "same_label": bool(df.iloc[i].label_id == df.iloc[j].label_id),
                    "scene_a": df.iloc[i].scene_id,
                    "scene_b": df.iloc[j].scene_id,
                    "same_scene": bool(df.iloc[i].scene_id == df.iloc[j].scene_id),
                    "time_delta_seconds": float(abs((timestamp.iloc[i] - timestamp.iloc[j]).total_seconds())),
                    "image_similarity": float(image_sim[i, j]),
                    "spectrum_similarity": float(spectrum_sim[i, j]),
                    "joint_similarity": joint,
                }
            )
    pairs = pd.DataFrame(rows)
    rank_score = np.maximum(pairs.image_similarity, pairs.spectrum_similarity)
    return pairs.iloc[np.argsort(-rank_score.to_numpy())[:1000]].reset_index(drop=True)


def _split_audit(df, image_sim, spectrum_sim, seed: int) -> dict:
    split = stratified_split(df, seed=seed)
    id_to_idx = {sid: idx for idx, sid in enumerate(df.sample_id.astype(str))}
    train_idx = np.asarray([id_to_idx[sid] for sid in split["train"].sample_id.astype(str)])
    test_idx = np.asarray([id_to_idx[sid] for sid in split["test"].sample_id.astype(str)])
    image_block = image_sim[np.ix_(test_idx, train_idx)]
    spectrum_block = spectrum_sim[np.ix_(test_idx, train_idx)]
    joint_block = (image_block + spectrum_block) / 2.0
    y = df.label_id.to_numpy()

    def summarize(block: np.ndarray, name: str) -> dict:
        nearest = block.argmax(axis=1)
        maxima = block[np.arange(len(test_idx)), nearest]
        neighbor_idx = train_idx[nearest]
        return {
            f"{name}_max_similarity_mean": float(maxima.mean()),
            f"{name}_max_similarity_min": float(maxima.min()),
            f"{name}_max_similarity_max": float(maxima.max()),
            f"{name}_nearest_label_agreement": float(
                accuracy_score(y[test_idx], y[neighbor_idx])
            ),
            f"{name}_near_duplicate_fraction_0_999": float((maxima >= 0.999).mean()),
        }

    return {
        "seed": seed,
        **summarize(image_block, "image"),
        **summarize(spectrum_block, "spectrum"),
        **summarize(joint_block, "joint"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    df = load_metadata(cfg).reset_index(drop=True)
    out_dir = Path(ensure_dir(cfg.output.tables))
    quality_rows, image_features, spectrum_features = [], [], []
    reference_axis = None

    for _, row in df.iterrows():
        image_feature, image_info = _image_feature(row.image_path)
        spectrum_feature, reference_axis, spectrum_info = _spectrum_feature(
            row.spectrum_path, cfg, reference_axis
        )
        image_features.append(image_feature)
        spectrum_features.append(spectrum_feature)
        quality_rows.append(
            {
                "sample_id": row.sample_id,
                "label": row.label,
                "pair_mode": row.pair_mode,
                "pair_delta_ms": row.pair_delta_ms,
                **image_info,
                **spectrum_info,
            }
        )

    quality = pd.DataFrame(quality_rows)
    image_x = _unit_rows(np.asarray(image_features))
    spectrum_x = _unit_rows(np.asarray(spectrum_features))
    image_sim = image_x @ image_x.T
    spectrum_sim = spectrum_x @ spectrum_x.T
    np.fill_diagonal(image_sim, -1.0)
    np.fill_diagonal(spectrum_sim, -1.0)

    pairs = _top_pairs(df, image_sim, spectrum_sim)
    split_rows = [_split_audit(df, image_sim, spectrum_sim, seed) for seed in (42, 43, 44)]

    proxy_df = df.copy()
    timestamps = pd.to_datetime(proxy_df.timestamp, format="%Y%m%d_%H%M%S%f")
    proxy_df["time_bin_5min"] = timestamps.dt.floor("5min").astype(str)
    proxy = {
        "distance_angle_pair": _proxy_cv_accuracy(
            proxy_df, ["distance", "angle", "pair_mode"], int(cfg.project.seed)
        ),
        "scene_only": _proxy_cv_accuracy(proxy_df, ["scene_id"], int(cfg.project.seed)),
        "time_bin_5min_only": _proxy_cv_accuracy(
            proxy_df, ["time_bin_5min"], int(cfg.project.seed)
        ),
        "all_audit_metadata": _proxy_cv_accuracy(
            proxy_df,
            ["distance", "angle", "pair_mode", "scene_id", "time_bin_5min"],
            int(cfg.project.seed),
        ),
    }

    duplicate_image_hashes = int(quality.image_sha256.duplicated(keep=False).sum())
    duplicate_spectrum_hashes = int(quality.spectrum_sha256.duplicated(keep=False).sum())
    summary = {
        "num_samples": int(len(df)),
        "class_counts": df.label.value_counts().to_dict(),
        "pair_mode_by_class": {
            f"{label}/{mode}": int(count)
            for (label, mode), count in df.groupby(["label", "pair_mode"]).size().items()
        },
        "max_pair_delta_ms": float(df.pair_delta_ms.max()),
        "duplicate_image_file_rows": duplicate_image_hashes,
        "duplicate_spectrum_file_rows": duplicate_spectrum_hashes,
        "invalid_image_shape_rows": int(
            ((quality.image_width != 640) | (quality.image_height != 512)).sum()
        ),
        "non_monotonic_axis_rows": int((~quality.axis_monotonic).sum()),
        "interpolated_axis_rows": int(quality.axis_interpolated.sum()),
        "metadata_proxy_cv_accuracy": proxy,
        "warning": "Metadata/timestamps are audit-only and forbidden as model inputs.",
    }

    quality.to_csv(out_dir / "data_quality_samples.csv", index=False)
    pairs.to_csv(out_dir / "near_duplicate_pairs.csv", index=False)
    pd.DataFrame(split_rows).to_csv(out_dir / "data_quality_split_audit.csv", index=False)
    (out_dir / "data_quality_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(pd.DataFrame(split_rows).to_string(index=False))


if __name__ == "__main__":
    main()
