"""Standalone CPU inference for an exported FOV-SUFMNet deployment bundle.

This file intentionally imports no project modules and does not require PyTorch.
It is copied into ``deploy_onnx_cpu`` by ``export_onnx_deployment.py``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image
from scipy.signal import savgol_filter
from scipy.optimize import nnls


def _pick_column(columns, candidates):
    lookup = {str(column).lower(): column for column in columns}
    for candidate in candidates:
        match = lookup.get(str(candidate).lower())
        if match is not None:
            return match
    return None


def _json_value(value):
    """Return a JSON-friendly Python scalar/list."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


class FOVSUFMNetONNXPredictor:
    """Predict one raw infrared image + one raw spectrum CSV at a time."""

    def __init__(self, bundle_dir: str | Path | None = None):
        # The deployed copy lives in runtime/, so its parent is the bundle root.
        default_root = Path(__file__).resolve().parents[1]
        self.bundle_dir = Path(bundle_dir or default_root).resolve()
        artifact_path = self.bundle_dir / "models" / "preprocessor.joblib"
        model_path = self.bundle_dir / "models" / "model.onnx"
        if not artifact_path.exists():
            raise FileNotFoundError(f"missing deployment artifact: {artifact_path}")
        if not model_path.exists():
            raise FileNotFoundError(f"missing ONNX model: {model_path}")

        self.artifact = joblib.load(artifact_path)
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.classes = list(self.artifact["classes"])

    def _preprocess_image(self, path: str | Path) -> np.ndarray:
        cfg = self.artifact["image"]
        image = Image.open(path)
        if image.mode != "L":
            image = image.convert("L")
        array = np.asarray(image, dtype=np.float32)
        if array.ndim != 2:
            raise ValueError(f"expected a 2-D grayscale image, got {array.shape}")

        size = int(cfg["roi_size"])
        height, width = array.shape
        x1 = width // 2 - size // 2
        y1 = height // 2 - size // 2
        x2, y2 = x1 + size, y1 + size
        roi = np.zeros((size, size), dtype=np.float32)
        sx1, sy1 = max(x1, 0), max(y1, 0)
        sx2, sy2 = min(x2, width), min(y2, height)
        dx1, dy1 = sx1 - x1, sy1 - y1
        roi[dy1 : dy1 + sy2 - sy1, dx1 : dx1 + sx2 - sx1] = array[sy1:sy2, sx1:sx2]

        resize_to = int(cfg["resize_to"])
        if roi.shape != (resize_to, resize_to):
            roi_image = Image.fromarray(roi, mode="F")
            roi_image = roi_image.resize((resize_to, resize_to), resample=Image.Resampling.BILINEAR)
            roi = np.asarray(roi_image, dtype=np.float32)

        method = cfg["normalize"]
        if method == "zscore":
            roi = (roi - roi.mean()) / (roi.std() + 1e-6)
        elif method == "minmax":
            roi = (roi - roi.min()) / (roi.max() - roi.min() + 1e-6)
        elif method not in ("none", None):
            raise ValueError(f"unsupported image normalization: {method}")
        return np.ascontiguousarray(roi[None, None], dtype=np.float32)

    def _read_spectrum(self, path: str | Path):
        cfg = self.artifact["spectrum"]
        frame = pd.read_csv(path)
        axis_col = _pick_column(frame.columns, cfg["axis_candidates"])
        value_col = _pick_column(frame.columns, cfg["value_candidates"])
        if axis_col is None or value_col is None:
            if frame.shape[1] < 2:
                raise ValueError(f"{path}: expected at least two CSV columns")
            axis_col = frame.columns[0] if axis_col is None else axis_col
            value_col = frame.columns[1] if value_col is None else value_col

        axis = frame[axis_col].to_numpy(dtype=np.float64)
        intensity = frame[value_col].to_numpy(dtype=np.float64)
        finite = np.isfinite(axis) & np.isfinite(intensity)
        axis, intensity = axis[finite], intensity[finite]
        order = np.argsort(axis)
        axis, intensity = axis[order], intensity[order]
        mask = (axis >= cfg["range_min"]) & (axis <= cfg["range_max"])
        axis, intensity = axis[mask], intensity[mask]
        if len(axis) < 2:
            raise ValueError(
                f"{path}: insufficient points inside [{cfg['range_min']}, {cfg['range_max']}] cm^-1"
            )

        reference = np.asarray(self.artifact["reference_axis"], dtype=np.float64)
        tolerance = float(cfg["axis_tolerance"])
        if len(axis) != len(reference) or not np.allclose(axis, reference, atol=tolerance):
            margin = tolerance if self.artifact.get("format_version", 1) >= 2 else 0.0
            if axis[0] > reference[0] + margin or axis[-1] < reference[-1] - margin:
                raise ValueError(
                    f"{path}: spectrum does not cover the trained reference range "
                    f"[{reference[0]:.4f}, {reference[-1]:.4f}] cm^-1"
                )
            intensity = np.interp(reference, axis, intensity)

        if cfg["smoothing_enabled"]:
            window = int(cfg["window_length"])
            polyorder = int(cfg["polyorder"])
            window = min(window, len(intensity) if len(intensity) % 2 else len(intensity) - 1)
            if window % 2 == 0:
                window -= 1
            if window > polyorder and window >= 3:
                intensity = savgol_filter(intensity, window, polyorder)
        return intensity.astype(np.float64)

    def _preprocess_spectrum(self, path: str | Path):
        intensity = self._read_spectrum(path)
        # Match src.data.preprocess_spectrum exactly.
        x_minmax = (intensity - intensity.min()) / (intensity.max() - intensity.min() + 1e-8)
        x_snv = (intensity - intensity.mean()) / (intensity.std() + 1e-8)
        selector = self.artifact["band_selector"]
        method = selector["method"]
        if method == "pca":
            spectrum = selector["pca"].transform(x_snv[None])
            nmf_input = x_minmax[None]
        else:
            indices = np.asarray(selector["selected_indices"], dtype=np.int64)
            spectrum = x_snv[None, indices]
            nmf_input = x_minmax[None, indices]

        nmf = self.artifact.get("nmf")
        if nmf is None:
            abundance = np.zeros((1, 0), dtype=np.float32)
        elif self.artifact.get("format_version", 1) >= 2:
            basis = nmf.components_
            abundance = nnls(basis.T, np.maximum(nmf_input[0], 0),
                             maxiter=max(30, 10 * len(basis)))[0][None]
        else:
            abundance = nmf.transform(np.clip(nmf_input, 0.0, None)).astype(np.float32)

        prior_model = self.artifact.get("spectral_prior")
        if prior_model is None:
            prior = np.zeros((1, 0), dtype=np.float32)
        else:
            prior_blocks = [spectrum]
            if self.artifact["prior_use_abundance"] and abundance.size:
                prior_blocks.append(abundance)
            prior_features = np.concatenate(prior_blocks, axis=1)
            raw = prior_model.predict_proba(prior_features)
            prior = np.zeros((1, len(self.classes)), dtype=np.float32)
            for column, class_id in enumerate(prior_model.classes_):
                prior[:, int(class_id)] = raw[:, column]

        outputs = (
            np.ascontiguousarray(spectrum[:, None], dtype=np.float32),
            np.ascontiguousarray(abundance, dtype=np.float32),
            np.ascontiguousarray(prior, dtype=np.float32),
        )
        if self.artifact.get("physical_gate", False):
            residual = np.linalg.norm(nmf_input - abundance @ basis) / (np.linalg.norm(nmf_input) + 1e-8)
            contribution = abundance[0] * np.linalg.norm(basis, axis=1)
            concentration = contribution.max() / max(contribution.sum(), 1e-12)
            outputs += (np.asarray([[residual, concentration]], dtype=np.float32),)
        return outputs

    def predict(self, image_path: str | Path, spectrum_path: str | Path) -> dict:
        image = self._preprocess_image(image_path)
        spectral_inputs = self._preprocess_spectrum(spectrum_path)
        names = ["spectrum", "abundance", "spectral_prior", "spectral_phys_cues"]
        probabilities = self.session.run(
            ["probabilities"],
            {"image": image, **dict(zip(names, spectral_inputs))},
        )[0][0]
        predicted_index = int(np.argmax(probabilities))
        return {
            "predicted_class": self.classes[predicted_index],
            "predicted_index": predicted_index,
            "probabilities": {
                name: float(probabilities[index]) for index, name in enumerate(self.classes)
            },
        }


def main():
    parser = argparse.ArgumentParser(description="FOV-SUFMNet ONNX CPU single-sample inference")
    parser.add_argument("--image", required=True, help="Raw infrared image path")
    parser.add_argument("--spectrum", required=True, help="Raw spectrum CSV path")
    parser.add_argument("--bundle-dir", default=None, help="Deployment bundle root directory")
    args = parser.parse_args()
    predictor = FOVSUFMNetONNXPredictor(args.bundle_dir)
    result = predictor.predict(args.image, args.spectrum)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=_json_value))


if __name__ == "__main__":
    main()
