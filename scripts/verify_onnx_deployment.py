"""Verify raw-file preprocessing and ONNX CPU inference end to end."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.deploy_inference import FOVSUFMNetONNXPredictor  # noqa: E402
from scripts.export_onnx_deployment import DeploymentModel  # noqa: E402
from src.config import deep_update, load_config  # noqa: E402
from src.features.pipeline import PreprocessPipeline  # noqa: E402
from src.models.build import build_model  # noqa: E402
from src.train.datamodule import build_dataset  # noqa: E402
from src.utils.paths import resolve_path  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--bundle-dir", default="deploy_onnx_cpu")
    parser.add_argument("--samples-per-class", type=int, default=3)
    args = parser.parse_args()

    bundle_arg = Path(args.bundle_dir)
    bundle = (
        bundle_arg.resolve()
        if bundle_arg.is_absolute() or bundle_arg.exists()
        else Path(resolve_path(bundle_arg))
    )
    info = json.loads(
        (bundle / "models" / "model_info.json").read_text(encoding="utf-8")
    )
    seed = int(info["selected_seed"])
    cfg = load_config(args.config)
    checkpoint_path = Path(resolve_path(cfg.output.checkpoints)) / info["source_checkpoint"]
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = deep_update(cfg, checkpoint.get("config", {}))
    pipeline = PreprocessPipeline.load(
        Path(resolve_path(cfg.output.cache)) / f"pipeline_seed{seed}.joblib"
    )
    model = build_model(
        cfg,
        num_bands=int(checkpoint["num_bands"]),
        abundance_dim=int(checkpoint["abundance_dim"]),
        spectral_prior_dim=int(checkpoint["spectral_prior_dim"]),
    )
    model.load_state_dict(checkpoint["model_state"])
    reference_model = DeploymentModel(
        model.eval(), float(checkpoint["prior_alpha"])
    ).eval()
    predictor = FOVSUFMNetONNXPredictor(bundle)

    split = pd.read_csv(
        Path(resolve_path(cfg.output.cache)) / f"split_test_seed{seed}.csv"
    )
    chosen = (
        split.groupby("label_id", group_keys=False)
        .head(int(args.samples_per_class))
        .reset_index(drop=True)
    )
    maximum = {
        "image": 0.0,
        "spectrum": 0.0,
        "abundance": 0.0,
        "spectral_prior": 0.0,
        "probability": 0.0,
    }
    records = []
    deployment_inputs = []
    correct = 0

    for _, row in chosen.iterrows():
        sample = build_dataset(cfg, pd.DataFrame([row]), pipeline, train=False)[0]
        expected = {
            "image": sample["image"].unsqueeze(0).numpy(),
            "spectrum": sample["spectrum"].unsqueeze(0).numpy(),
            "abundance": sample["abundance"].unsqueeze(0).numpy(),
            "spectral_prior": sample["spectral_prior"].unsqueeze(0).numpy(),
        }
        actual_spectrum, actual_abundance, actual_prior = predictor._preprocess_spectrum(
            resolve_path(row["spectrum_path"])
        )
        actual = {
            "image": predictor._preprocess_image(resolve_path(row["image_path"])),
            "spectrum": actual_spectrum,
            "abundance": actual_abundance,
            "spectral_prior": actual_prior,
        }
        input_errors = {}
        for name in expected:
            error = float(np.max(np.abs(expected[name] - actual[name])))
            maximum[name] = max(maximum[name], error)
            input_errors[name] = error

        with torch.no_grad():
            reference_probability = reference_model(
                *[
                    torch.from_numpy(actual[name])
                    for name in ["image", "spectrum", "abundance", "spectral_prior"]
                ]
            ).numpy()
        ort_probability = predictor.session.run(["probabilities"], actual)[0]
        probability_error = float(
            np.max(np.abs(reference_probability - ort_probability))
        )
        maximum["probability"] = max(maximum["probability"], probability_error)
        prediction = int(ort_probability[0].argmax())
        correct += int(prediction == int(row["label_id"]))
        records.append(
            {
                "label": str(row["label"]),
                "prediction": predictor.classes[prediction],
                "input_max_abs_error": input_errors,
                "probability_max_abs_error": probability_error,
            }
        )
        deployment_inputs.append(actual)

    alone = predictor.session.run(["probabilities"], deployment_inputs[0])[0][0]
    batch_feed = {
        name: np.concatenate([item[name] for item in deployment_inputs], axis=0)
        for name in deployment_inputs[0]
    }
    batched = predictor.session.run(["probabilities"], batch_feed)[0][0]
    batch_error = float(np.max(np.abs(alone - batched)))

    feed = deployment_inputs[0]
    for _ in range(5):
        predictor.session.run(["probabilities"], feed)
    timings = []
    for _ in range(30):
        started = time.perf_counter()
        predictor.session.run(["probabilities"], feed)
        timings.append((time.perf_counter() - started) * 1000.0)

    if maximum["image"] > 1e-6 or maximum["spectrum"] > 1e-5:
        raise RuntimeError(
            f"standalone preprocessing does not match training: {maximum}"
        )
    if maximum["probability"] > 1e-4 or batch_error > 1e-5:
        raise RuntimeError(
            f"ONNX equivalence failed: probability={maximum['probability']}, "
            f"batch={batch_error}"
        )

    report_path = bundle / "reports" / "validation_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report.update(
        {
            "real_samples_checked": len(records),
            "real_sample_class_counts": chosen["label"].value_counts().to_dict(),
            "standalone_preprocessing_max_abs_error": {
                key: maximum[key] for key in maximum if key != "probability"
            },
            "real_sample_pytorch_onnx_max_abs_error": maximum["probability"],
            "single_vs_batch_max_abs_error": batch_error,
            "samplewise_invariance": "passed",
            "checked_sample_predictions_correct": f"{correct}/{len(records)}",
            "onnx_cpu_latency_ms": {
                "median": float(np.median(timings)),
                "mean": float(np.mean(timings)),
                "runs": len(timings),
                "scope": "ONNX network only; excludes CSV/image preprocessing",
            },
            "sample_details_without_identifiers": records,
        }
    )
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    files = sorted(
        path
        for path in bundle.rglob("*")
        if path.is_file()
        and path.name != "manifest.json"
        and "__pycache__" not in path.parts
        and path.suffix != ".pyc"
    )
    manifest = {
        path.relative_to(bundle).as_posix(): {
            "sha256": _sha256(path),
            "bytes": path.stat().st_size,
        }
        for path in files
    }
    (bundle / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
