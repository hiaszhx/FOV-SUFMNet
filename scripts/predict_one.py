"""Predict one image + spectrum pair with a saved FOV-SUFMNet checkpoint.

Usage:
    python scripts/predict_one.py --config configs/default.yaml \
        --checkpoint outputs/checkpoints/best_macro_f1_seed42_fold2.pth \
        --image data/dove/20260424/sample.png \
        --spectrum data/dove/20260424/sample.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import deep_update, load_config  # noqa: E402
from src.train.inference import calibrated_probability, inference_precision, model_inputs
from src.features.pipeline import PreprocessPipeline  # noqa: E402
from src.models.build import build_model  # noqa: E402
from src.train.datamodule import build_dataset  # noqa: E402
from src.utils.paths import checkpoint_suffix, resolve_path, select_device  # noqa: E402

DEFAULT_CONFIG = "configs/default.yaml"
DEFAULT_CHECKPOINT = "outputs/checkpoints/best_macro_f1.pth"
_PREDICTOR_CACHE: dict[tuple[str, str, str, str], tuple] = {}


def _resolve_checkpoint(checkpoint: str | None, cfg) -> Path:
    if checkpoint:
        return resolve_path(checkpoint)

    ckpt_dir = resolve_path(cfg.output.checkpoints)
    preferred = ckpt_dir / "best_macro_f1.pth"
    if preferred.exists():
        return preferred

    return ckpt_dir / f"best_macro_f1_seed{int(cfg.project.seed)}.pth"


def _make_sample_row(
    image,
    spectrum,
    sample_id: str | None = None,
    distance="0",
    angle="0",
    pair_mode: str = "exact",
    pair_delta_ms: float = 0,
) -> pd.DataFrame:
    image_path = resolve_path(image)
    spectrum_path = resolve_path(spectrum)
    if not image_path.exists():
        raise FileNotFoundError(f"image not found: {image_path}")
    if not spectrum_path.exists():
        raise FileNotFoundError(f"spectrum not found: {spectrum_path}")

    sample_id = sample_id or spectrum_path.stem
    return pd.DataFrame(
        [
            {
                "sample_id": sample_id,
                "image_path": str(image_path),
                "spectrum_path": str(spectrum_path),
                "label": "",
                "label_id": 0,
                "distance": distance,
                "angle": angle,
                "code": "",
                "timestamp": "",
                "scene_id": "",
                "class_dir": "",
                "pair_mode": pair_mode,
                "pair_delta_ms": pair_delta_ms,
            }
        ]
    )


def _load_pipeline(cfg, ckpt: dict, pipeline_arg: str | None) -> PreprocessPipeline:
    if pipeline_arg:
        return PreprocessPipeline.load(resolve_path(pipeline_arg))

    seed = int(ckpt.get("seed", cfg.project.seed))
    suffix = checkpoint_suffix(ckpt)
    pipeline_path = Path(resolve_path(cfg.output.cache)) / f"pipeline_seed{seed}{suffix}.joblib"
    if not pipeline_path.exists():
        raise FileNotFoundError(
            f"pipeline not found: {pipeline_path}. "
            "Pass --pipeline to use a specific preprocessing pipeline."
        )
    return PreprocessPipeline.load(pipeline_path)


def _load_predictor(
    config: str = DEFAULT_CONFIG,
    checkpoint: str | None = None,
    pipeline: str | None = None,
):
    cfg_path = resolve_path(config)
    cfg = load_config(cfg_path)
    ckpt_path = _resolve_checkpoint(checkpoint, cfg)
    pipeline_key = str(resolve_path(pipeline)) if pipeline else ""

    device = select_device(cfg.project.device)
    cache_key = (str(cfg_path), str(ckpt_path), pipeline_key, device)
    cached = _PREDICTOR_CACHE.get(cache_key)
    if cached is not None:
        return cached

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = deep_update(cfg, ckpt.get("config", {}))
    cfg.model.use_context = int(ckpt.get("context_dim", 0)) > 0
    pipeline_obj = _load_pipeline(cfg, ckpt, pipeline)

    model = build_model(
        cfg,
        num_bands=int(ckpt["num_bands"]),
        abundance_dim=int(ckpt["abundance_dim"]),
        spectral_prior_dim=int(ckpt.get("spectral_prior_dim", 0)),
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    predictor = (cfg, device, pipeline_obj, model, float(ckpt.get("prior_alpha", 1.0)))
    _PREDICTOR_CACHE[cache_key] = predictor
    return predictor


@lru_cache(maxsize=12)
def _load_evidence(head_path, checkpoint_path, pipeline_arg, cache_dir):
    head = joblib.load(head_path)
    if pipeline_arg:
        pipeline_path = resolve_path(pipeline_arg)
    else:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        pipeline_path = resolve_path(cache_dir) / f"pipeline_seed{ckpt['seed']}{checkpoint_suffix(ckpt)}.joblib"
    for path, expected in ((checkpoint_path, head.checkpoint_sha256), (pipeline_path, head.pipeline_sha256)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Evidence head and frozen asset do not match: {path}")
    return head


def predict_result(
    img,
    spec,
    *,
    config: str = DEFAULT_CONFIG,
    checkpoint: str | None = None,
    pipeline: str | None = None,
    evidence_head: str | None = None,
    sample_id: str | None = None,
    distance="0",
    angle="0",
    pair_mode: str = "exact",
    pair_delta_ms: float = 0,
) -> dict:
    """Return prediction details for one image + spectrum pair."""
    cfg, device, pipeline_obj, model, alpha = _load_predictor(config, checkpoint, pipeline)
    sample_df = _make_sample_row(
        img,
        spec,
        sample_id=sample_id,
        distance=distance,
        angle=angle,
        pair_mode=pair_mode,
        pair_delta_ms=pair_delta_ms,
    )
    dataset = build_dataset(cfg, sample_df, pipeline_obj, train=False)
    batch = dataset[0]

    with torch.no_grad(), inference_precision(device):
        inputs = model_inputs(model, batch, device, single=True)
        if evidence_head:
            head = _load_evidence(resolve_path(evidence_head), _resolve_checkpoint(checkpoint, cfg),
                                  pipeline, cfg.output.cache)
            logits, features = model(**inputs, return_features=True)
            evidence = head.evidence(inputs["spectrum"][:, 0].cpu().numpy(), inputs["image"].cpu().numpy(),
                                     features["image"].cpu().numpy())
            base = calibrated_probability(logits.softmax(1), inputs["spectral_prior"], alpha)
            prob = head.probabilities(base.cpu().numpy(), evidence)[0]
        else:
            logits = model(**inputs)
            prob = calibrated_probability(logits.softmax(1), inputs.get("spectral_prior"), alpha)[0].cpu().numpy()

    classes = list(cfg.data.classes)
    pred_idx = int(prob.argmax())
    return {
        "sample_id": str(sample_df.iloc[0]["sample_id"]),
        "predicted_class": classes[pred_idx],
        "predicted_index": pred_idx,
        "probabilities": {
            name: float(prob[i]) for i, name in enumerate(classes)
        },
    }


def predict(img, spec) -> int:
    """Return 0 or 1 for one image + spectrum pair."""
    return int(predict_result(img, spec)["predicted_index"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--pipeline", default=None, help="Optional explicit pipeline .joblib path.")
    parser.add_argument("--evidence-head", help="Frozen training-pair evidence head for this checkpoint")
    parser.add_argument("--image", required=True, help="Input infrared image path.")
    parser.add_argument("--spectrum", required=True, help="Input spectrum CSV path.")
    parser.add_argument("--sample-id", default=None)
    parser.add_argument("--distance", default="0")
    parser.add_argument("--angle", default="0")
    parser.add_argument("--pair-mode", default="exact")
    parser.add_argument("--pair-delta-ms", default=0, type=float)
    parser.add_argument("--json", action="store_true", help="Print JSON instead of text.")
    args = parser.parse_args()

    result = predict_result(
        args.image,
        args.spectrum,
        config=args.config,
        checkpoint=args.checkpoint,
        pipeline=args.pipeline,
        evidence_head=args.evidence_head,
        sample_id=args.sample_id,
        distance=args.distance,
        angle=args.angle,
        pair_mode=args.pair_mode,
        pair_delta_ms=args.pair_delta_ms,
    )

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    print(f"sample_id: {result['sample_id']}")
    print(f"predicted_class: {result['predicted_class']}")
    for name, value in result["probabilities"].items():
        print(f"{name}: {value:.6f}")


if __name__ == "__main__":
    main()
