"""Verify that inference for each sample is independent of batch composition.

This deployment contract is stricter than ordinary accuracy evaluation: the
same sample must keep the same probability and predicted class when evaluated
alone, in different batch sizes, in different orders, and with different
companion samples.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import deep_update, load_config  # noqa: E402
from src.models.build import build_model  # noqa: E402
from src.train.inference import inference_precision  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402
from src.utils.paths import checkpoint_suffix, resolve_path


def _device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return name


def _forward(model, inputs: dict[str, torch.Tensor | None], indices, device: str, alpha=None):
    kwargs = {}
    for name, value in inputs.items():
        kwargs[name] = value[indices].to(device) if value is not None else None
    with torch.inference_mode(), inference_precision(device):
        prob = torch.softmax(model(**kwargs), dim=1)
        deployed = prob
        if alpha is not None:
            from src.train.inference import calibrated_probability
            deployed = calibrated_probability(prob, kwargs.get("spectral_prior"), alpha)
        return torch.stack((prob, deployed), dim=1).cpu()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--real", action="store_true", help="use the checkpoint's complete held-out split")
    parser.add_argument("--report", type=Path, help="write measured deep and deployed probability errors")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--num-samples", type=int, default=17)
    parser.add_argument(
        "--atol",
        type=float,
        default=None,
        help="Probability tolerance (default: 1e-5 on CPU, 1e-3 on CUDA).",
    )
    parser.add_argument("--seed", type=int, default=20260714)
    args = parser.parse_args()

    cfg = load_config(args.config)
    torch.set_num_threads(2)
    set_seed(args.seed)
    device = _device(args.device)
    atol = float(args.atol) if args.atol is not None else (1e-3 if device == "cuda" else 1e-5)

    checkpoint = None
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        cfg = deep_update(cfg, checkpoint.get("config", {}))
        num_bands = int(checkpoint["num_bands"])
        abundance_dim = int(checkpoint.get("abundance_dim", 0))
        spectral_prior_dim = int(checkpoint.get("spectral_prior_dim", 0))
        fusion = checkpoint.get("fusion", cfg.model.fusion)
    else:
        num_bands = int(cfg.band_selection.top_k)
        abundance_dim = (
            int(cfg.unmixing.n_components) if bool(cfg.unmixing.enabled) else 0
        )
        spectral_prior_dim = (
            int(cfg.data.num_classes)
            if bool(cfg.model.get("use_spectral_prior", False))
            else 0
        )
        fusion = cfg.model.fusion

    model = build_model(
        cfg,
        num_bands=num_bands,
        abundance_dim=abundance_dim,
        spectral_prior_dim=spectral_prior_dim,
        fusion=fusion,
    )
    if checkpoint is not None:
        state = {
            key: value
            for key, value in checkpoint["model_state"].items()
            if not key.endswith(".total_ops")
            and not key.endswith(".total_params")
            and key not in ("total_ops", "total_params")
        }
        model.load_state_dict(state)
    model.to(device).eval()

    n = int(args.num_samples)
    if n < 2:
        raise ValueError("num_samples must be at least 2")
    channels = int(cfg.image.channels)
    if bool(cfg.image.get("multi_scale_enabled", False)):
        sizes = [int(x) for x in cfg.image.get("multi_scale_sizes", [])]
        if int(cfg.image.roi_size) not in sizes:
            sizes = [int(cfg.image.roi_size), *sizes]
        channels = len(sizes)
    if bool(cfg.image.get("local_contrast_enabled", False)):
        channels += len(list(cfg.image.get("local_contrast_sigmas", [1.5, 3.0, 6.0])))
    image_size = int(cfg.image.resize_to)

    generator = torch.Generator().manual_seed(args.seed)
    spectral_prior = None
    if spectral_prior_dim > 0:
        spectral_prior = torch.softmax(
            torch.randn(n, spectral_prior_dim, generator=generator), dim=1
        )
    inputs = {
        "image": torch.randn(
            n, channels, image_size, image_size, generator=generator
        ),
        "image_stats": (
            torch.randn(n, 10, generator=generator)
            if bool(cfg.model.get("use_image_stats", False))
            else None
        ),
        "spectrum": torch.randn(n, 1, num_bands, generator=generator),
        "abundance": (
            torch.rand(n, abundance_dim, generator=generator)
            if abundance_dim > 0
            else torch.zeros(n, 0)
        ),
        "spectral_prior": spectral_prior,
        "context": (
            torch.randn(n, 5, generator=generator)
            if bool(cfg.model.get("use_context", False))
            else None
        ),
    }
    if fusion == "physics_gated_cross_attention":
        inputs["spectral_phys_cues"] = torch.rand(n, 2, generator=generator)
    if args.real:
        import pandas as pd
        from src.features.pipeline import PreprocessPipeline
        from src.train.datamodule import build_dataset
        if checkpoint is None:
            parser.error("--real requires --checkpoint")
        seed = checkpoint["seed"]
        cache = resolve_path(cfg.output.cache)
        suffix = checkpoint_suffix(checkpoint)
        pipeline = PreprocessPipeline.load(cache / f"pipeline_seed{seed}{suffix}.joblib")
        rows = pd.read_csv(cache / f"split_test_seed{seed}{suffix}.csv")
        dataset = build_dataset(cfg, rows, pipeline, train=False)
        samples = [dataset[i] for i in range(len(rows))]
        inputs = {name: torch.stack([s[name] for s in samples]) for name, value in inputs.items() if value is not None}
        n = len(samples)
    elif checkpoint is None and model.spectral_encoder.phys_stem is not None:
        model.spectral_encoder.phys_stem.set_axis(np.arange(num_bands), np.arange(num_bands))
    alpha = checkpoint.get("prior_alpha", 1.0) if checkpoint else None

    reference = torch.cat(
        [_forward(model, inputs, [index], device, alpha) for index in range(n)], dim=0
    )
    orders = [
        np.arange(n),
        np.arange(n)[::-1].copy(),
        np.random.default_rng(args.seed).permutation(n),
    ]
    batch_sizes = sorted({1, 2, min(16, n), n})
    worst = torch.zeros(2)

    for batch_size in batch_sizes:
        for order in orders:
            reconstructed = torch.empty_like(reference)
            for start in range(0, n, batch_size):
                indices = order[start : start + batch_size]
                reconstructed[indices] = _forward(
                    model, inputs, indices.tolist(), device, alpha
                )
            delta = (reconstructed - reference).abs().amax(dim=(0, 2))
            error = float(delta.max())
            worst = torch.maximum(worst, delta)
            if error > atol:
                raise AssertionError(
                    f"batch invariance failed: batch_size={batch_size}, "
                    f"max_abs_error={error:.3e} > atol={atol:.3e}"
                )
            if not torch.equal(reconstructed.argmax(-1), reference.argmax(-1)):
                raise AssertionError(
                    f"predicted class changed with batch_size={batch_size}"
                )

    print(
        "PASS batch-invariance | "
        f"device={device} samples={n} batch_sizes={batch_sizes} "
        f"orders={len(orders)} max_abs_error={float(worst.max()):.3e} atol={atol:.3e}"
    )
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(dict(device=device, real=args.real, samples=n,
            batch_sizes=batch_sizes, orders=len(orders), labels_identical=True, atol=atol,
            max_deep_error=float(worst[0]), max_deployed_error=float(worst[1])), indent=2))


if __name__ == "__main__":
    main()
