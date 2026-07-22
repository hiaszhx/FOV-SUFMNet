"""Model efficiency profiling: parameter count, FLOPs, and inference latency."""
from __future__ import annotations

import time

import torch

from ..utils.logging import get_logger

logger = get_logger()


def _remove_profiler_buffers(model: torch.nn.Module) -> None:
    """Remove temporary buffers that THOP registers on model modules."""
    for module in model.modules():
        for name in ("total_ops", "total_params"):
            if name in module._buffers:
                del module._buffers[name]
            elif name in module.__dict__:
                delattr(module, name)


def count_parameters(model: torch.nn.Module, trainable_only: bool = True) -> int:
    """Total number of (trainable) parameters."""
    params = (p for p in model.parameters() if (p.requires_grad or not trainable_only))
    return int(sum(p.numel() for p in params))


def compute_flops(model: torch.nn.Module, sample_inputs: tuple) -> float | None:
    """Estimate FLOPs for a single forward pass using thop, then fvcore.

    ``sample_inputs`` is a positional tuple matching ``model.forward``:
    ``(image, image_stats, spectrum, abundance, spectral_prior, context)``.
    Returns FLOPs (float) or ``None`` if no profiler is available / it fails.
    """
    model.eval()
    try:
        from thop import profile

        flops, _ = profile(model, inputs=sample_inputs, verbose=False)
        return float(flops)
    except Exception as exc:  # pragma: no cover - profiler optional
        logger.debug("thop FLOPs failed: %s", exc)
    finally:
        _remove_profiler_buffers(model)

    try:
        from fvcore.nn import FlopCountAnalysis

        flops = FlopCountAnalysis(model, sample_inputs).total()
        return float(flops)
    except Exception as exc:  # pragma: no cover
        logger.debug("fvcore FLOPs failed: %s", exc)
        return None


@torch.no_grad()
def measure_latency(
    model: torch.nn.Module,
    sample_inputs: tuple,
    device: str,
    warmup: int = 5,
    runs: int = 30,
) -> float:
    """Mean per-forward latency in milliseconds (batch as given in inputs)."""
    model.eval()
    is_cuda = str(device).startswith("cuda")
    for _ in range(warmup):
        model(*sample_inputs)
    if is_cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(runs):
        model(*sample_inputs)
    if is_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return (elapsed / runs) * 1000.0


def profile_model(
    model: torch.nn.Module,
    sample_inputs: tuple,
    device: str,
    measure_time: bool = True,
) -> dict:
    """Return ``{params, flops, latency_ms}`` for ``model``."""
    out = {
        "params": count_parameters(model),
        "flops": compute_flops(model, sample_inputs),
        "latency_ms": None,
    }
    if measure_time:
        try:
            out["latency_ms"] = measure_latency(model, sample_inputs, device)
        except Exception as exc:  # pragma: no cover
            logger.debug("latency measurement failed: %s", exc)
    return out
