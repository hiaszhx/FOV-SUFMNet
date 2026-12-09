"""Shared single-sample forward inputs and validation-frozen probability rule."""
from contextlib import nullcontext

import torch


def inference_precision(device):
    """Use full FP32 convolution in deployment to avoid batch-shape dependent TF32 rounding."""
    if torch.device(device).type == "cuda":
        return torch.backends.cudnn.flags(enabled=torch.backends.cudnn.enabled, benchmark=False,
                                          deterministic=True, allow_tf32=False)
    return nullcontext()


def model_inputs(model, batch, device, *, single=False):
    keys = ["image", "spectrum", "abundance"]
    if getattr(model, "spectral_prior_dim", 0):
        keys.append("spectral_prior")
    if getattr(model, "image_stats_dim", 0):
        keys.append("image_stats")
    if getattr(model, "context_dim", 0):
        keys.append("context")
    if getattr(model, "fusion_name", None) == "physics_gated_cross_attention" and model.modality == "both":
        keys.append("spectral_phys_cues")
    return {key: (batch[key].unsqueeze(0) if single else batch[key]).to(device)
            for key in keys if key in batch}


def calibrated_probability(deep, prior, alpha):
    """Identical row-wise normalization for NumPy evaluation and Torch/ONNX inference."""
    if prior is None or prior.shape[-1] == 0:
        return deep
    prior = prior.clip(1e-6, 1.0)
    prior = prior / prior.sum(axis=1, keepdims=True)
    probability = alpha * deep + (1 - alpha) * prior
    return probability / probability.sum(axis=1, keepdims=True)
