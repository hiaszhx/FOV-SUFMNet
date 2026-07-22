"""Spectrum preprocessing: smoothing and normalization views.

Two normalized views are produced:
  * SNV (standard normal variate) -> network input (can be negative).
  * min-max in [0, 1] -> non-negative input required by chi2 / NMF.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter


def smooth_savgol(
    intensity: np.ndarray,
    window_length: int = 11,
    polyorder: int = 3,
) -> np.ndarray:
    """Savitzky-Golay smoothing with safe parameter adjustment.

    Ensures the window is odd, not larger than the signal, and strictly greater
    than ``polyorder``.
    """
    n = intensity.shape[-1]
    wl = int(window_length)
    if wl > n:
        wl = n if n % 2 == 1 else n - 1
    if wl % 2 == 0:
        wl -= 1
    if wl <= polyorder:
        # Cannot smooth meaningfully; return as-is.
        return intensity.astype(np.float64)
    if wl < 3:
        return intensity.astype(np.float64)
    return savgol_filter(intensity, window_length=wl, polyorder=polyorder).astype(
        np.float64
    )


def snv(intensity: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Standard Normal Variate transform: ``(x - mean) / (std + eps)``."""
    x = intensity.astype(np.float64)
    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True)
    return (x - mean) / (std + eps)


def minmax(intensity: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Min-max normalize to ``[0, 1]`` (non-negative, for chi2 / NMF)."""
    x = intensity.astype(np.float64)
    lo = x.min(axis=-1, keepdims=True)
    hi = x.max(axis=-1, keepdims=True)
    return (x - lo) / (hi - lo + eps)


def preprocess_spectrum(
    intensity: np.ndarray,
    smoothing_enabled: bool = True,
    window_length: int = 11,
    polyorder: int = 3,
) -> dict[str, np.ndarray]:
    """Run the full per-sample preprocessing.

    Returns a dict with keys:
      * ``smoothed``: smoothed raw intensity
      * ``snv``: SNV view (network input)
      * ``minmax``: min-max non-negative view (chi2 / NMF input)
    """
    sig = intensity.astype(np.float64)
    if smoothing_enabled:
        sig = smooth_savgol(sig, window_length=window_length, polyorder=polyorder)
    return {
        "smoothed": sig,
        "snv": snv(sig),
        "minmax": minmax(sig),
    }
