"""Single-point spectrum CSV IO, axis cropping and reference-axis alignment.

The CSV columns are typically ``SampleWave,SampleDN``. Per project convention,
``SampleWave`` is treated as a *wavenumber* axis (cm^-1), not wavelength.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _pick_column(columns, candidates) -> str | None:
    lower_map = {str(c).lower(): c for c in columns}
    for cand in candidates:
        if str(cand).lower() in lower_map:
            return lower_map[str(cand).lower()]
    return None


def read_spectrum_csv(
    path: str | Path,
    axis_candidates,
    value_candidates,
) -> tuple[np.ndarray, np.ndarray]:
    """Read a spectrum CSV and return ``(wavenumber, intensity)`` sorted by axis.

    Falls back to the first two columns if named candidates are not found.
    """
    df = pd.read_csv(path)
    axis_col = _pick_column(df.columns, axis_candidates)
    value_col = _pick_column(df.columns, value_candidates)
    if axis_col is None or value_col is None:
        if df.shape[1] < 2:
            raise ValueError(f"{path}: expected >=2 columns, got {df.shape[1]}")
        axis_col = df.columns[0] if axis_col is None else axis_col
        value_col = df.columns[1] if value_col is None else value_col

    axis = df[axis_col].to_numpy(dtype=np.float64)
    intensity = df[value_col].to_numpy(dtype=np.float64)
    finite = np.isfinite(axis) & np.isfinite(intensity)
    axis, intensity = axis[finite], intensity[finite]

    order = np.argsort(axis)
    axis = axis[order]
    intensity = intensity[order]
    return axis, intensity


def crop_range(
    axis: np.ndarray,
    intensity: np.ndarray,
    range_min: float,
    range_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Restrict the spectrum to ``[range_min, range_max]`` (inclusive)."""
    mask = (axis >= range_min) & (axis <= range_max)
    if np.count_nonzero(mask) < 2:
        raise ValueError(f"insufficient spectral points inside [{range_min}, {range_max}]")
    return axis[mask], intensity[mask]


def align_to_reference(
    axis: np.ndarray,
    intensity: np.ndarray,
    reference_axis: np.ndarray,
    tolerance: float = 0.5,
) -> tuple[np.ndarray, bool]:
    """Align an intensity vector to ``reference_axis``.

    If the sample axis already matches the reference (same length and within
    ``tolerance``), the intensity is returned unchanged. Otherwise it is linearly
    interpolated onto the reference axis (length preserved, ~16000, NOT 1024).

    Returns ``(aligned_intensity, was_interpolated)``.
    """
    if axis.shape[0] == reference_axis.shape[0] and np.allclose(
        axis, reference_axis, atol=tolerance
    ):
        return intensity.astype(np.float64), False
    if axis[0] > reference_axis[0] + tolerance or axis[-1] < reference_axis[-1] - tolerance:
        raise ValueError("spectrum does not cover the training reference range")
    aligned = np.interp(reference_axis, axis, intensity)
    return aligned.astype(np.float64), True


def load_spectrum(
    path: str | Path,
    axis_candidates,
    value_candidates,
    range_min: float,
    range_max: float,
    reference_axis: np.ndarray | None = None,
    tolerance: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Load + crop a spectrum, optionally aligning to a reference axis.

    Returns ``(axis, intensity, was_interpolated)`` where ``axis`` is the
    cropped axis (or the reference axis if alignment happened).
    """
    axis, intensity = read_spectrum_csv(path, axis_candidates, value_candidates)
    axis, intensity = crop_range(axis, intensity, range_min, range_max)
    if reference_axis is None:
        return axis, intensity, False
    aligned, interp = align_to_reference(axis, intensity, reference_axis, tolerance)
    return reference_axis, aligned, interp
