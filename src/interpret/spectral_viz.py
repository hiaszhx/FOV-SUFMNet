"""Spectral interpretability: band importance, NMF bases/abundance, curves."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save_band_importance(
    full_axis: np.ndarray,
    scores: np.ndarray,
    selected_indices: np.ndarray,
    out_png: str | Path,
    out_csv: str | Path | None = None,
    dpi: int = 300,
) -> None:
    """Plot per-band importance scores and mark the selected bands."""
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(full_axis, scores, lw=0.6, color="steelblue", label="score")
    if selected_indices is not None and len(selected_indices) > 0:
        ax.scatter(
            full_axis[selected_indices],
            scores[selected_indices],
            s=4,
            color="crimson",
            label="selected",
        )
    ax.set_xlabel("Wavenumber (cm$^{-1}$)")
    ax.set_ylabel("Importance")
    ax.set_title("Band importance")
    ax.legend(fontsize=8)
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)

    if out_csv is not None and selected_indices is not None:
        df = pd.DataFrame(
            {
                "index": selected_indices,
                "wavenumber": full_axis[selected_indices],
                "score": scores[selected_indices],
            }
        )
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)


def save_band_attention(
    wavenumbers: np.ndarray,
    weights: np.ndarray,
    out_png: str | Path,
    out_csv: str | Path | None = None,
    dpi: int = 300,
) -> None:
    """Plot the learned band-attention weights over the selected bands."""
    fig, ax = plt.subplots(figsize=(8, 3))
    x = wavenumbers if wavenumbers is not None and len(wavenumbers) == len(weights) else np.arange(len(weights))
    ax.plot(x, weights, lw=0.7, color="purple")
    ax.fill_between(x, 0, weights, color="purple", alpha=0.2)
    ax.set_xlabel("Wavenumber (cm$^{-1}$)")
    ax.set_ylabel("Attention weight")
    ax.set_title("Learned band attention")
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)

    if out_csv is not None:
        pd.DataFrame({"wavenumber": x, "weight": weights}).to_csv(out_csv, index=False)


def save_endmembers(
    axis: np.ndarray,
    endmembers: np.ndarray,
    out_png: str | Path,
    dpi: int = 300,
) -> None:
    """Plot data-driven NMF spectral bases.

    The stored matrix is historically named ``endmembers`` for API
    compatibility, but the visualization deliberately avoids implying that
    these statistical components are physically calibrated pure endmembers.
    ``endmembers`` has shape ``[n_components, B]``.
    """
    fig, ax = plt.subplots(figsize=(8, 3))
    x = axis if axis is not None and len(axis) == endmembers.shape[1] else np.arange(endmembers.shape[1])
    for i, e in enumerate(endmembers):
        ax.plot(x, e, lw=0.8, label=f"basis {i+1}")
    ax.set_xlabel("Wavenumber (cm$^{-1}$)")
    ax.set_ylabel("Intensity")
    ax.set_title("Data-driven nonnegative spectral bases")
    ax.legend(fontsize=8)
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)


def save_abundance_bar(
    abundance: np.ndarray,
    out_png: str | Path,
    title: str = "NMF abundance",
    dpi: int = 300,
) -> None:
    """Bar chart of a single sample's abundance vector."""
    fig, ax = plt.subplots(figsize=(3, 3))
    idx = np.arange(len(abundance))
    ax.bar(idx, abundance, color="teal")
    ax.set_xticks(idx)
    ax.set_xticklabels([f"E{i+1}" for i in idx])
    ax.set_ylabel("Weight")
    ax.set_title(title)
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)


def save_spectrum_curve(
    axis: np.ndarray,
    spectrum: np.ndarray,
    out_png: str | Path,
    title: str = "Spectrum",
    dpi: int = 300,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 3))
    x = axis if axis is not None and len(axis) == len(spectrum) else np.arange(len(spectrum))
    ax.plot(x, spectrum, lw=0.7, color="darkorange")
    ax.set_xlabel("Wavenumber (cm$^{-1}$)")
    ax.set_ylabel("Intensity (a.u.)")
    ax.set_title(title)
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)
