"""Paper figures for held-out standard-stream predictions."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch

from ..train.datamodule import build_dataset
from ..models.spectral_encoder import continuous_band_segments


def decomposition_figure(cfg, model, pipeline, rows, folder):
    stem = model.spectral_encoder.phys_stem
    axis = pipeline.selected_wavenumbers_
    indices = pipeline.band_selector_.selected_indices_
    segments = continuous_band_segments(axis, indices)
    samples = rows.groupby("label_id", sort=True).head(1).sort_values("label_id")
    dataset = build_dataset(cfg, samples, pipeline, train=False)
    fig, axes = plt.subplots(3, len(samples), figsize=(9, 5.6), squeeze=False, sharex=True, sharey="row")
    raw = []
    orders = stem.orders.cpu().numpy()
    for col, (_, row) in enumerate(samples.iterrows()):
        x = dataset[col]["spectrum"].unsqueeze(0).to(stem.coefficients.device)
        with torch.no_grad():
            spectra = [s.flatten().cpu().numpy() for s in stem.decompose(x)]
        axes[0, col].set_title(row.label)
        raw.append(pd.DataFrame({"sample_id": row.sample_id, "wavenumber_cm_inv": axis,
            "native_index": indices, "degree": orders, "selected_snv": x.flatten().cpu().numpy(),
            "S0": spectra[0], "S1": spectra[1], "S2": spectra[2]}))
        for order, curve in enumerate(spectra):
            ax = axes[order, col]
            for segment in segments:
                if orders[segment[0]] >= order:
                    if order == 0:
                        ax.plot(axis[segment], raw[-1].selected_snv.to_numpy()[segment],
                                color="0.65", lw=1.6, label="Selected SNV" if segment[0] == 0 else None)
                    ax.plot(axis[segment], curve[segment], color=("#334c6d", "#287b73", "#a2582e")[order],
                            lw=0.8, marker=".", markersize=1.3,
                            label="Local smooth" if order == 0 and segment[0] == 0 else None)
            if order == 0 and col == 0:
                ax.legend(fontsize=7)
            if col == 0:
                ax.set_ylabel(["Intensity (SNV)", "Slope (SNV · cm)", "Curvature (SNV · cm²)"][order])
        axes[-1, col].set_xlabel("Wavenumber (cm⁻¹)")
    fig.tight_layout()
    fig.savefig(folder / "spectral_decomposition.png", dpi=300)
    plt.close(fig)
    pd.concat(raw).to_csv(folder / "spectral_decomposition.csv", index=False)


def gate_figure(frame, folder):
    # One prediction per physical sample for each coefficient; do not pool repeated seeds.
    records = []
    within_date = []
    pairs = [
        ("scr", "spectrum_weight", "Local SCR"),
        ("nmf_residual", "image_weight", "Relative NMF residual"),
        ("gradient_energy", "image_weight", "Central gradient energy"),
        ("concentration", "spectrum_weight", "Endmember contribution concentration"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.0), constrained_layout=True)
    for ax, (cue, weight, cue_label) in zip(axes.flat, pairs):
        for seed, group in frame.groupby("seed"):
            rho = spearmanr(group[cue], group[weight]).statistic
            records.append(dict(seed=seed, cue=cue, gate=weight, n=len(group), spearman_rho=rho))
            for date, subset in group.groupby("scene_id"):
                within_date.append(dict(seed=seed, date=date, cue=cue, gate=weight, n=len(subset),
                                    spearman_rho=spearmanr(subset[cue], subset[weight]).statistic))
            if seed == 42:
                for date, subset in group.groupby("scene_id"):
                    ax.scatter(subset[cue], subset[weight], label=str(date), s=12, alpha=.65)
                ax.set_title(f"Spearman ρ = {rho:.3f}")
        ax.set_xlabel(cue_label)
        ax.set_ylabel("Spectral gate weight" if weight == "spectrum_weight" else "Image gate weight")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=6, title="Held-out date", fontsize=8)
    fig.savefig(folder / "gate_reliability.png", dpi=300)
    plt.close(fig)
    pd.DataFrame(within_date).to_csv(folder / "gate_correlations_by_date.csv", index=False)
    return pd.DataFrame(records)
