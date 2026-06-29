"""Preprocessing pipeline that is fit on the training split only.

Responsibilities:
  * derive a reference wavenumber axis from the first train sample;
  * load + align + smooth + normalize every spectrum (SNV and min-max views);
  * fit band selection (chi2 / MI / PCA / none) on train;
  * fit NMF unmixing on train (non-negative, band-selected) -> abundances.

The fitted state is serializable so eval/visualization reuse the exact same
transforms (no data leakage).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..config import Config
from ..data.preprocess_spectrum import minmax, smooth_savgol, snv
from ..data.spectrum_io import align_to_reference, crop_range, read_spectrum_csv
from ..utils.logging import get_logger
from ..utils.paths import ensure_dir, resolve_path
from .band_selection import BandSelector
from .unmixing import SpectralUnmixer

logger = get_logger()

# Process-level cache of cropped (axis, intensity) keyed by absolute path so that
# repeated pipeline fits (e.g. multiple seeds) do not re-read large CSVs.
_RAW_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}


@dataclass
class SplitArrays:
    """Precomputed per-sample spectral features for one split."""

    spectrum: np.ndarray  # [N, K] network input (selected SNV or PCA proj)
    abundance: np.ndarray  # [N, n_components]
    sample_id: list[str] = field(default_factory=list)


class PreprocessPipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        sp = cfg.spectrum
        self.range_min = float(sp.range_min)
        self.range_max = float(sp.range_max)
        self.axis_candidates = list(sp.csv_axis_column_candidates)
        self.value_candidates = list(sp.csv_value_column_candidates)
        self.axis_tol = float(sp.get("axis_tolerance", 0.5))
        self.smooth_enabled = bool(sp.smoothing.enabled)
        self.window_length = int(sp.smoothing.window_length)
        self.polyorder = int(sp.smoothing.polyorder)

        self.bs_enabled = bool(cfg.band_selection.enabled)
        self.bs_method = cfg.band_selection.method
        self.top_k = int(cfg.band_selection.top_k)

        self.um_enabled = bool(cfg.unmixing.enabled)
        self.n_components = int(cfg.unmixing.n_components)
        self.um_max_iter = int(cfg.unmixing.get("max_iter", 500))

        self.seed = int(cfg.project.seed)

        self.reference_axis_: np.ndarray | None = None
        self.selected_wavenumbers_: np.ndarray | None = None
        self.band_selector_: BandSelector | None = None
        self.unmixer_: SpectralUnmixer | None = None
        self.n_interpolated_ = 0

    # ----- spectrum loading -------------------------------------------------
    def _read_cropped(self, path) -> tuple[np.ndarray, np.ndarray]:
        key = str(resolve_path(path))
        cached = _RAW_CACHE.get(key)
        if cached is not None:
            return cached
        axis, intensity = read_spectrum_csv(
            key, self.axis_candidates, self.value_candidates
        )
        axis, intensity = crop_range(axis, intensity, self.range_min, self.range_max)
        _RAW_CACHE[key] = (axis, intensity)
        return axis, intensity

    def _establish_reference(self, df: pd.DataFrame) -> None:
        axis, _ = self._read_cropped(df.iloc[0]["spectrum_path"])
        self.reference_axis_ = axis
        logger.info(
            "Reference axis: %d bands in [%.1f, %.1f] cm^-1",
            axis.shape[0],
            axis[0],
            axis[-1],
        )

    def _load_full(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Load all spectra in ``df`` -> (full_minmax, full_snv, sample_ids)."""
        assert self.reference_axis_ is not None
        rows_minmax = []
        rows_snv = []
        ids = []
        for _, row in df.iterrows():
            axis, intensity = self._read_cropped(row["spectrum_path"])
            intensity, interp = align_to_reference(
                axis, intensity, self.reference_axis_, tolerance=self.axis_tol
            )
            if interp:
                self.n_interpolated_ += 1
            if self.smooth_enabled:
                intensity = smooth_savgol(intensity, self.window_length, self.polyorder)
            rows_minmax.append(minmax(intensity))
            rows_snv.append(snv(intensity))
            ids.append(row["sample_id"])
        return np.asarray(rows_minmax), np.asarray(rows_snv), ids

    # ----- fit / transform --------------------------------------------------
    def fit(self, train_df: pd.DataFrame) -> "PreprocessPipeline":
        self._establish_reference(train_df)
        full_minmax, full_snv, _ = self._load_full(train_df)
        y = train_df["label_id"].to_numpy()

        # Band selection.
        method = self.bs_method if self.bs_enabled else "none"
        self.band_selector_ = BandSelector(
            method=method, top_k=self.top_k, seed=self.seed
        ).fit(full_minmax, y, x_snv=full_snv)

        if self.band_selector_.is_index_based and self.reference_axis_ is not None:
            idx = self.band_selector_.selected_indices_
            self.selected_wavenumbers_ = self.reference_axis_[idx]
        else:
            self.selected_wavenumbers_ = None

        # NMF unmixing on (band-selected when index-based) non-negative spectra.
        if self.um_enabled:
            if self.band_selector_.is_index_based:
                nmf_input = self.band_selector_.transform(full_minmax)
            else:
                nmf_input = full_minmax
            self.unmixer_ = SpectralUnmixer(
                n_components=self.n_components,
                max_iter=self.um_max_iter,
                seed=self.seed,
            ).fit(nmf_input)

        logger.info(
            "Pipeline fitted: band_method=%s, K=%d, nmf=%s(n=%d), interpolated=%d",
            method,
            self.band_selector_.output_dim,
            self.um_enabled,
            self.n_components,
            self.n_interpolated_,
        )
        return self

    def transform(self, df: pd.DataFrame) -> SplitArrays:
        assert self.band_selector_ is not None, "pipeline not fitted"
        full_minmax, full_snv, ids = self._load_full(df)

        if self.band_selector_.method == "pca":
            spectrum = self.band_selector_.transform(full_snv)
            nmf_input = full_minmax
        else:
            spectrum = self.band_selector_.transform(full_snv)
            nmf_input = self.band_selector_.transform(full_minmax)

        if self.um_enabled and self.unmixer_ is not None:
            abundance = self.unmixer_.transform(nmf_input)
        else:
            abundance = np.zeros((len(df), self.n_components), dtype=np.float64)

        return SplitArrays(
            spectrum=spectrum.astype(np.float32),
            abundance=abundance.astype(np.float32),
            sample_id=ids,
        )

    # ----- introspection ----------------------------------------------------
    @property
    def spectrum_dim(self) -> int:
        assert self.band_selector_ is not None
        return self.band_selector_.output_dim

    @property
    def abundance_dim(self) -> int:
        return self.n_components if self.um_enabled else 0

    # ----- persistence ------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        out = resolve_path(path)
        ensure_dir(out.parent)
        joblib.dump(self, out)
        return out

    @staticmethod
    def load(path: str | Path) -> "PreprocessPipeline":
        return joblib.load(resolve_path(path))
