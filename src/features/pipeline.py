"""Preprocessing pipeline that is fit on the training split only.

Responsibilities:
  * derive a reference wavenumber axis from the first train sample;
  * load + align + smooth + normalize every spectrum (SNV and min-max views);
  * fit band selection (chi2 / MI / PCA / none) on train;
  * fit NMF unmixing on train (non-negative, band-selected) -> abundances;
  * fit an optional train-only spectral prior, optionally conditioned on
    acquisition metadata.

The fitted state is serializable so eval/visualization reuse the exact same
transforms (no data leakage).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold

from ..config import Config
from ..data.preprocess_spectrum import minmax, smooth_savgol, snv
from ..data.spectrum_io import align_to_reference, crop_range, read_spectrum_csv
from ..utils.logging import get_logger
from ..utils.paths import ensure_dir, resolve_path
from .band_selection import BandSelector
from .paired_intervals import roi_descriptor
from .unmixing import SpectralUnmixer, reconstruction_cues

logger = get_logger()

# Process-level cache of cropped (axis, intensity) keyed by absolute path so that
# repeated pipeline fits (e.g. multiple seeds) do not re-read large CSVs.
_RAW_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}


@dataclass
class SplitArrays:
    """Precomputed per-sample spectral features for one split."""

    spectrum: np.ndarray  # [N, K] network input (selected SNV or PCA proj)
    abundance: np.ndarray  # [N, n_components]
    spectral_prior: np.ndarray  # [N, num_classes] train-only spectral prior probabilities
    sample_id: list[str] = field(default_factory=list)
    spectral_phys_cues: np.ndarray | None = None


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

        prior_cfg = cfg.get("spectral_prior", {})
        model_cfg = cfg.get("model", {})
        self.prior_enabled = bool(prior_cfg.get("enabled", False)) and bool(
            model_cfg.get("use_spectral_prior", False)
        )
        self.prior_method = str(prior_cfg.get("method", "extra_trees")).lower()
        self.prior_n_estimators = int(prior_cfg.get("n_estimators", 800))
        self.prior_n_jobs = int(prior_cfg.get("n_jobs", 1))
        self.prior_max_features = prior_cfg.get("max_features", "sqrt")
        self.prior_cv_folds = int(prior_cfg.get("cv_folds", 5))
        self.prior_use_abundance = bool(prior_cfg.get("use_abundance", True))
        self.prior_use_context = bool(prior_cfg.get("use_context", False))
        self.max_pair_delta_ms = float(cfg.data.get("max_pair_time_delta_ms", 100.0))
        self.num_classes = int(cfg.data.num_classes)

        self.seed = int(cfg.project.seed)

        self.reference_axis_: np.ndarray | None = None
        self.selected_wavenumbers_: np.ndarray | None = None
        self.band_selector_: BandSelector | None = None
        self.unmixer_: SpectralUnmixer | None = None
        self.spectral_prior_: ExtraTreesClassifier | None = None
        self.spectral_prior_oof_: dict[str, np.ndarray] = {}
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
        descriptors = None
        if method in ("roi_interval", "roi_interval_shuffled"):
            descriptors = np.stack([roi_descriptor(path, int(self.cfg.image.roi_size))
                                    for path in train_df.image_path])
        self.band_selector_ = BandSelector(
            method=method, top_k=self.top_k, seed=self.seed
        ).fit(full_minmax, y, x_snv=full_snv, axis=self.reference_axis_, roi_descriptors=descriptors)

        if self.band_selector_.is_index_based and self.reference_axis_ is not None:
            idx = self.band_selector_.selected_indices_
            self.selected_wavenumbers_ = self.reference_axis_[idx]
        else:
            self.selected_wavenumbers_ = None

        # NMF unmixing on (band-selected when index-based) non-negative spectra.
        train_abundance = np.zeros((len(train_df), self.n_components), dtype=np.float64)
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
            train_abundance = self.unmixer_.transform(nmf_input)

        train_spectrum = self.band_selector_.transform(full_snv)
        if self.prior_enabled:
            prior_x = self._prior_features(train_spectrum, train_abundance, train_df)
            self._fit_spectral_prior(prior_x, y, train_df["sample_id"].astype(str).tolist())

        logger.info(
            "Pipeline fitted: band_method=%s, K=%d, nmf=%s(n=%d), prior=%s, interpolated=%d",
            method,
            self.band_selector_.output_dim,
            self.um_enabled,
            self.n_components,
            self.prior_enabled,
            self.n_interpolated_,
        )
        return self

    def transform(self, df: pd.DataFrame, *, training: bool = False,
                  physical_cues: bool = False) -> SplitArrays:
        """Transform observations with fixed assets; request NMF cues for a physics-gated consumer."""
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

        spectral_prior = self._transform_spectral_prior(spectrum, abundance, ids, df, training)
        cues = None
        if physical_cues:
            if self.unmixer_ is None:
                raise ValueError("physical reliability cues require a fitted NMF basis")
            cues = reconstruction_cues(nmf_input, abundance, self.unmixer_.endmembers_)

        return SplitArrays(
            spectrum=spectrum.astype(np.float32),
            abundance=abundance.astype(np.float32),
            spectral_prior=spectral_prior.astype(np.float32),
            sample_id=ids,
            spectral_phys_cues=cues,
        )

    def _prior_features(
        self,
        spectrum: np.ndarray,
        abundance: np.ndarray,
        df: pd.DataFrame | None = None,
    ) -> np.ndarray:
        blocks = [spectrum]
        if self.prior_use_abundance and abundance.size:
            blocks.append(abundance)
        if self.prior_use_context:
            if df is None:
                raise ValueError("spectral_prior.use_context requires metadata rows")
            blocks.append(self._prior_context_features(df))
        return np.concatenate(blocks, axis=1) if len(blocks) > 1 else spectrum

    def _prior_context_features(self, df: pd.DataFrame) -> np.ndarray:
        def numeric_column(name: str) -> pd.Series:
            if name in df:
                raw = df[name]
            else:
                raw = pd.Series(0.0, index=df.index)
            return pd.to_numeric(raw, errors="coerce").fillna(0.0)

        distance = numeric_column("distance")
        angle = numeric_column("angle")
        pair_delta = numeric_column("pair_delta_ms")
        angle_rad = np.deg2rad(angle.to_numpy(dtype=np.float64))
        is_nearest = (
            df.get("pair_mode", pd.Series(["exact"] * len(df), index=df.index))
            .astype(str)
            .eq("nearest_timestamp")
            .to_numpy(dtype=np.float64)
        )
        return np.column_stack(
            [
                distance.to_numpy(dtype=np.float64) / 1000.0,
                np.sin(angle_rad),
                np.cos(angle_rad),
                pair_delta.to_numpy(dtype=np.float64) / max(self.max_pair_delta_ms, 1.0),
                is_nearest,
            ]
        )

    def _make_prior_model(self, seed: int) -> ExtraTreesClassifier:
        if self.prior_method != "extra_trees":
            raise ValueError(f"unknown spectral_prior method: {self.prior_method}")
        return ExtraTreesClassifier(
            n_estimators=self.prior_n_estimators,
            max_features=self.prior_max_features,
            n_jobs=self.prior_n_jobs,
            class_weight="balanced",
            random_state=seed,
        )

    def _fit_spectral_prior(self, x: np.ndarray, y: np.ndarray, sample_ids: list[str]) -> None:
        counts = np.bincount(y, minlength=self.num_classes)
        min_count = int(counts[counts > 0].min()) if counts.any() else 0
        n_splits = min(self.prior_cv_folds, min_count)
        oof = np.zeros((len(y), self.num_classes), dtype=np.float64)

        if n_splits >= 2:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
            for fold, (tr_idx, va_idx) in enumerate(skf.split(x, y)):
                fold_model = self._make_prior_model(self.seed + fold + 1)
                fold_model.fit(x[tr_idx], y[tr_idx])
                oof[va_idx] = self._aligned_prior_proba(fold_model, x[va_idx])
        else:
            logger.warning("Not enough samples for spectral prior OOF; using fitted probabilities.")

        self.spectral_prior_ = self._make_prior_model(self.seed)
        self.spectral_prior_.fit(x, y)
        if n_splits < 2:
            oof = self._aligned_prior_proba(self.spectral_prior_, x)

        self.spectral_prior_oof_ = {
            sid: oof[i].astype(np.float32) for i, sid in enumerate(sample_ids)
        }
        logger.info(
            "Spectral prior fitted: %s, trees=%d, oof_folds=%d",
            self.prior_method,
            self.prior_n_estimators,
            max(n_splits, 0),
        )

    def _aligned_prior_proba(self, model: ExtraTreesClassifier, x: np.ndarray) -> np.ndarray:
        proba = np.zeros((x.shape[0], self.num_classes), dtype=np.float64)
        raw = model.predict_proba(x)
        for raw_col, cls in enumerate(model.classes_):
            proba[:, int(cls)] = raw[:, raw_col]
        return proba

    def _transform_spectral_prior(
        self,
        spectrum: np.ndarray,
        abundance: np.ndarray,
        sample_ids: list[str],
        df: pd.DataFrame,
        training: bool,
    ) -> np.ndarray:
        if not self.prior_enabled:
            return np.zeros((len(sample_ids), 0), dtype=np.float64)
        assert self.spectral_prior_ is not None, "spectral prior not fitted"

        if training:
            return np.asarray([self.spectral_prior_oof_[str(sid)] for sid in sample_ids])
        x = self._prior_features(spectrum, abundance, df)
        return self._aligned_prior_proba(self.spectral_prior_, x)

    # ----- introspection ----------------------------------------------------
    @property
    def spectrum_dim(self) -> int:
        assert self.band_selector_ is not None
        return self.band_selector_.output_dim

    @property
    def abundance_dim(self) -> int:
        return self.n_components if self.um_enabled else 0

    @property
    def spectral_prior_dim(self) -> int:
        return self.num_classes if self.prior_enabled else 0

    # ----- persistence ------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        out = resolve_path(path)
        ensure_dir(out.parent)
        joblib.dump(self, out)
        return out

    @staticmethod
    def load(path: str | Path) -> "PreprocessPipeline":
        return joblib.load(resolve_path(path))
