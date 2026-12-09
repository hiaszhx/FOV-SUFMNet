"""Spectral band selection (fit on train only).

Methods: ``none``, ``pca``, ``chi2``, ``mutual_info``.

The ``learnable_attention`` / ``chi2_attention`` variants combine a band
pre-selector here with a learnable band-attention layer inside the spectral
encoder (see :mod:`src.models.band_attention`). For ``chi2_attention`` this
selector behaves like ``chi2``.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import chi2, mutual_info_classif
from .paired_intervals import METHODS as INTERVAL_METHODS, score_intervals


class BandSelector:
    """Fit-on-train band selector.

    For index-based methods (``chi2``, ``mutual_info``, ``none``) the transform
    slices the selected band indices. For ``pca`` it projects onto principal
    components (``top_k`` components).
    """

    def __init__(self, method: str = "chi2", top_k: int = 660, seed: int = 42):
        self.method = method
        self.top_k = int(top_k)
        self.seed = seed
        self.selected_indices_: np.ndarray | None = None
        self.scores_: np.ndarray | None = None
        self.pca_: PCA | None = None
        self.n_features_in_: int | None = None

    @property
    def is_index_based(self) -> bool:
        return self.method in ("none", "chi2", "mutual_info", "chi2_attention",
                               "learnable_attention") or self.method in INTERVAL_METHODS

    def fit(
        self,
        x_minmax: np.ndarray,
        y: np.ndarray,
        x_snv: np.ndarray | None = None,
        *, axis=None, roi_descriptors=None,
    ) -> "BandSelector":
        """Fit the selector.

        Args:
            x_minmax: ``[N, B]`` non-negative (min-max) spectra (chi2 needs >=0).
            y: ``[N]`` integer labels.
            x_snv: optional ``[N, B]`` SNV spectra used for PCA/MI when available.
        """
        n, b = x_minmax.shape
        self.n_features_in_ = b
        k = min(self.top_k, b)

        if self.method in ("none",):
            self.selected_indices_ = np.arange(b)
            self.scores_ = np.ones(b)
        elif self.method in ("chi2", "chi2_attention", "learnable_attention"):
            scores, _ = chi2(x_minmax, y)
            scores = np.nan_to_num(scores, nan=0.0)
            self.scores_ = scores
            self.selected_indices_ = np.sort(np.argsort(scores)[::-1][:k])
        elif self.method in INTERVAL_METHODS:
            if x_snv is None or axis is None or len(axis) != b or k < 1:
                raise ValueError("interval selection needs aligned SNV spectra, a native axis and a positive budget")
            (self.selected_indices_, self.scores_, self.interval_scores_,
             self.roi_permutation_) = score_intervals(x_snv, y, axis, k, self.seed, self.method, roi_descriptors)
        elif self.method == "mutual_info":
            feats = x_snv if x_snv is not None else x_minmax
            scores = mutual_info_classif(feats, y, random_state=self.seed)
            self.scores_ = scores
            self.selected_indices_ = np.sort(np.argsort(scores)[::-1][:k])
        elif self.method == "pca":
            feats = x_snv if x_snv is not None else x_minmax
            self.pca_ = PCA(n_components=min(k, n, b), random_state=self.seed)
            self.pca_.fit(feats)
            self.selected_indices_ = None
            self.scores_ = self.pca_.explained_variance_ratio_
        else:
            raise ValueError(f"unknown band selection method: {self.method}")
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Apply selection/projection. ``x`` shape ``[N, B]`` -> ``[N, K]``."""
        if self.method == "pca":
            assert self.pca_ is not None, "BandSelector not fitted"
            return self.pca_.transform(x)
        assert self.selected_indices_ is not None, "BandSelector not fitted"
        return x[:, self.selected_indices_]

    @property
    def output_dim(self) -> int:
        if self.method == "pca":
            assert self.pca_ is not None
            return self.pca_.n_components_
        assert self.selected_indices_ is not None
        return len(self.selected_indices_)
