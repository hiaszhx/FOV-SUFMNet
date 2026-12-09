"""Spectral unmixing via NMF (fit on train only).

NMF requires non-negative inputs, so the min-max spectrum view is used. The
abundance vector ``A`` (one weight per endmember) is the per-sample feature
appended to the spectral branch. Endmembers ``E`` are stored for visualization.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import NMF
from scipy.optimize import nnls


def reconstruction_cues(x: np.ndarray, abundance: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Relative residual and largest scale-invariant endmember contribution."""
    residual = np.linalg.norm(x - abundance @ basis, axis=1) / (np.linalg.norm(x, axis=1) + 1e-8)
    contribution = abundance * np.linalg.norm(basis, axis=1)
    concentration = contribution.max(axis=1) / np.maximum(contribution.sum(axis=1), 1e-12)
    return np.column_stack((residual, concentration)).astype(np.float32)


class SpectralUnmixer:
    """Thin wrapper around scikit-learn NMF with stored endmembers."""

    def __init__(self, n_components: int = 3, max_iter: int = 500, seed: int = 42):
        self.n_components = int(n_components)
        self.max_iter = int(max_iter)
        self.seed = seed
        self.nmf_: NMF | None = None
        self.endmembers_: np.ndarray | None = None  # [n_components, B]

    def fit(self, x_nonneg: np.ndarray) -> "SpectralUnmixer":
        """Fit NMF on ``[N, B]`` non-negative (min-max) train spectra."""
        x = np.clip(x_nonneg.astype(np.float64), 0.0, None)
        self.nmf_ = NMF(
            n_components=self.n_components,
            init="nndsvda",
            max_iter=self.max_iter,
            random_state=self.seed,
        )
        self.nmf_.fit(x)
        self.endmembers_ = self.nmf_.components_  # [n_components, B]
        return self

    def transform(self, x_nonneg: np.ndarray) -> np.ndarray:
        """Return abundances ``[N, n_components]`` for given spectra."""
        assert self.nmf_ is not None, "SpectralUnmixer not fitted"
        x = np.clip(x_nonneg.astype(np.float64), 0.0, None)
        # Fixed-basis coefficients must not depend on companion samples or the
        # stopping criterion of a joint batch optimization. Solve each convex
        # non-negative least-squares problem independently (no refitting E).
        basis = np.asarray(self.nmf_.components_, dtype=np.float64).T
        if len(x) == 0:
            return np.empty((0, self.n_components), dtype=np.float64)
        return np.stack([nnls(basis, row, maxiter=max(30, 10 * self.n_components))[0]
                         for row in x])

    def reconstruct(self, abundance: np.ndarray) -> np.ndarray:
        """Reconstruct spectra ``X_hat = A @ E``."""
        assert self.endmembers_ is not None, "SpectralUnmixer not fitted"
        return abundance @ self.endmembers_
