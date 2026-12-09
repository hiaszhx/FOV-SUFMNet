"""Training-pair kernel evidence for a frozen standard-stream classifier."""
from dataclasses import dataclass

import numpy as np
from scipy.fft import dct
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.spatial.distance import cdist
from scipy.special import logsumexp, softmax
from sklearn.covariance import OAS

from .paired_intervals import WIDTH, within_class_shuffle


def window_shapes(spectra, indices, axis):
    """Remove a linear continuum separately within each selected native window."""
    spectra = np.asarray(spectra, dtype=np.float64)
    cuts = np.flatnonzero((np.diff(indices) != 1) | (np.diff(axis) > 3*np.median(np.diff(axis)))) + 1
    features = []
    for segment in np.split(np.arange(len(indices)), cuts):
        for start in range(0, len(segment), WIDTH):
            win = segment[start:start + WIDTH]
            if len(win) < 3:
                continue
            coord = axis[win] - np.mean(axis[win])
            local = spectra[:, win] - spectra[:, win].mean(axis=1, keepdims=True)
            residual = local - ((local @ coord) / (coord @ coord))[:, None] * coord
            features.append(dct(residual, norm="ortho", axis=1)[:, 2:9])
    if not features:
        raise ValueError("Spectral shape evidence requires at least one three-point native window")
    return np.column_stack(features)


def roi_power(image):
    """DC-free Fourier amplitudes of the central ROI, retaining direction and spatial scale."""
    roi = np.asarray(image, dtype=np.float64)[:, 0, 16:48, 16:48]
    taper = np.outer(np.hanning(32), np.hanning(32))
    centered = roi - (roi * taper).sum(axis=(1, 2), keepdims=True) / taper.sum()
    power = np.abs(np.fft.rfft2(centered * taper, axes=(-2, -1)))
    power[:, 0, 0] = 0
    power /= np.maximum(np.sqrt((power**2).sum(axis=(1, 2), keepdims=True)), 1e-10)
    return np.log1p(32 * power).reshape(len(roi), -1)


@dataclass
class ViewKernel:
    mean: np.ndarray
    scale: np.ndarray
    factor: np.ndarray | None
    bank: np.ndarray
    bandwidths: np.ndarray

    def coordinates(self, values):
        x = (np.asarray(values, dtype=np.float64) - self.mean) / self.scale
        if self.factor is not None:
            x = solve_triangular(self.factor, x.T, lower=True).T
        return x

    @classmethod
    def fit(cls, values, labels=None):
        values = np.asarray(values, dtype=np.float64)
        sd = values.std(axis=0)
        scale = np.maximum(sd, max(.1 * np.median(sd[sd > 0]) if np.any(sd > 0) else 0, 1e-9))
        view = cls(values.mean(axis=0), scale, None, None, None)
        x = view.coordinates(values)
        if labels is not None:
            deviations = x.copy()
            for label in np.unique(labels):
                mask = labels == label
                deviations[mask] -= x[mask].mean(axis=0)
            covariance = OAS(assume_centered=True).fit(deviations).covariance_
            view.factor = np.linalg.cholesky(covariance + 1e-6 * np.eye(len(covariance)))
        view.bank = view.coordinates(values)
        distances = cdist(view.bank, view.bank, metric="sqeuclidean")
        global_scale = np.median(distances[np.triu_indices(len(x), 1)])
        np.fill_diagonal(distances, np.inf)
        k = min(9, len(x) - 2)
        local_scale = np.median(np.partition(distances, k, axis=1)[:, k])
        view.bandwidths = np.maximum([local_scale, global_scale], 1e-9)
        return view

    def kernel(self, values):
        dist = cdist(self.coordinates(values), self.bank, metric="sqeuclidean")
        return sum(np.exp(-dist / bandwidth) for bandwidth in self.bandwidths) / len(self.bandwidths)


class PairedEvidence:
    def __init__(self, indices, axis, arm):
        self.indices = np.asarray(indices)
        self.axis = np.asarray(axis)
        self.arm = arm

    def views(self, spectrum, image, image_feature):
        values = {"raw": spectrum}
        if self.arm not in ("raw_joint", "raw_additive", "raw_shuffled"):
            values["shape"] = window_shapes(spectrum, self.indices, self.axis)
        if self.arm != "spectrum_only":
            values.update(appearance=image_feature, power=roi_power(image))
        return values

    def kernel(self, values):
        spec = self.kernels["raw"].kernel(values["raw"])
        if "shape" in values:
            spec = .5 * (spec + self.kernels["shape"].kernel(values["shape"]))
        if self.arm == "spectrum_only":
            return spec
        visual = .5 * (self.kernels["appearance"].kernel(values["appearance"])
                       + self.kernels["power"].kernel(values["power"]))
        if self.arm in ("additive", "raw_additive"):
            return .5 * (spec + visual)
        return (spec + visual + 2 * spec * visual) / 4

    def fit(self, spectrum, image, image_feature, labels):
        labels = np.asarray(labels, dtype=int)
        classes = np.unique(labels)
        if not np.array_equal(classes, np.arange(len(classes))) or len(classes) < 2:
            raise ValueError("Training requires examples from every configured class")
        values = self.views(spectrum, image, image_feature)
        if self.arm in ("shuffled", "raw_shuffled"):
            order = within_class_shuffle(labels, np.random.default_rng(42))
            for key in ("appearance", "power"):
                values[key] = values[key][order]
        self.kernels = {key: ViewKernel.fit(x, labels if key == "shape" else None) for key, x in values.items()}
        kernel = self.kernel(values)
        target = np.eye(len(classes))[labels]
        factor = cho_factor(kernel + .1 * np.eye(len(labels)), lower=True)
        self.coefficients = cho_solve(factor, target)
        diagonal = np.diag(cho_solve(factor, np.eye(len(labels))))
        leave_one_out = target - self.coefficients / diagonal[:, None]
        def loss(scale):
            logits = scale * leave_one_out
            return np.mean(logsumexp(logits, axis=1) - logits[np.arange(len(labels)), labels])
        self.scale = min((1, 2, 4, 8, 16), key=loss)
        self.beta = 0.
        return self

    def evidence(self, spectrum, image, image_feature):
        values = self.views(spectrum, image, image_feature)
        return self.scale * (self.kernel(values) @ self.coefficients)

    def probabilities(self, base, evidence):
        if self.beta == 0:
            return np.asarray(base).copy()
        return softmax((1 - self.beta) * np.log(np.clip(base, 1e-12, 1)) + self.beta * evidence, axis=1)
