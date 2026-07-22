"""Train-only augmentation for the image ROI and the spectrum.

Augmentations are intentionally mild (targets are small) and are applied only to
training samples; val/test never receive random augmentation.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..config import Config


class ImageAugmenter:
    """Mild geometric + photometric augmentation on a 2D ROI array."""

    def __init__(self, cfg: Config):
        a = cfg.augmentation.image
        self.enabled = bool(a.enabled)
        self.shift = int(a.random_shift_pixels)
        self.rot = float(a.random_rotation_deg)
        self.scale_min = float(a.random_scale_min)
        self.scale_max = float(a.random_scale_max)
        self.brightness_contrast = bool(a.brightness_contrast)
        self.gaussian_noise = bool(a.gaussian_noise)
        self.gaussian_blur = bool(a.gaussian_blur)

    def __call__(self, roi: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return roi
        img = roi.astype(np.float32)
        h, w = img.shape

        angle = np.random.uniform(-self.rot, self.rot)
        scale = np.random.uniform(self.scale_min, self.scale_max)
        tx = np.random.randint(-self.shift, self.shift + 1) if self.shift > 0 else 0
        ty = np.random.randint(-self.shift, self.shift + 1) if self.shift > 0 else 0
        center = (w / 2.0, h / 2.0)
        M = cv2.getRotationMatrix2D(center, angle, scale)
        M[0, 2] += tx
        M[1, 2] += ty
        img = cv2.warpAffine(
            img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
        )

        if self.brightness_contrast:
            contrast = np.random.uniform(0.9, 1.1)
            brightness = np.random.uniform(-0.05, 0.05) * (img.std() + 1e-6)
            img = img * contrast + brightness

        if self.gaussian_blur and np.random.rand() < 0.3:
            img = cv2.GaussianBlur(img, (3, 3), sigmaX=0.5)

        if self.gaussian_noise:
            noise = np.random.normal(0, 0.02 * (img.std() + 1e-6), img.shape)
            img = img + noise.astype(np.float32)

        return img.astype(np.float32)


class SpectrumAugmenter:
    """Mild augmentation on a 1D (band-selected) spectrum vector."""

    def __init__(self, cfg: Config):
        a = cfg.augmentation.spectrum
        self.enabled = bool(a.enabled)
        self.noise_std = float(a.gaussian_noise_std)
        self.amp_min = float(a.amplitude_scale_min)
        self.amp_max = float(a.amplitude_scale_max)
        self.baseline_std = float(a.baseline_shift_std)
        self.axis_jitter = int(a.axis_jitter_points)

    def __call__(self, spec: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return spec
        x = spec.astype(np.float32).copy()

        x = x * np.random.uniform(self.amp_min, self.amp_max)
        if self.baseline_std > 0:
            x = x + np.random.normal(0, self.baseline_std)
        if self.noise_std > 0:
            x = x + np.random.normal(0, self.noise_std, size=x.shape).astype(np.float32)
        if self.axis_jitter > 0:
            shift = np.random.randint(-self.axis_jitter, self.axis_jitter + 1)
            if shift != 0:
                x = np.roll(x, shift)
        return x.astype(np.float32)


def build_augmenters(cfg: Config):
    """Return ``(image_augmenter, spectrum_augmenter)`` or ``(None, None)``."""
    img_aug = ImageAugmenter(cfg) if bool(cfg.augmentation.image.enabled) else None
    spec_aug = SpectrumAugmenter(cfg) if bool(cfg.augmentation.spectrum.enabled) else None
    return img_aug, spec_aug
