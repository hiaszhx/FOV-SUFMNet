"""Infrared image IO, center-ROI cropping and normalization."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def load_grayscale(path: str | Path) -> np.ndarray:
    """Load an image as a 2D float32 grayscale array ``[H, W]``.

    Some infrared frames carry an instrument sidebar; we keep the full frame
    here because cropping happens around the center via :func:`crop_center_roi`.
    """
    img = Image.open(path)
    if img.mode != "L":
        img = img.convert("L")
    arr = np.asarray(img, dtype=np.float32)
    return arr


def crop_center_roi(image: np.ndarray, roi_size: int = 58) -> np.ndarray:
    """Crop a square ``roi_size`` x ``roi_size`` region from the image center.

    Args:
        image: ``[H, W]`` array.
        roi_size: side length of the square ROI.

    Returns:
        ``[roi_size, roi_size]`` array. If the requested ROI exceeds the image
        bounds it is clamped and zero-padded so the output shape is exact.
    """
    if image.ndim != 2:
        raise ValueError(f"expected 2D image, got shape {image.shape}")
    h, w = image.shape
    cx, cy = w // 2, h // 2
    x1 = cx - roi_size // 2
    y1 = cy - roi_size // 2
    x2 = x1 + roi_size
    y2 = y1 + roi_size

    out = np.zeros((roi_size, roi_size), dtype=image.dtype)
    # Source region clamped to valid bounds.
    sx1, sy1 = max(x1, 0), max(y1, 0)
    sx2, sy2 = min(x2, w), min(y2, h)
    # Destination offsets.
    dx1, dy1 = sx1 - x1, sy1 - y1
    dx2, dy2 = dx1 + (sx2 - sx1), dy1 + (sy2 - sy1)
    out[dy1:dy2, dx1:dx2] = image[sy1:sy2, sx1:sx2]
    return out


def resize_image(image: np.ndarray, size: int) -> np.ndarray:
    """Resize a 2D array to ``size`` x ``size`` using bilinear interpolation."""
    if image.shape[0] == size and image.shape[1] == size:
        return image.astype(np.float32)
    pil = Image.fromarray(image.astype(np.float32), mode="F")
    pil = pil.resize((size, size), resample=Image.BILINEAR)
    return np.asarray(pil, dtype=np.float32)


def normalize_image(image: np.ndarray, method: str = "zscore", eps: float = 1e-6) -> np.ndarray:
    """Per-image normalization."""
    img = image.astype(np.float32)
    if method == "zscore":
        mean = img.mean()
        std = img.std()
        return (img - mean) / (std + eps)
    if method == "minmax":
        lo, hi = img.min(), img.max()
        return (img - lo) / (hi - lo + eps)
    if method in ("none", None):
        return img
    raise ValueError(f"unknown image normalize method: {method}")


def load_roi(
    path: str | Path,
    roi_size: int = 58,
    resize_to: int = 64,
    normalize: str = "zscore",
) -> np.ndarray:
    """Full image-branch preprocessing: load -> center ROI -> resize -> normalize.

    Returns a ``[resize_to, resize_to]`` float32 array.
    """
    img = load_grayscale(path)
    roi = crop_center_roi(img, roi_size=roi_size)
    roi = resize_image(roi, resize_to)
    roi = normalize_image(roi, method=normalize)
    return roi
