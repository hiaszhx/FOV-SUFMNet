"""Paired infrared ROI + single-point spectrum dataset.

Spectral features (band-selected SNV vector + NMF abundance) are precomputed by
:class:`src.features.pipeline.PreprocessPipeline` and passed in as arrays aligned
to ``df`` row order. Images are loaded lazily so per-epoch augmentation can be
applied to the image branch.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import cv2
from torch.utils.data import Dataset

from ..config import Config
from ..utils.paths import resolve_path
from .image_io import load_grayscale, crop_center_roi, normalize_image, resize_image


class PairedInfraredSpectralDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        spectrum: np.ndarray,
        abundance: np.ndarray,
        spectral_prior: np.ndarray | None,
        cfg: Config,
        train: bool = False,
        image_augmenter=None,
        spectrum_augmenter=None,
        roi_size: int | None = None,
        spectral_phys_cues: np.ndarray | None = None,
    ):
        assert len(df) == len(spectrum) == len(abundance), "row count mismatch"
        self.df = df.reset_index(drop=True)
        self.spectrum = spectrum.astype(np.float32)
        self.abundance = abundance.astype(np.float32)
        if spectral_prior is None:
            spectral_prior = np.zeros((len(df), 0), dtype=np.float32)
        self.spectral_prior = spectral_prior.astype(np.float32)
        self.spectral_phys_cues = spectral_phys_cues
        self.cfg = cfg
        self.roi_cache = {} if cfg.get("train", {}).get("cache_rois", False) else None
        self.train = train
        self.image_augmenter = image_augmenter
        self.spectrum_augmenter = spectrum_augmenter

        img_cfg = cfg.image
        self.roi_size = int(roi_size if roi_size is not None else img_cfg.roi_size)
        self.resize_to = int(img_cfg.resize_to)
        self.normalize = img_cfg.normalize
        self.max_pair_delta_ms = float(cfg.data.get("max_pair_time_delta_ms", 100.0))
        self.multi_scale_enabled = bool(img_cfg.get("multi_scale_enabled", False))
        self.local_contrast_enabled = bool(
            img_cfg.get("local_contrast_enabled", False)
        )
        self.local_contrast_sigmas = [
            float(v) for v in img_cfg.get("local_contrast_sigmas", [1.5, 3.0, 6.0])
        ]
        sizes = img_cfg.get("multi_scale_sizes", [self.roi_size])
        self.multi_scale_sizes = [int(s) for s in sizes]
        if self.roi_size not in self.multi_scale_sizes:
            self.multi_scale_sizes.insert(0, self.roi_size)

    def __len__(self) -> int:
        return len(self.df)

    @staticmethod
    def _image_stats(roi: np.ndarray) -> np.ndarray:
        x = roi.astype(np.float32) / 255.0
        qs = np.percentile(x, [25, 50, 75, 90, 95, 99])
        stats = np.asarray(
            [x.mean(), x.std(), x.min(), x.max(), *qs],
            dtype=np.float32,
        )
        return stats

    def _load_image(self, path) -> tuple[np.ndarray, np.ndarray]:
        if not self.multi_scale_enabled:
            main_roi = self.roi_cache.get(path) if self.roi_cache is not None else None
            if main_roi is None:
                main_roi = crop_center_roi(load_grayscale(resolve_path(path)), roi_size=self.roi_size)
                if self.roi_cache is not None:
                    self.roi_cache[path] = main_roi
            if self.train and self.image_augmenter is not None:
                main_roi = self.image_augmenter(main_roi)
            main_roi = resize_image(main_roi, self.resize_to)
            stats = self._image_stats(main_roi)
            roi_norm = normalize_image(main_roi, method=self.normalize)
            channels = [roi_norm]
            channels.extend(self._local_contrast_channels(main_roi))
            return np.stack(channels, axis=0), stats

        # Apply one coherent augmentation in the largest physical FOV, then
        # derive all nested views from it. Independent random transforms per
        # channel would destroy the pixel correspondence between FOV scales.
        outer_size = max(self.multi_scale_sizes)
        outer_roi = crop_center_roi(load_grayscale(resolve_path(path)), roi_size=outer_size)
        if self.train and self.image_augmenter is not None:
            outer_roi = self.image_augmenter(outer_roi)

        channels = []
        for size in self.multi_scale_sizes:
            if size == outer_size:
                roi = outer_roi
            else:
                roi = crop_center_roi(outer_roi, roi_size=size)
            roi = resize_image(roi, self.resize_to)
            channels.append(normalize_image(roi, method=self.normalize))
        main_resized = resize_image(
            crop_center_roi(outer_roi, roi_size=self.roi_size), self.resize_to
        )
        stats = self._image_stats(main_resized)
        channels.extend(self._local_contrast_channels(main_resized))
        return np.stack(channels, axis=0), stats

    def _local_contrast_channels(self, roi: np.ndarray) -> list[np.ndarray]:
        if not self.local_contrast_enabled:
            return []
        image = roi.astype(np.float32)
        channels = []
        for sigma in self.local_contrast_sigmas:
            smooth = cv2.GaussianBlur(
                image,
                ksize=(0, 0),
                sigmaX=max(float(sigma), 1e-3),
                sigmaY=max(float(sigma), 1e-3),
                borderType=cv2.BORDER_REFLECT,
            )
            channels.append(normalize_image(image - smooth, method="zscore"))
        return channels

    def _context_features(self, row: pd.Series) -> np.ndarray:
        distance = pd.to_numeric(row.get("distance", 0.0), errors="coerce")
        angle = pd.to_numeric(row.get("angle", 0.0), errors="coerce")
        pair_delta = pd.to_numeric(row.get("pair_delta_ms", 0.0), errors="coerce")
        distance = 0.0 if pd.isna(distance) else float(distance)
        angle = 0.0 if pd.isna(angle) else float(angle)
        pair_delta = 0.0 if pd.isna(pair_delta) else float(pair_delta)
        angle_rad = np.deg2rad(angle)
        is_nearest = 1.0 if str(row.get("pair_mode", "exact")) == "nearest_timestamp" else 0.0
        return np.asarray(
            [
                distance / 1000.0,
                np.sin(angle_rad),
                np.cos(angle_rad),
                pair_delta / max(self.max_pair_delta_ms, 1.0),
                is_nearest,
            ],
            dtype=np.float32,
        )

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        roi, stats = self._load_image(row["image_path"])
        image = torch.from_numpy(np.ascontiguousarray(roi)).float()  # [C, H, W]
        image_stats = torch.from_numpy(np.ascontiguousarray(stats)).float()

        spec = self.spectrum[idx]
        if self.train and self.spectrum_augmenter is not None:
            spec = self.spectrum_augmenter(spec)
        spectrum = torch.from_numpy(np.ascontiguousarray(spec)).unsqueeze(0).float()  # [1, K]

        abundance = torch.from_numpy(np.ascontiguousarray(self.abundance[idx])).float()
        spectral_prior = torch.from_numpy(
            np.ascontiguousarray(self.spectral_prior[idx])
        ).float()
        context = torch.from_numpy(self._context_features(row)).float()
        label = torch.tensor(int(row["label_id"]), dtype=torch.long)

        return {
            **({"spectral_phys_cues": torch.from_numpy(self.spectral_phys_cues[idx])}
               if self.spectral_phys_cues is not None else {}),
            "image": image,
            "image_stats": image_stats,
            "context": context,
            "spectrum": spectrum,
            "abundance": abundance,
            "spectral_prior": spectral_prior,
            "label": label,
            "sample_id": str(row["sample_id"]),
            "image_path": str(row["image_path"]),
            "spectrum_path": str(row["spectrum_path"]),
        }
