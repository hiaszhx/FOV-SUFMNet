"""Glue between metadata splits, the fit-on-train pipeline, and DataLoaders."""
from __future__ import annotations

import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..config import Config
from ..data.dataset import PairedInfraredSpectralDataset
from ..data.split import stratified_split
from ..features.pipeline import PreprocessPipeline
from ..utils.seed import seed_worker


def make_splits(cfg: Config, df: pd.DataFrame, seed: int) -> dict[str, pd.DataFrame]:
    sp = cfg.split
    return stratified_split(
        df,
        label_col="label_id",
        train_ratio=float(sp.train_ratio),
        val_ratio=float(sp.val_ratio),
        test_ratio=float(sp.test_ratio),
        seed=seed,
    )


def fit_pipeline(cfg: Config, train_df: pd.DataFrame) -> PreprocessPipeline:
    return PreprocessPipeline(cfg).fit(train_df)


def build_dataset(
    cfg: Config,
    df: pd.DataFrame,
    pipeline: PreprocessPipeline,
    train: bool,
    image_augmenter=None,
    spectrum_augmenter=None,
    roi_size: int | None = None,
) -> PairedInfraredSpectralDataset:
    arrays = pipeline.transform(df)
    return PairedInfraredSpectralDataset(
        df=df,
        spectrum=arrays.spectrum,
        abundance=arrays.abundance,
        cfg=cfg,
        train=train,
        image_augmenter=image_augmenter,
        spectrum_augmenter=spectrum_augmenter,
        roi_size=roi_size,
    )


def build_loader(
    dataset,
    cfg: Config,
    shuffle: bool,
    seed: int = 42,
) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=int(cfg.train.batch_size),
        shuffle=shuffle,
        num_workers=int(cfg.train.get("num_workers", 0)),
        worker_init_fn=seed_worker,
        generator=g,
        drop_last=False,
    )
