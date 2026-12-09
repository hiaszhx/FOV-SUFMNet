"""Glue between metadata splits, the fit-on-train pipeline, and DataLoaders."""
from __future__ import annotations

import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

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
    arrays = pipeline.transform(df, training=train,
                                physical_cues=cfg.get("model", {}).get("fusion") == "physics_gated_cross_attention")
    return PairedInfraredSpectralDataset(
        df=df,
        spectrum=arrays.spectrum,
        abundance=arrays.abundance,
        spectral_prior=arrays.spectral_prior,
        spectral_phys_cues=arrays.spectral_phys_cues,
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
    sampler = None
    sampler_name = str(cfg.train.get("sampler", "none")).lower()
    if shuffle and getattr(dataset, "train", False) and sampler_name not in ("none", ""):
        sampler = _build_train_sampler(
            dataset,
            sampler_name,
            g,
            power=float(cfg.train.get("sampler_power", 1.0)),
        )
        shuffle = False
    return DataLoader(
        dataset,
        batch_size=int(cfg.train.batch_size),
        shuffle=shuffle,
        sampler=sampler,
        num_workers=int(cfg.train.get("num_workers", 0)),
        worker_init_fn=seed_worker,
        generator=g,
        drop_last=False,
    )


def _build_train_sampler(
    dataset,
    sampler_name: str,
    generator: torch.Generator,
    power: float = 1.0,
):
    df = dataset.df
    def text_column(name: str) -> pd.Series:
        if name in df:
            return df[name].astype(str)
        return pd.Series("", index=df.index)

    if sampler_name == "class_balanced":
        keys = df["label_id"].astype(str)
    elif sampler_name == "class_condition_balanced":
        keys = (
            df["label_id"].astype(str)
            + "_d"
            + text_column("distance")
            + "_a"
            + text_column("angle")
        )
    else:
        raise ValueError(f"unknown train.sampler: {sampler_name}")
    counts = keys.value_counts()
    weights = keys.map(lambda key: (1.0 / float(counts[key])) ** power).to_numpy(
        dtype="float64", copy=True
    )
    weights = torch.as_tensor(weights, dtype=torch.double)
    return WeightedRandomSampler(
        weights,
        num_samples=len(weights),
        replacement=True,
        generator=generator,
    )
