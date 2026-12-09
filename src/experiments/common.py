"""Shared helpers for baselines and ablation experiments.

Everything reuses the same fit-on-train pipeline and stratified split so all
reported methods are compared under identical conditions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Config, deep_update
from ..data.augment import build_augmenters
from ..models.build import build_model
from ..models.single_modal import build_single_modal
from ..train.datamodule import build_dataset, build_loader, fit_pipeline, make_splits
from ..train.profiling import count_parameters
from ..train.trainer import Trainer, evaluate
from ..utils.seed import set_seed

METRIC_KEYS = ["accuracy", "precision", "recall", "macro_f1", "auc"]


def prepare(cfg: Config, df: pd.DataFrame, seed: int):
    """Split + fit pipeline; return ``(splits, pipeline)``."""
    set_seed(seed)
    splits = make_splits(cfg, df, seed)
    pipeline = fit_pipeline(cfg, splits["train"])
    return splits, pipeline


def split_features(pipeline, splits) -> dict:
    """Return precomputed spectral arrays per split for sklearn baselines."""
    out = {}
    for name, part in splits.items():
        arr = pipeline.transform(part)
        out[name] = {
            "spectrum": arr.spectrum,
            "abundance": arr.abundance,
            "y": part["label_id"].to_numpy(),
        }
    return out


def train_eval_dl(
    cfg: Config,
    df: pd.DataFrame,
    seed: int,
    modality: str = "both",
    fusion: str | None = None,
    roi_size: int | None = None,
    device: str = "cpu",
    image_encoder: str | None = None,
    single_modal: str | None = None,
    use_augment: bool = True,
    splits=None,
    pipeline=None,
) -> dict:
    """Train a (possibly ablated) model for one seed and return test metrics.

    ``single_modal`` (``"mlp"`` / ``"cnn1d"``) builds a standalone spectral
    baseline instead of the main fusion model. The returned dict also includes
    ``params`` (trainable parameter count).
    """
    if fusion is not None:
        cfg = deep_update(cfg, {"model": {"fusion": fusion}})
    if splits is None or pipeline is None:
        splits, pipeline = prepare(cfg, df, seed)

    if use_augment:
        img_aug, spec_aug = build_augmenters(cfg)
    else:
        img_aug, spec_aug = None, None

    train_ds = build_dataset(
        cfg, splits["train"], pipeline, train=True,
        image_augmenter=img_aug, spectrum_augmenter=spec_aug, roi_size=roi_size,
    )
    val_ds = build_dataset(cfg, splits["val"], pipeline, train=False, roi_size=roi_size)
    test_ds = build_dataset(cfg, splits["test"], pipeline, train=False, roi_size=roi_size)

    train_loader = build_loader(train_ds, cfg, shuffle=True, seed=seed)
    val_loader = build_loader(val_ds, cfg, shuffle=False, seed=seed)
    test_loader = build_loader(test_ds, cfg, shuffle=False, seed=seed)

    if single_modal is not None:
        model = build_single_modal(
            single_modal,
            num_bands=pipeline.spectrum_dim,
            num_classes=int(cfg.data.num_classes),
            dropout=float(cfg.model.dropout),
        )
    else:
        model = build_model(
            cfg,
            num_bands=pipeline.spectrum_dim,
            abundance_dim=pipeline.abundance_dim,
            spectral_prior_dim=pipeline.spectral_prior_dim,
            pipeline=pipeline,
            modality=modality,
            fusion=fusion,
        )
        if image_encoder is not None:
            _swap_image_encoder(model, image_encoder, cfg)

    trainer = Trainer(model, cfg, device)
    trainer.fit(train_loader, val_loader)
    metrics = evaluate(model, test_loader, device, int(cfg.data.num_classes))
    out = {k: metrics[k] for k in METRIC_KEYS}
    out["params"] = count_parameters(model)
    return out


def _swap_image_encoder(model, name: str, cfg: Config) -> None:
    """Optionally replace the image encoder (e.g. torchvision ResNet18)."""
    if name != "resnet18":
        return
    import torch.nn as nn
    import torchvision

    feature_dim = int(cfg.model.feature_dim)
    net = torchvision.models.resnet18(weights=None)
    net.conv1 = nn.Conv2d(int(cfg.image.channels), 64, 7, 2, 3, bias=False)
    net.fc = nn.Linear(net.fc.in_features, feature_dim)

    class _Wrap(nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone
            self.feature_dim = feature_dim

        @property
        def last_conv(self):
            return self.backbone.layer4[-1].conv2

        def forward(self, x):
            return self.backbone(x)

    model.image_encoder = _Wrap(net).to(next(model.parameters()).device)


def aggregate(rows: list[dict]) -> dict:
    """Aggregate per-seed metric dicts into mean+/-std strings."""
    df = pd.DataFrame(rows)
    summary = {}
    for k in METRIC_KEYS:
        if k in df:
            summary[k] = f"{df[k].mean():.4f}+/-{df[k].std():.4f}"
    return summary
