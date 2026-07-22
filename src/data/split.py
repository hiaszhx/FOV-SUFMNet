"""Stratified train/val/test splitting and k-fold cross-validation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split


def stratified_split(
    df: pd.DataFrame,
    label_col: str = "label_id",
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Split a DataFrame into stratified train/val/test partitions.

    Returns a dict with keys ``train``, ``val``, ``test`` (each a DataFrame).
    """
    total = train_ratio + val_ratio + test_ratio
    if not np.isclose(total, 1.0):
        raise ValueError(f"split ratios must sum to 1.0, got {total}")

    labels = df[label_col].to_numpy()
    idx = np.arange(len(df))

    train_idx, temp_idx = train_test_split(
        idx,
        test_size=(val_ratio + test_ratio),
        stratify=labels,
        random_state=seed,
    )
    temp_labels = labels[temp_idx]
    rel_test = test_ratio / (val_ratio + test_ratio)
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=rel_test,
        stratify=temp_labels,
        random_state=seed,
    )

    return {
        "train": df.iloc[train_idx].reset_index(drop=True),
        "val": df.iloc[val_idx].reset_index(drop=True),
        "test": df.iloc[test_idx].reset_index(drop=True),
    }


def kfold_splits(
    df: pd.DataFrame,
    label_col: str = "label_id",
    k: int = 5,
    seed: int = 42,
):
    """Yield ``(fold_idx, train_df, val_df)`` for stratified k-fold CV."""
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    labels = df[label_col].to_numpy()
    for fold, (train_idx, val_idx) in enumerate(skf.split(df, labels)):
        yield (
            fold,
            df.iloc[train_idx].reset_index(drop=True),
            df.iloc[val_idx].reset_index(drop=True),
        )
