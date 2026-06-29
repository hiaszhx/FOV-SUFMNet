"""Reproducibility helpers."""
from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except Exception:  # pragma: no cover - torch always present in target env
        pass


def seed_worker(worker_id: int) -> None:  # pragma: no cover - used by DataLoader
    """Worker init fn so DataLoader workers are reproducible."""
    worker_seed = (worker_id + int(os.environ.get("PYTHONHASHSEED", "0"))) % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
