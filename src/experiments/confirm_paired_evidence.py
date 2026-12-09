"""Evaluate the prespecified raw-spectrum pairing rule on additional random splits."""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
import torch
from filelock import FileLock
from threadpoolctl import threadpool_limits

from src.config import load_config
from src.experiments.run_ablation_innovations import freeze, run_final
from src.experiments.run_paired_intervals import cohort
from src.experiments.run_paired_evidence import OUT, evaluate, frozen_heads, select
from src.experiments.run_roi_detail import baseline_run
from src.train.datamodule import make_splits
from src.utils.paths import select_device

NEW_SEEDS = (45, 46, 47)
RAW_ARMS = ("raw_joint", "raw_additive", "raw_shuffled")
CONFIRM = OUT / "confirmation"


def reference(seed):
    return CONFIRM / "baseline" / str(seed) if seed in NEW_SEEDS else baseline_run(seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "select", "evaluate"))
    phase = parser.parse_args().phase
    torch.set_num_threads(2)
    CONFIRM.mkdir(parents=True, exist_ok=True)
    seeds = (42, 43, 44, *NEW_SEEDS)
    lock = CONFIRM / "frozen_heads.json"
    if phase == "train":
        rows = cohort()
        cfg = load_config(baseline_run(42) / "config.yaml")
        for seed in NEW_SEEDS:
            run = reference(seed)
            run.mkdir(parents=True, exist_ok=True)
            with FileLock(run / ".run.lock"):
                run_final(CONFIRM / "baseline", run, cfg, make_splits(cfg, rows, seed), seed,
                          select_device(cfg.project.device))
        return
    with threadpool_limits(limits=2):
        if phase == "select":
            if lock.exists():
                frozen_heads(lock, seeds, RAW_ARMS)
                return
            hashes = {str(seed): select(seed, RAW_ARMS, CONFIRM, reference(seed)) for seed in seeds}
            freeze(lock, json.dumps(hashes, sort_keys=True, indent=2).encode())
            return
        hashes = frozen_heads(lock, seeds, RAW_ARMS)
        for seed in seeds:
            evaluate(seed, hashes[str(seed)], RAW_ARMS, CONFIRM, reference(seed))
            dest = CONFIRM / str(seed)
            frame = pd.read_csv(dest / "predictions.csv")
            classes = load_config(reference(seed) / "config.yaml").data.classes
            beta = joblib.load(dest / "raw_joint.joblib").beta
            base = frame[[f"baseline_{j}" for j in range(len(classes))]].to_numpy()
            for arm in RAW_ARMS:
                head = joblib.load(dest / (arm + ".joblib"))
                head.beta = beta
                q = frame[[f"{arm}_head_{j}" for j in range(len(classes))]].to_numpy()
                matched = head.probabilities(base, np.log(q.clip(1e-15)))
                for j in range(len(classes)):
                    frame[f"matched_{arm}_{j}"] = matched[:, j]
            frame.to_csv(dest / "predictions.csv", index=False)


if __name__ == "__main__":
    main()
