"""Run the visual-neighbour band selection experiment on the frozen random splits."""
import argparse
import hashlib

import pandas as pd
import torch
import yaml
from filelock import FileLock

from src.config import deep_update, load_config, to_plain_dict
from src.experiments.run_ablation_innovations import SEEDS, freeze, run_final
from src.features.paired_intervals import WIDTH, REPEATS, NEIGHBORS, TRAIN_FRACTION
from src.train.datamodule import make_splits
from src.utils.paths import resolve_path, select_device

SOURCE = resolve_path("outputs/standard_innovations")
OUT = resolve_path("outputs/paired_intervals_random")
ARMS = ("chi2", "interval_relieff", "roi_interval", "roi_interval_shuffled")


def run_path(arm, seed):
    if arm == "chi2":
        return SOURCE / "random" / "baseline" / str(seed)
    return OUT / arm / str(seed)


def cohort():
    path = SOURCE / "cohort.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "a139e2828d78ce4e197193f80fe37ae8ce9bae76d78fd5c3ba423a1267797507":
        raise ValueError("unexpected cohort hash")
    rows = pd.read_csv(path, dtype={"distance": str, "angle": str})
    for kind in ("image", "spectrum"):
        for sample_path, digest in zip(rows[kind + "_path"], rows[kind + "_sha256"]):
            if hashlib.sha256(resolve_path(sample_path).read_bytes()).hexdigest() != digest:
                raise ValueError(f"changed raw input: {sample_path}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    parser.add_argument("--seeds", choices=SEEDS, type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    rows = cohort()
    for arm in args.arms:
        cfg = deep_update(load_config(SOURCE / "protocol.yaml"), {"band_selection": {"method": arm}})
        assert not cfg.model.mixstyle_enabled and not cfg.style_crossfit.enabled and cfg.train.ensemble_folds == 1
        assert cfg.band_selection.top_k == 660 and cfg.image.roi_size == 58 and cfg.train.epochs == 150
        root = OUT / arm
        root.mkdir(parents=True, exist_ok=True)
        protocol = {"config": to_plain_dict(cfg), "width": WIDTH, "subsamples": REPEATS,
                    "fraction": TRAIN_FRACTION, "neighbours": NEIGHBORS}
        with FileLock(root / ".protocol.lock"):
            freeze(root / "protocol.yaml", yaml.safe_dump(protocol, sort_keys=True).encode())
        for seed in args.seeds:
            split = make_splits(cfg, rows, seed)
            baseline = run_path("chi2", seed)
            for part, data in split.items():
                saved = pd.read_csv(baseline / "cache" / f"split_{part}_seed{seed}.csv")
                if saved.sample_id.tolist() != data.sample_id.tolist():
                    raise ValueError(f"split mismatch: {part}/{seed}")
            if arm == "chi2":
                if not (baseline / "complete.json").exists():
                    raise FileNotFoundError(baseline / "complete.json")
                continue
            dest = run_path(arm, seed)
            dest.mkdir(exist_ok=True)
            with FileLock(dest / ".run.lock"):
                run_final(root, dest, cfg, split, seed, select_device(cfg.project.device))


if __name__ == "__main__":
    main()
