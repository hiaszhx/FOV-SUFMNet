"""Train center and peripheral detail residuals on the frozen ReliefF random splits."""
import hashlib
import json

import pandas as pd
import torch
import yaml
from filelock import FileLock

from src.config import deep_update, load_config, to_plain_dict
from src.experiments.run_ablation_innovations import SEEDS, freeze, run_final
from src.experiments.run_paired_intervals import cohort, run_path
from src.train.datamodule import make_splits
from src.utils.paths import resolve_path, select_device

OUT = resolve_path("outputs/roi_detail_random")
LOCATIONS = ("center", "periphery")


def baseline_run(seed):
    return run_path("interval_relieff", seed)


def main():
    torch.set_num_threads(2)
    rows = cohort()
    for seed in SEEDS:
        base = baseline_run(seed)
        cfg = load_config(base / "config.yaml")
        if (cfg.model.mixstyle_enabled or cfg.style_crossfit.enabled or cfg.train.ensemble_folds != 1
                or cfg.band_selection.method != "interval_relieff" or cfg.band_selection.top_k != 660
                or cfg.image.roi_size != 58 or cfg.train.epochs != 150):
            raise ValueError("Unexpected baseline configuration")
        splits = make_splits(cfg, rows, seed)
        for part, frame in splits.items():
            saved = pd.read_csv(base / "cache" / f"split_{part}_seed{seed}.csv")
            if list(zip(frame.sample_id, frame.label_id)) != list(zip(saved.sample_id, saved.label_id)):
                raise ValueError(f"Incorrect {part} split for seed {seed}")
        key = hashlib.sha256("\n".join(splits["train"].sample_id).encode()).hexdigest()[:20]
        source = base.parent / "pipelines" / f"{key}.joblib"
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if digest != hashlib.sha256((base / "cache" / f"pipeline_seed{seed}.joblib").read_bytes()).hexdigest():
            raise ValueError("The cached ReliefF pipeline does not match the baseline")
        for location in LOCATIONS:
            run = OUT / location / str(seed)
            run.mkdir(parents=True, exist_ok=True)
            variant = deep_update(cfg, {"model": {"roi_detail": location}})
            with FileLock(run / ".run.lock"):
                plan = dict(config=to_plain_dict(variant), seed=seed, pipeline_sha256=digest,
                            cohort_sha256="a139e2828d78ce4e197193f80fe37ae8ce9bae76d78fd5c3ba423a1267797507",
                            baseline=json.loads((base / "complete.json").read_text()),
                            endpoint="mean random test accuracy >= 0.94; report both paired changes")
                freeze(run / "protocol.yaml", yaml.safe_dump(plan, sort_keys=True).encode())
                # The pipeline cache belongs to this exact ReliefF training partition.
                run_final(base.parent, run, variant, splits, seed, select_device(cfg.project.device))


if __name__ == "__main__":
    main()
