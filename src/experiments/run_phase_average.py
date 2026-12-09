"""Train one phase-marginalized standard-stream network per frozen random split."""
import hashlib
import json

import pandas as pd
import torch
from filelock import FileLock

from src.config import deep_update, load_config
from src.experiments.run_ablation_innovations import SEEDS, freeze, run_final
from src.experiments.run_paired_intervals import cohort
from src.experiments.run_roi_detail import baseline_run
from src.models.roi_phase import PHASES
from src.train.datamodule import make_splits
from src.utils.paths import resolve_path, select_device

OUT = resolve_path("outputs/roi_phase_random")


def main():
    torch.set_num_threads(2)
    rows = cohort()
    for seed in SEEDS:
        base = baseline_run(seed)
        cfg = deep_update(load_config(base / "config.yaml"), {"model": {"roi_phase_average": True}})
        assert not cfg.model.mixstyle_enabled and not cfg.style_crossfit.enabled and cfg.train.ensemble_folds == 1
        assert cfg.band_selection.method == "interval_relieff" and cfg.band_selection.top_k == 660
        split = make_splits(cfg, rows, seed)
        for part, frame in split.items():
            previous = pd.read_csv(base / "cache" / f"split_{part}_seed{seed}.csv")
            assert list(frame.sample_id) == list(previous.sample_id)
        key = hashlib.sha256("\n".join(split["train"].sample_id).encode()).hexdigest()[:20]
        original = (base / "cache" / f"pipeline_seed{seed}.joblib").read_bytes()
        assert hashlib.sha256(original).digest() == hashlib.sha256(
            (base.parent / "pipelines" / f"{key}.joblib").read_bytes()).digest()
        run = OUT / str(seed)
        run.mkdir(parents=True, exist_ok=True)
        with FileLock(run / ".run.lock"):
            freeze(run / "protocol.json", json.dumps(dict(seed=seed, phases=PHASES, train_views=2,
                pool="mean image embedding before unchanged fusion", epochs=150,
                baseline=json.loads((base / "complete.json").read_text()),
                pipeline_sha256=hashlib.sha256(original).hexdigest()), indent=2).encode())
            run_final(base.parent, run, cfg, split, seed, select_device(cfg.project.device))


if __name__ == "__main__":
    main()
