"""Matched image-only and standard-stream predictions on the three frozen random splits."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import deep_update, load_config, to_plain_dict
from src.data.augment import build_augmenters
from src.data.dataset import PairedInfraredSpectralDataset
from src.experiments.run_ablation_innovations import SEEDS, loader_for
from src.features.pipeline import PreprocessPipeline
from src.models.build import build_model
from src.train.datamodule import build_loader, make_splits
from src.train.inference import calibrated_probability
from src.train.trainer import Trainer, evaluate
from src.utils.paths import resolve_path, select_device
from src.utils.seed import set_seed


STUDY = resolve_path("outputs/standard_innovations")
OUT = resolve_path("outputs/occupancy_random")


def image_loader(cfg, rows, seed, train=False):
    empty = np.zeros((len(rows), 0), dtype=np.float32)
    dataset = PairedInfraredSpectralDataset(
        rows, empty, empty, None, cfg, train=train,
        image_augmenter=build_augmenters(cfg)[0] if train else None,
    )
    return build_loader(dataset, cfg, shuffle=train, seed=seed)


def prepare_seed(cohort, seed):
    run = STUDY / "random" / "baseline" / str(seed)
    dest = OUT / str(seed)
    dest.mkdir(parents=True, exist_ok=True)
    cfg = load_config(run / "config.yaml")
    assert not cfg.model.mixstyle_enabled and not cfg.style_crossfit.enabled and cfg.train.ensemble_folds == 1
    device = select_device(cfg.project.device)
    splits = make_splits(cfg, cohort, seed)
    for part, rows in splits.items():
        saved = pd.read_csv(run / "cache" / f"split_{part}_seed{seed}.csv")
        assert rows.sample_id.tolist() == saved.sample_id.tolist()
    img_cfg = deep_update(cfg, {"model": {"use_spectral_prior": False}, "spectral_prior": {"enabled": False},
                                "calibration": {"prior_probability_fusion": False}})
    set_seed(seed)
    image_model = build_model(img_cfg, 660, 0, 0, modality="image")
    trainer = Trainer(image_model, img_cfg, device)
    ckpt = dest / "image_only.pth"
    if not ckpt.exists():
        print(f"Training image-only reference, random seed {seed}", flush=True)
        trainer.fit(image_loader(img_cfg, splits["train"], seed, True),
                    image_loader(img_cfg, splits["val"], seed))
        temp = ckpt.with_suffix(".tmp")
        trainer.save_checkpoint(temp, {"seed": seed, "modality": "image", "config": to_plain_dict(img_cfg),
                                       "num_bands": 660, "num_classes": cfg.data.num_classes, "abundance_dim": 0,
                                       "spectral_prior_dim": 0, "prior_alpha": 1.0})
        temp.replace(ckpt)
    else:
        trainer.model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model_state"])
    pipeline = PreprocessPipeline.load(run / "cache" / f"pipeline_seed{seed}.joblib")
    model = build_model(cfg, pipeline.spectrum_dim, pipeline.abundance_dim, pipeline.spectral_prior_dim)
    state = torch.load(run / "checkpoints" / f"best_macro_f1_seed{seed}.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state"])
    model.to(device)
    for part in ("val", "test"):
        rows = splits[part]
        images = evaluate(trainer.model, image_loader(img_cfg, rows, seed), device, cfg.data.num_classes)
        loader = loader_for(cfg, pipeline, rows, seed)
        paired = evaluate(model, loader, device, cfg.data.num_classes)
        probs = calibrated_probability(paired["_y_prob"], loader.dataset.spectral_prior, state["prior_alpha"])
        if part == "test":
            historical = pd.read_csv(run / "tables" / f"main_predictions_seed{seed}.csv")
            assert historical.sample_id.tolist() == rows.sample_id.tolist()
            history = historical[["prob_" + c for c in cfg.data.classes]].to_numpy()
            np.testing.assert_allclose(probs, history, atol=1e-5, rtol=0)
        frame = rows[["sample_id", "label_id", "scene_id"]].copy()
        assert np.array_equal(images["_y_true"], frame.label_id) and np.array_equal(paired["_y_true"], frame.label_id)
        for i in range(cfg.data.num_classes):
            frame[f"image_{i}"] = images["_y_prob"][:, i]
            frame[f"both_{i}"] = probs[:, i]
        frame.to_csv(dest / f"{part}_inputs.csv", index=False)
    print(f"Saved aligned probabilities, seed {seed}", flush=True)


def main():
    torch.set_num_threads(2)
    cohort_path = STUDY / "cohort.csv"
    assert hashlib.sha256(cohort_path.read_bytes()).hexdigest() == "a139e2828d78ce4e197193f80fe37ae8ce9bae76d78fd5c3ba423a1267797507"
    cohort = pd.read_csv(cohort_path, dtype={"angle": str, "distance": str})
    for kind in ("image", "spectrum"):
        assert all(hashlib.sha256(resolve_path(path).read_bytes()).hexdigest() == digest
                   for path, digest in zip(cohort[kind + "_path"], cohort[kind + "_sha256"]))
    for seed in SEEDS:
        prepare_seed(cohort, seed)


if __name__ == "__main__":
    main()
