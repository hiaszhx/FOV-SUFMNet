"""Four paired standard-stream arms, with date-nested and historical random evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
import torch
import yaml
from filelock import FileLock
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.train_main import (_build_checkpoint_selection_fn, _fuse_deep_and_prior,
                                _metrics_from_prob, _select_prior_fusion_alpha)
from src.config import deep_update, load_config, to_plain_dict
from src.data.augment import build_augmenters
from src.data.build_metadata import load_metadata
from src.features.pipeline import PreprocessPipeline
from src.models.build import build_model
from src.train.datamodule import build_dataset, build_loader, make_splits
from src.train.trainer import Trainer, evaluate
from src.utils.paths import resolve_path, select_device
from src.utils.seed import set_seed


ARMS = {"baseline": (False, False), "spectral": (True, False),
        "gate": (False, True), "full": (True, True)}
SEEDS = (42, 43, 44)


def freeze(path, content):
    """Refuse to resume across data or protocol changes."""
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"frozen inputs changed: {path}; use a new output directory")
    else:
        path.write_bytes(content)


def freeze_dataset(root, df, cfg):
    if not df.sample_id.is_unique or len(df) != 309 or df.scene_id.nunique() != 6:
        raise ValueError("expected the 309-pair, six-date study cohort")
    frame = df.copy()
    for key in ("image", "spectrum"):
        frame[key + "_sha256"] = [hashlib.sha256(resolve_path(p).read_bytes()).hexdigest()
                                 for p in frame[key + "_path"]]
    freeze(root / "cohort.csv", frame.to_csv(index=False, lineterminator="\n").encode())
    freeze(root / "protocol.yaml", yaml.safe_dump(to_plain_dict(cfg), sort_keys=True).encode())


def pipeline_for(root, cfg, train):
    # Fit seed is held fixed across arms and refit seeds, as in historical train_main.
    digest = hashlib.sha256("\n".join(train.sample_id).encode()).hexdigest()[:20]
    path = root / "pipelines" / (digest + ".joblib")
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(path.with_suffix(".lock")):
        if path.exists():
            return PreprocessPipeline.load(path), path
        pipeline = PreprocessPipeline(cfg).fit(train)
        temp = path.with_suffix(f".{os.getpid()}.tmp")
        pipeline.save(temp)
        temp.replace(path)
    return pipeline, path


def loader_for(cfg, pipeline, rows, seed, train=False):
    ia, sa = build_augmenters(cfg) if train else (None, None)
    dataset = build_dataset(cfg, rows, pipeline, train=train, image_augmenter=ia, spectrum_augmenter=sa)
    return build_loader(dataset, cfg, shuffle=train, seed=seed)


def trainer_for(cfg, pipeline, device, seed):
    set_seed(seed)
    model = build_model(cfg, pipeline.spectrum_dim, pipeline.abundance_dim,
                        pipeline.spectral_prior_dim, pipeline=pipeline)
    return Trainer(model, cfg, device)


def inner_predictions(root, cfg, train, valid, path, device):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        train.to_csv(path.parent / "train.csv", index=False)
        valid.to_csv(path.parent / "val.csv", index=False)
        pipe, _ = pipeline_for(root, cfg, train)
        training = loader_for(cfg, pipe, train, 42, train=True)
        validation = loader_for(cfg, pipe, valid, 42)
        trainer = trainer_for(cfg, pipe, device, 42)
        probabilities = []
        for epoch in range(1, cfg.train.epochs + 1):
            trainer.train_epoch(training)
            metrics = evaluate(trainer.model, validation, device, cfg.data.num_classes)
            probabilities.append(metrics["_y_prob"])
            if epoch == 1 or epoch % 25 == 0:
                print(f"{path.parent} epoch {epoch}/{cfg.train.epochs}", flush=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, deep=probabilities, prior=validation.dataset.spectral_prior,
                            y=valid.label_id.to_numpy(), ids=valid.sample_id.to_numpy(dtype=str))
        tmp.replace(path)
    with np.load(path) as saved:
        if saved["ids"].tolist() != valid.sample_id.tolist():
            raise ValueError(f"unexpected validation cohort: {path}")
        return saved["deep"], saved["prior"], saved["y"]


def select_nested(root, folder, cfg, outer_train, device):
    path = folder / "selection.json"
    if path.exists():
        return json.loads(path.read_text())
    folds = GroupKFold(3).split(outer_train, groups=outer_train.scene_id)
    predictions = []
    for fold, (tr, va) in enumerate(folds):
        train, valid = outer_train.iloc[tr], outer_train.iloc[va]
        predictions.append(inner_predictions(root, cfg, train, valid,
                           folder / "inner" / str(fold) / "validation.npz", device))
    deep = np.concatenate([x[0] for x in predictions], axis=1)
    prior = np.concatenate([x[1] for x in predictions])
    labels = np.concatenate([x[2] for x in predictions])
    best = None
    for epoch, prob in enumerate(deep, 1):
        alpha = _select_prior_fusion_alpha(cfg, {"_y_true": labels, "_y_prob": prob}, prior)
        fused = _fuse_deep_and_prior(prob, prior, alpha)
        m = _metrics_from_prob(labels, fused, cfg.data.num_classes)
        key = (m["macro_f1"], m["accuracy"], m["auc"], -epoch)
        if best is None or key > best:
            best = key
            selected = dict(epoch=epoch, alpha=alpha, macro_f1=m["macro_f1"])
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(selected, indent=2))
    temp.replace(path)
    return selected


def run_final(root, folder, cfg, splits, seed, device, selected=None):
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "complete.json").exists():
        return
    print(f"training {folder}", flush=True)
    cache, tables, checkpoints = [folder / name for name in ("cache", "tables", "checkpoints")]
    for path in (cache, tables, checkpoints):
        path.mkdir(exist_ok=True)
    cfg = deep_update(cfg, {"output": {k: str(folder / k) for k in ("tables", "figures", "checkpoints", "cache")}})
    (folder / "config.yaml").write_text(yaml.safe_dump(to_plain_dict(cfg)), encoding="utf-8")
    for key, rows in splits.items():
        rows.to_csv(cache / f"split_{key}_seed{seed}.csv", index=False)
    pipe, pipeline_path = pipeline_for(root, cfg, splits["train"])
    link = cache / f"pipeline_seed{seed}.joblib"
    if not link.exists():
        try:
            os.link(pipeline_path, link)
        except OSError:
            shutil.copyfile(pipeline_path, link)
    trainer = trainer_for(cfg, pipe, device, seed)
    training = loader_for(cfg, pipe, splits["train"], seed, train=True)
    if selected is None:
        valid = loader_for(cfg, pipe, splits["val"], seed)
        prior = valid.dataset.spectral_prior
        trainer.fit(training, valid, _build_checkpoint_selection_fn(cfg, prior))
        val = evaluate(trainer.model, valid, device, cfg.data.num_classes)
        alpha = _select_prior_fusion_alpha(cfg, val, prior)
    else:
        alpha = selected["alpha"]
        for _ in range(selected["epoch"]):
            trainer.train_epoch(training)
        trainer.best_epoch = selected["epoch"]
        trainer.best_macro_f1 = selected["macro_f1"]
    checkpoint = checkpoints / f"best_macro_f1_seed{seed}.pth"
    trainer.save_checkpoint(checkpoint, dict(num_bands=pipe.spectrum_dim, abundance_dim=pipe.abundance_dim,
                            spectral_prior_dim=pipe.spectral_prior_dim, num_classes=cfg.data.num_classes,
                            config=to_plain_dict(cfg), fusion=cfg.model.fusion, seed=seed, prior_alpha=alpha))
    test = loader_for(cfg, pipe, splits["test"], seed)
    physics = cfg.model.fusion == "physics_gated_cross_attention"
    result = evaluate(trainer.model, test, device, cfg.data.num_classes, collect_physics=physics)
    prior = test.dataset.spectral_prior
    deep = result["_y_prob"]
    final = _fuse_deep_and_prior(deep, prior, alpha)
    frame = test.dataset.df.copy()
    frame["y_true"], frame["y_pred"] = result["_y_true"], final.argmax(axis=1)
    frame["correct"] = frame.y_true == frame.y_pred
    frame["prior_alpha"] = alpha
    for i, name in enumerate(cfg.data.classes):
        frame["prob_" + name], frame["deep_prob_" + name], frame["prior_prob_" + name] = final[:, i], deep[:, i], prior[:, i]
    if physics:
        frame[["scr", "gradient_energy", "nmf_residual", "concentration", "image_weight", "spectrum_weight"]] = result["_physics"]
    frame.to_csv(tables / f"main_predictions_seed{seed}.csv", index=False)
    metrics = _metrics_from_prob(frame.y_true.to_numpy(), final, cfg.data.num_classes)
    pd.DataFrame([{k: v for k, v in metrics.items() if not k.startswith("_")} | {"seed": seed}]).to_csv(
        tables / "main_results.csv", index=False)
    marker = folder / "complete.tmp"
    marker.write_text(json.dumps(dict(seed=seed, epoch=trainer.best_epoch, alpha=alpha,
                      checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())))
    marker.replace(folder / "complete.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default="outputs/standard_innovations")
    parser.add_argument("--smoke", action="store_true", help="one epoch per arm, isolated output")
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=list(ARMS),
                        help="run a subset in independent arm directories")
    parser.add_argument("--dates", nargs="+", help="only these outer test dates, for partitioned execution")
    args = parser.parse_args()
    root = resolve_path(args.output)
    if args.smoke:
        root = root / "smoke"
    root.mkdir(parents=True, exist_ok=True)
    cfg = deep_update(load_config(args.config), {"model": {"mixstyle_enabled": False, "use_context": False},
        "style_crossfit": {"enabled": False}, "spectral_prior": {"use_context": False},
        "train": {"ensemble_folds": 1, "cache_rois": True, "phys_reg_weight": 0.0}})
    if args.smoke:
        cfg.train.epochs = 1
    device = select_device(cfg.project.device)
    torch.set_num_threads(2)
    df = load_metadata(cfg)
    with FileLock(root / ".cohort.lock"):
        freeze_dataset(root, df, cfg)
    if args.dates and set(args.dates) - set(df.scene_id.astype(str)):
        parser.error("--dates contains a date outside the frozen cohort")
    for arm in args.arms:
        decomp, gate = ARMS[arm]
        cfg_arm = deep_update(cfg, {"model": {"spectral_phys_decomp": decomp,
                    "fusion": "physics_gated_cross_attention" if gate else "gated_cross_attention"}})
        for seed in (SEEDS[:1] if args.smoke else SEEDS):
            run = root / "random" / arm / str(seed)
            run.mkdir(parents=True, exist_ok=True)
            with FileLock(run / ".run.lock"):
                run_final(root, run, cfg_arm, make_splits(cfg_arm, df, seed), seed, device)
        if args.smoke:
            continue
        for date in sorted(df.scene_id.unique()):
            if args.dates and str(date) not in args.dates:
                continue
            folder = root / "nested" / str(date) / arm
            test_rows = df.scene_id == date
            train, test = df[~test_rows], df[test_rows]
            folder.mkdir(parents=True, exist_ok=True)
            with FileLock(folder / ".run.lock"):
                selected = select_nested(root, folder, cfg_arm, train, device)
                for seed in SEEDS:
                    run_final(root, folder / str(seed), cfg_arm, {"train": train, "test": test}, seed, device, selected)


if __name__ == "__main__":
    main()
