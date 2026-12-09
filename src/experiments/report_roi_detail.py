"""Recompute paired random-split results and replay each frozen ROI-detail classifier."""
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import default_collate

from src.config import load_config
from src.experiments.report_standard_innovations import METRICS, efficiency, read_predictions, scored
from src.experiments.run_paired_intervals import cohort
from src.experiments.run_roi_detail import LOCATIONS, OUT, SEEDS, baseline_run
from src.features.pipeline import PreprocessPipeline
from src.models.build import build_model
from src.train.datamodule import build_dataset, make_splits
from src.train.inference import calibrated_probability, inference_precision, model_inputs
from src.utils.paths import select_device


@torch.inference_mode()
def replay(run, seed, cfg, pipe, rows, stored):
    device = select_device(cfg.project.device)
    checkpoint = torch.load(run / "checkpoints" / f"best_macro_f1_seed{seed}.pth",
                            map_location="cpu", weights_only=False)
    model = build_model(cfg, pipe.spectrum_dim, pipe.abundance_dim, pipe.spectral_prior_dim, pipeline=pipe)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    dataset = build_dataset(cfg, rows, pipe, train=False)
    batch = default_collate([dataset[i] for i in range(len(dataset))])
    alpha = checkpoint["prior_alpha"]
    assert np.allclose(stored.prior_alpha, alpha)

    def predict(inputs, order, size):
        chunks = []
        for idx in order.split(size):
            view = {key: value.index_select(0, idx) for key, value in inputs.items()}
            deep = model(**view).softmax(1)
            chunks.append(calibrated_probability(deep, view["spectral_prior"], alpha))
        return torch.cat(chunks)[order.argsort()].cpu().numpy()

    reference = stored[["prob_" + label for label in cfg.data.classes]].to_numpy()
    gpu = device.startswith("cuda")
    ids = torch.arange(len(rows), device=device)
    inputs = model_inputs(model, batch, device)
    training_precision = torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=True)
    with training_precision:
        archived = predict(inputs, ids, int(cfg.train.batch_size))
    archived_delta = np.abs(archived - reference).max()
    if gpu:
        np.testing.assert_allclose(archived, reference, rtol=0, atol=1e-6)
    deltas = {}
    with inference_precision(device):
        for target in (["cpu", device] if gpu else [device]):
            model.to(target)
            inputs = model_inputs(model, batch, target)
            ids = torch.arange(len(rows), device=target)
            full = predict(inputs, ids, len(rows))
            tolerance = 1e-3 if target.startswith("cuda") else 1e-5
            deltas[target] = 0.0
            for size in (1, 2, 16, len(rows)):
                order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(seed + size)).to(target)
                result = predict(inputs, order, size)
                np.testing.assert_array_equal(result.argmax(1), reference.argmax(1))
                np.testing.assert_allclose(result, full, rtol=0, atol=tolerance)
                deltas[target] = max(deltas[target], np.abs(result - full).max())
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        model.image_encoder.detail = None
        disabled = predict(inputs, ids, len(rows))
    correct = full.argmax(1) == rows.label_id.to_numpy()
    off_correct = disabled.argmax(1) == rows.label_id.to_numpy()
    return dict(params=params, epoch=checkpoint["best_epoch"], alpha=alpha,
                cpu_batch_delta=deltas["cpu"], cuda_batch_delta=deltas.get("cuda", np.nan),
                fp32_vs_saved_delta=np.abs(full - reference).max(), archived_delta=archived_delta,
                off_correct=int(off_correct.sum()), helped_by_branch=int((correct & ~off_correct).sum()),
                hurt_by_branch=int((off_correct & ~correct).sum()),
                mean_abs_probability_change=float(np.abs(full - disabled).mean()))


def plot_results(metrics, comparisons, dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    arms = ("baseline", *LOCATIONS)
    labels = ("Baseline", "Center", "Periphery")
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.8, 3.5), constrained_layout=True)
    correct = metrics[metrics["mode"] == "final"].pivot(index="seed", columns="arm", values="correct")
    for seed, style, offset in zip(SEEDS, ("o", "s", "^"), (-.06, 0, .06)):
        left.plot(np.arange(3) + offset, correct.loc[seed, list(arms)], marker=style,
                  linewidth=1.2, label=f"Seed {seed}", alpha=.85)
    left.set_xticks(range(3), labels=labels)
    left.set_ylim(max(0, correct.min().min() - 1), 47.5)
    left.set_ylabel("Correct predictions out of 47")
    left.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.10))
    left.set_title("(a) Matched random splits", loc="left")
    total = comparisons[comparisons.reference == "baseline"].groupby("arm").sum(numeric_only=True)
    for i, (col, label, color) in enumerate((("fixed", "Corrected", "#287b76"),
                                              ("new_errors", "Introduced", "#b15e40"))):
        bars = right.bar(np.arange(2) + (i-.5)*.3, total.loc[list(LOCATIONS), col],
                         width=.29, color=color, label=label)
        right.bar_label(bars, padding=2)
    right.margins(y=.22)
    right.set_xticks(range(2), labels=labels[1:])
    right.set_ylabel("Predictions across three splits")
    right.set_title("(b) Errors relative to baseline", loc="left")
    right.legend(frameon=False, ncol=2, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.10))
    for ax in (left, right):
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(dest / "detail_ablation.png", dpi=300)
    plt.close(fig)


def main():
    torch.set_num_threads(2)
    rows = cohort()
    metrics, comparisons, changes, audits = [], [], [], []
    for seed in SEEDS:
        base = baseline_run(seed)
        splits = make_splits(load_config(base / "config.yaml"), rows, seed)
        base_hash = hashlib.sha256((base / "cache" / f"pipeline_seed{seed}.joblib").read_bytes()).digest()
        predictions = {}
        for arm in ("baseline", *LOCATIONS):
            run = base if arm == "baseline" else OUT / arm / str(seed)
            cfg = load_config(run / "config.yaml")
            classes = cfg.data.classes
            path = run / "cache" / f"pipeline_seed{seed}.joblib"
            if hashlib.sha256(path.read_bytes()).digest() != base_hash:
                raise ValueError(f"Preprocessing changed for {arm}/{seed}")
            pipe = PreprocessPipeline.load(path)
            if (pipe.band_selector_.method != "interval_relieff" or pipe.spectrum_dim != 660
                    or set(pipe.spectral_prior_oof_) != set(splits["train"].sample_id)):
                raise ValueError(f"Incorrect training partition or selected bands in {run}")
            for part, expected in splits.items():
                ids = pd.read_csv(run / "cache" / f"split_{part}_seed{seed}.csv").sample_id
                np.testing.assert_array_equal(ids, expected.sample_id)
            pred = read_predictions(run, splits["test"], classes, seed)
            predictions[arm] = pred
            published = pd.read_csv(run / "tables" / "main_results.csv").iloc[0]
            for mode, prefix in (("final", "prob_"), ("network", "deep_prob_")):
                scores, cm = scored(pred, classes, prefix)
                if mode == "final":
                    np.testing.assert_allclose([scores[k] for k in METRICS],
                                               published[METRICS].to_numpy(dtype=float), atol=1e-7)
                metrics.append(dict(arm=arm, seed=seed, mode=mode, n=int(cm.sum()),
                                    correct=int(cm.trace()), confusion=json.dumps(cm.tolist()), **scores))
            audits.append(dict(arm=arm, seed=seed, **replay(run, seed, cfg, pipe, splits["test"], pred)))
        for ref, arm in (("baseline", "center"), ("baseline", "periphery"), ("periphery", "center")):
            first, second = predictions[ref], predictions[arm]
            a, b = first.y_pred == first.y_true, second.y_pred == second.y_true
            fixes, losses = ~a & b, a & ~b
            comparisons.append(dict(reference=ref, arm=arm, seed=seed, fixed=int(fixes.sum()),
                                    new_errors=int(losses.sum()), net=int(fixes.sum() - losses.sum())))
            for i in np.flatnonzero(first.y_pred != second.y_pred):
                changes.append(dict(reference=ref, arm=arm, seed=seed, sample_id=first.sample_id[i],
                                    truth=first.y_true[i], before=first.y_pred[i], after=second.y_pred[i]))
    dest = OUT / "report"
    dest.mkdir(exist_ok=True)
    resources = []
    for arm in ("baseline", *LOCATIONS):
        run = baseline_run(42) if arm == "baseline" else OUT / arm / "42"
        with inference_precision(select_device(load_config(run / "config.yaml").project.device)):
            resources.append(efficiency(run, 42, dest, arm))
    for name, records in (("metrics", metrics), ("paired_changes", comparisons),
                          ("changed_samples", changes), ("replay", audits), ("efficiency", resources)):
        pd.DataFrame(records).to_csv(dest / f"{name}.csv", index=False)
    table = pd.DataFrame(metrics)
    plot_results(table, pd.DataFrame(comparisons), dest)
    print(table[table["mode"] == "final"].groupby("arm")[METRICS].agg(["mean", "std"]).round(5))
    print(pd.DataFrame(comparisons).to_string(index=False))


if __name__ == "__main__":
    main()
