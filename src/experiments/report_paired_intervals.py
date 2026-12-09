"""Audit the random-split interval experiment and recompute its paper tables."""
import itertools
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import log_loss

from src.config import load_config
from src.data.image_io import crop_center_roi, load_grayscale
from src.experiments.report_standard_innovations import read_predictions
from src.experiments.run_paired_intervals import ARMS, OUT, SEEDS, SOURCE, cohort, run_path
from src.features.paired_intervals import hit_miss_indices, roi_descriptor
from src.features.pipeline import PreprocessPipeline
from src.train.datamodule import make_splits
from src.train.metrics import compute_metrics
from src.utils.paths import resolve_path

NAMES = {"chi2": "Chi-square", "interval_relieff": "Spectral ReliefF (intervals)",
         "roi_interval": "Paired ROI", "roi_interval_shuffled": "Shuffled ROI"}


def stability(sets):
    pairwise = [len(a & b)/len(a | b) for a, b in itertools.combinations(sets, 2)]
    return len(set.intersection(*sets)), np.mean(pairwise)


def matching_audit(train, seed):
    features = np.stack([roi_descriptor(p, 58) for p in train.image_path])
    distances = cdist(features, features)
    labels = train.label_id.to_numpy()
    values = {}
    for key, match in (("ordinary", False), ("matched", True)):
        gaps = []
        for i, label in enumerate(labels):
            for other in np.unique(labels[labels != label]):
                h, m = hit_miss_indices(distances, i, np.flatnonzero(labels == label),
                                        np.flatnonzero(labels == other), match)
                gaps.extend(abs(distances[i, h]-distances[i, m]))
        values[key] = np.mean(gaps)
    return dict(seed=seed, **values)


def audit_selector(pipe, train, arm, seed, dest):
    sel = pipe.band_selector_
    idx = sel.selected_indices_
    if (sel.method != arm or len(idx) != 660 or (np.diff(idx) <= 0).any()
            or set(pipe.spectral_prior_oof_) != set(train.sample_id)):
        raise ValueError(f"unexpected fitted selector or forest training IDs: {arm}/{seed}")
    np.testing.assert_array_equal(pipe.reference_axis_[idx], pipe.selected_wavenumbers_)
    if arm != "chi2":
        table = sel.interval_scores_.copy()
        table["selected_points"] = [np.count_nonzero((idx >= l) & (idx <= h))
                                    for l, h in zip(table.start_index, table.end_index)]
        table.to_csv(dest / f"candidate_windows_{arm}_{seed}.csv", index=False)
        if arm.startswith("roi_interval"):
            perm = sel.roi_permutation_
            np.testing.assert_array_equal(np.sort(perm), np.arange(len(train)))
            np.testing.assert_array_equal(train.label_id.to_numpy()[perm], train.label_id)
            same = np.count_nonzero(perm == np.arange(len(train)))
            assert same == (len(train) if arm == "roi_interval" else 0)
            pd.DataFrame({"spectral_sample": train.sample_id.to_numpy(),
                          "roi_sample_for_selection": train.sample_id.to_numpy()[perm]}
                         ).to_csv(dest / f"selector_pairing_{arm}_{seed}.csv", index=False)
    return pd.DataFrame({"arm": arm, "seed": seed, "native_index": idx,
                         "wavenumber": pipe.selected_wavenumbers_})


def draw_bands(bands, dest):
    colors = ["#344b63", "#98763e", "#008878", "#946286"]
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(9.8, 5.9), constrained_layout=True)
    for color, arm, ax in zip(colors, ARMS, axes):
        for j, seed in enumerate(SEEDS):
            part = bands[(bands.arm == arm) & (bands.seed == seed)]
            ax.vlines(part.wavenumber, j-.28, j+.28, color=color, lw=.95)
        ax.set_yticks(range(3), labels=SEEDS)
        ax.set_ylim(2.5, -.5)
        ax.set_title(NAMES[arm], loc="left", fontsize=10)
        ax.spines[["top","right"]].set_visible(False)
    axes[-1].set_xlim(500, 2500)
    axes[-1].set_xlabel("Wavenumber (cm⁻¹)")
    fig.supylabel("Random split seed")
    fig.savefig(dest / "selected_bands.png", dpi=300)
    plt.close(fig)


def draw_pair(pipe, test, dest):
    # Descriptive example fixed by visual distance alone, before reading any prediction.
    features = np.stack([roi_descriptor(p, 58) for p in test.image_path])
    dist = cdist(features, features)
    labels = test.label_id.to_numpy()
    dist[labels[:, None] == labels[None, :]] = np.inf
    a, b = np.unravel_index(dist.argmin(), dist.shape)
    pair = test.iloc[[a, b]].copy()
    _, spectra, _ = pipe._load_full(pair)
    fig = plt.figure(figsize=(9, 3.1), constrained_layout=True)
    panels = fig.add_gridspec(1, 3, width_ratios=[1, 1, 3.5])
    colors = ["#287166", "#aa562f"]
    ax = fig.add_subplot(panels[0, 2])
    scores = pipe.band_selector_.interval_scores_
    idx = pipe.band_selector_.selected_indices_
    kept = scores[scores.start_index.isin(idx)].sort_values(
        ["selection_frequency", "mean_contrast", "start_index"], ascending=[False, False, True])
    win = kept.iloc[0]
    local = idx[(idx >= win.start_index) & (idx <= win.end_index)]
    for i, row in enumerate(pair.itertuples()):
        view = fig.add_subplot(panels[0, i])
        roi = crop_center_roi(load_grayscale(resolve_path(row.image_path)), 58)
        view.imshow(roi, cmap="gray", interpolation="nearest")
        view.set_title(row.label)
        view.set_axis_off()
        ax.plot(pipe.reference_axis_[local], spectra[i, local], label=row.label, color=colors[i])
    ax.set_xlabel("Wavenumber (cm⁻¹)")
    ax.set_ylabel("Intensity (SNV)")
    ax.legend(frameon=False)
    fig.savefig(dest / "visually_matched_pair.png", dpi=300)
    plt.close(fig)
    pair["visual_distance"] = dist[a, b]
    pair["window_low"] = pipe.reference_axis_[local[0]]
    pair["window_high"] = pipe.reference_axis_[local[-1]]
    pair[["sample_id", "label", "visual_distance", "window_low", "window_high"]].to_csv(
        dest / "illustrated_pair.csv", index=False)


def heldout_contrast(pipe, split):
    """Describe held-out pairs after training; these labels never change the predictor."""
    _, training, _ = pipe._load_full(split["train"])
    test = split["test"]
    _, spectra, _ = pipe._load_full(test)
    ranges = np.ptp(training, axis=0)
    x = np.divide(spectra-training.min(axis=0), ranges, out=np.zeros_like(spectra), where=ranges>0)
    features = np.stack([roi_descriptor(p, 58) for p in test.image_path])
    dist = cdist(features, features)
    labels = test.label_id.to_numpy()
    classes = np.unique(labels)
    contrast = np.zeros(x.shape[1])
    for label in classes:
        group = np.flatnonzero(labels == label)
        for anchor in group:
            for other_label in classes[classes != label]:
                other = np.flatnonzero(labels == other_label)
                hit, miss = hit_miss_indices(dist, anchor, group, other, True)
                differences = np.abs(x[miss]-x[anchor]) - np.abs(x[hit]-x[anchor])
                contrast += differences.mean(axis=0) / (len(group)*len(classes)*(len(classes)-1))
    return contrast


def main():
    dest = OUT / "report"
    dest.mkdir(parents=True, exist_ok=True)
    config = load_config(SOURCE / "protocol.yaml")
    rows = cohort()
    scores, corrected, selections, case_rows, confusion, contrasts = [], [], [], [], [], []
    common_axis = None
    matching = []
    for seed in SEEDS:
        split = make_splits(config, rows, seed)
        matching.append(matching_audit(split["train"], seed))
        test = split["test"]
        target = test.label_id.to_numpy()
        image = pd.read_csv(resolve_path(f"outputs/occupancy_random/{seed}/test_predictions.csv"))
        if image.sample_id.tolist() != test.sample_id.tolist() or not np.array_equal(target, image.label_id):
            raise ValueError("unmatched image-only reference")
        correct = {"image": image[["p_image_0", "p_image_1"]].to_numpy().argmax(1) == target}
        for arm in ARMS:
            run = run_path(arm, seed)
            state = json.loads((run / "complete.json").read_text())
            data = read_predictions(run, test, config.data.classes, seed)
            pipe = PreprocessPipeline.load(run / "cache" / f"pipeline_seed{seed}.joblib")
            if common_axis is None:
                common_axis = pipe.reference_axis_
            np.testing.assert_array_equal(common_axis, pipe.reference_axis_)
            for part, expected in split.items():
                actual = pd.read_csv(run / "cache" / f"split_{part}_seed{seed}.csv")
                assert actual.sample_id.tolist() == expected.sample_id.tolist()
            selections.append(audit_selector(pipe, split["train"], arm, seed, dest))
            if arm == "chi2":
                gap = heldout_contrast(pipe, split)
            contrasts.append(dict(seed=seed, arm=arm, heldout_mean_contrast=gap[pipe.band_selector_.selected_indices_].mean()))
            if arm == "roi_interval" and seed == 42:
                draw_pair(pipe, test, dest)
            correct[arm] = data.y_pred.to_numpy() == target
            for output, prefix in (("deployed", "prob_"), ("network", "deep_prob_"), ("forest", "prior_prob_")):
                p = data[[prefix+c for c in config.data.classes]].to_numpy()
                p = p / p.sum(1, keepdims=True)
                m = compute_metrics(target, p.argmax(1), p, len(config.data.classes))
                cm = m.pop("confusion_matrix")
                if output == "deployed":
                    confusion.extend(dict(seed=seed, arm=arm, truth=i, prediction=j, count=n)
                                     for i, row in enumerate(cm) for j, n in enumerate(row))
                scores.append(dict(arm=arm, seed=seed, output=output, n=len(test), correct=int((p.argmax(1)==target).sum()),
                                   epoch=state["epoch"], alpha=state["alpha"], logloss=log_loss(target, p), **m))
        case_rows.append(pd.DataFrame({"seed": seed, "sample_id": test.sample_id, "label": target, **correct}))
        for arm in ARMS:
            for ref in ("image", *ARMS):
                if arm != ref:
                    fixed = int((correct[arm] & ~correct[ref]).sum())
                    lost = int((~correct[arm] & correct[ref]).sum())
                    corrected.append(dict(seed=seed, arm=arm, reference=ref, corrections=fixed,
                                          new_errors=lost, net=fixed-lost))
    bands = pd.concat(selections, ignore_index=True)
    bands.to_csv(dest / "selected_bands.csv", index=False)
    stability_rows = []
    for arm, group in bands.groupby("arm", sort=False):
        indices = [set(sub.native_index) for _, sub in group.groupby("seed")]
        bins = [set(np.floor((sub.wavenumber-500)/10).astype(int)) for _, sub in group.groupby("seed")]
        common, jaccard = stability(indices)
        shared_bins, bin_jaccard = stability(bins)
        stability_rows.append(dict(arm=arm, common_points=common, point_jaccard=jaccard,
            common_10cm_bins=shared_bins, bin_jaccard=bin_jaccard, union_10cm_bins=len(set.union(*bins))))
    draw_bands(bands, dest)
    pd.DataFrame(stability_rows).to_csv(dest / "stability.csv", index=False)
    pd.DataFrame(scores).to_csv(dest / "metrics.csv", index=False)
    pd.DataFrame(corrected).to_csv(dest / "paired_changes.csv", index=False)
    pd.DataFrame(confusion).to_csv(dest / "confusion.csv", index=False)
    pd.DataFrame(contrasts).to_csv(dest / "heldout_spectral_contrast.csv", index=False)
    pd.DataFrame(matching).to_csv(dest / "distance_matching.csv", index=False)
    pd.concat(case_rows, ignore_index=True).to_csv(dest / "per_sample_correct.csv", index=False)


if __name__ == "__main__":
    main()
