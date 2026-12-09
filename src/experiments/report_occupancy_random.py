"""Measure apparent target area and test its association with paired spectral gain."""
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import softmax
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import log_loss

from src.data.image_io import crop_center_roi, load_grayscale
from src.experiments.run_occupancy_random import OUT, STUDY, SEEDS
from src.train.metrics import compute_metrics
from src.utils.paths import resolve_path


def segment(roi, fraction=0.50, window=15, reject_lines=True):
    """Measure a connected half-peak thermal footprint; return an empty mask if unresolved."""
    image = roi.astype("uint8")
    residual = (image.astype(float) - cv2.medianBlur(image, window))
    smooth = cv2.GaussianBlur(residual, (3, 3), 0.75)
    y, x = np.indices(image.shape)
    radius = np.hypot(x - (image.shape[1]-1)/2, y - (image.shape[0]-1)/2)
    ring = smooth[radius >= 20]
    smooth -= np.median(ring)
    sigma = max(1., 1.4826 * np.median(np.abs(ring - np.median(ring))))
    score = np.where(radius <= 16, np.abs(smooth) / (1 + (radius / 12)**2), -1)
    for _ in range(12):
        peak = np.unravel_index(score.argmax(), score.shape)
        amplitude = abs(smooth[peak])
        if score[peak] < 0 or amplitude < 3 * sigma:
            break
        mask = np.sign(smooth[peak]) * smooth >= max(fraction * amplitude, 2 * sigma)
        _, components, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"), connectivity=8)
        component = components[peak]
        x0, y0, w, h, count = stats[component]
        result = components == component
        edge = x0 == 0 or y0 == 0 or x0+w == roi.shape[1] or y0+h == roi.shape[0]
        streak = max(w, h) >= 14 and max(w, h) > 6*min(w, h)
        if count >= 2 and (not reject_lines or not (edge or streak)):
            return result
        if not reject_lines:
            break
        score[result] = -1
    return np.zeros_like(image, dtype=bool)


def measure(cohort):
    records = []
    training_sets = [set(pd.read_csv(STUDY / "random" / "baseline" / str(seed) / "cache" /
                                     f"split_train_seed{seed}.csv").sample_id) for seed in SEEDS]
    shared = cohort[cohort.sample_id.isin(set.intersection(*training_sets))]
    example = shared.groupby(["scene_id", "label"], group_keys=False).sample(n=2, random_state=42)
    example = example.sort_values(["scene_id", "label", "sample_id"])
    fig, axes = plt.subplots(6, 4, figsize=(8, 11), constrained_layout=True)
    ids = dict(zip(example.sample_id, axes.flat))
    for row in cohort.itertuples():
        roi = crop_center_roi(load_grayscale(resolve_path(row.image_path)), 58)
        masks = {name: segment(roi, fraction, window) for name, fraction, window in (
            ("q", .5, 15), ("q35", .35, 15), ("q65", .65, 15), ("q21", .5, 21))}
        masks["q_before_audit"] = segment(roi, reject_lines=False)
        area = {key: m.mean() if m.any() else np.nan for key, m in masks.items()}
        records.append({"sample_id": row.sample_id, **area})
        if row.sample_id in ids:
            ax = ids[row.sample_id]
            ax.imshow(roi, cmap="gray", interpolation="nearest", vmin=np.percentile(roi, 2), vmax=roi.max())
            if masks["q"].any():
                ax.contour(masks["q"], levels=[.5], colors=["#12bfa8"], linewidths=.8)
            ax.set_title(f"{row.scene_id} {row.label}  {100*area['q']:.2f}%", fontsize=8)
            ax.set_axis_off()
    fig.savefig(OUT / "training_masks.png", dpi=200)
    plt.close(fig)
    example[["sample_id", "scene_id", "label"]].to_csv(OUT / "mask_audit_samples.csv", index=False)
    data = pd.DataFrame(records).set_index("sample_id")
    data.to_csv(OUT / "apparent_area.csv")
    return data


def nll(p, labels):
    return -np.log(np.clip(p[np.arange(len(p)), labels], 1e-12, 1))


def temp_prob(p, temperature):
    return softmax(np.log(np.clip(p, 1e-12, 1)) / temperature, axis=1)


def rank_test(frame, area, gain, seed):
    obs = frame.dropna(subset=[area, gain])
    pooled = spearmanr(obs[area], obs[gain]).statistic
    pairs = []
    for _, group in obs.groupby(["label_id", "scene_id"]):
        if len(group) < 3 or min(group[area].nunique(), group[gain].nunique()) < 2:
            continue
        ranks = [rankdata(group[col]) for col in (area, gain)]
        a, b = [(v-v.mean())/v.std() for v in ranks]
        pairs.append((a, b))
    count = sum(len(a) for a, _ in pairs)
    if count == 0:
        return dict(n=len(obs), pooled=pooled, n_within=0, cells=0, within=np.nan, p=np.nan)
    actual = sum(a @ b for a, b in pairs) / count
    rng = np.random.default_rng(seed)
    null = np.zeros(4999)
    for a, b in pairs:
        draws = np.argsort(rng.random((len(null), len(b))), axis=1)
        null += np.sum(a * b[draws], axis=1) / count
    return dict(n=len(obs), pooled=pooled, n_within=count, cells=len(pairs), within=actual,
                p=(1 + np.count_nonzero(np.abs(null) >= abs(actual)-1e-12))/(1+len(null)))


def prob_inputs(frame):
    result = []
    for name in ("image", "both"):
        p = frame.filter(regex="^" + name + "_[0-9]+$").to_numpy(dtype=float)
        assert np.isfinite(p).all() and (p >= 0).all()
        totals = p.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(totals, 1., rtol=0, atol=2e-6)
        result.append(p / totals)
    return result


def blend(image, both, w):
    return image + np.asarray(w).reshape(-1, 1) * (both-image)


def fit_rules(val, z):
    image, both = prob_inputs(val)
    y = val.label_id.to_numpy()
    grid = np.linspace(0, 1, 11)
    constant = min(grid, key=lambda w: nll(blend(image, both, w), y).mean())
    def objective(pair):
        lo, hi = pair
        return nll(blend(image, both, lo + z*(hi-lo)), y).mean() + .01*(hi-lo)**2
    lo, hi = min(((a, b) for a in grid for b in grid), key=objective)
    logbase = np.log(np.clip(blend(image, both, constant), 1e-12, 1))
    def direct_loss(slope):
        p = softmax(logbase + (z[:, None]-.5)*slope, axis=1)
        return nll(p, y).mean() + .01*np.sum(slope**2)
    fit = minimize(direct_loss, np.zeros(both.shape[1]), method="BFGS")
    if not fit.success:
        raise ValueError(f"direct occupancy fit failed: {fit.message}")
    temperature = [minimize_scalar(lambda t: nll(temp_prob(p, t), y).mean(),
                     bounds=(.25, 4), method="bounded").x for p in (image, both)]
    return dict(constant=constant, low=lo, high=hi, slope=fit.x.tolist(), temperature=temperature)


def evaluate_seed(seed, area):
    dest = OUT / str(seed)
    frames = {part: pd.read_csv(dest / f"{part}_inputs.csv").join(area, on="sample_id", validate="one_to_one")
              for part in ("val", "test")}
    train_ids = pd.read_csv(STUDY / "random" / "baseline" / str(seed) / "cache" / f"split_train_seed{seed}.csv").sample_id
    qtrain = area.loc[train_ids, "q"].dropna()
    low, median, high = qtrain.quantile([.2, .5, .8])
    if high <= low:
        raise ValueError("insufficient training area variation")
    def scale(q):
        return np.clip((q.fillna(median).to_numpy()-low)/(high-low), 0, 1)
    rules = fit_rules(frames["val"], scale(frames["val"].q))
    rules.update(train_q20=low, train_median=median, train_q80=high)
    (dest / "rules.json").write_text(json.dumps(rules, indent=2), encoding="utf-8")
    scores, tests, stratified = [], [], []
    for part, frame in frames.items():
        image, both = prob_inputs(frame)
        y = frame.label_id.to_numpy()
        z = scale(frame.q)
        constant = blend(image, both, rules["constant"])
        weights = rules["low"] + z*(rules["high"]-rules["low"])
        direct = softmax(np.log(np.clip(constant, 1e-12, 1)) + (z[:, None]-.5)*rules["slope"], axis=1)
        choices = {"image": image, "standard": both, "constant": constant, "direct": direct,
                   "gate": blend(image, both, weights)}
        frame["gate_weight"] = weights
        frame["gain"] = nll(image, y) - nll(both, y)
        ti, tb = rules["temperature"]
        frame["gain_temperature"] = nll(temp_prob(image, ti), y) - nll(temp_prob(both, tb), y)
        for name, probs in choices.items():
            metrics = compute_metrics(y, probs.argmax(1), probs, probs.shape[1])
            metrics.pop("confusion_matrix")
            scores.append(dict(seed=seed, split=part, method=name, logloss=log_loss(y, probs),
                               correct=int((probs.argmax(1)==y).sum()), **metrics))
            for c in range(probs.shape[1]):
                frame[f"p_{name}_{c}"] = probs[:, c]
        for q, gain in (("q", "gain"), ("q35", "gain"), ("q65", "gain"), ("q21", "gain"),
                        ("q_before_audit", "gain"), ("q", "gain_temperature")):
            tests.append(dict(seed=seed, split=part, area=q, gain=gain, **rank_test(frame, q, gain, seed)))
        for (date, cls), g in frame.dropna(subset=["q"]).groupby(["scene_id", "label_id"]):
            corr = spearmanr(g.q, g.gain).statistic if len(g)>=3 and min(g.q.nunique(),g.gain.nunique())>1 else np.nan
            stratified.append(dict(seed=seed, split=part, date=date, label_id=cls, n=len(g),
                                   median_area=g.q.median(), mean_gain=g.gain.mean(), rho=corr))
        frame.to_csv(dest / f"{part}_predictions.csv", index=False)
    return scores, tests, stratified


def plot_gain(frame):
    fig, axes = plt.subplots(2, 3, figsize=(9, 5.4), sharex=True, sharey=True, constrained_layout=True)
    for ax, (date, subset) in zip(axes.flat, frame.groupby("scene_id")):
        for name, label, marker in (("dove", 0, "o"), ("UAV", 1, "^")):
            rows = subset[subset.label_id==label]
            ax.scatter(100*rows.q, rows.gain, label=name, marker=marker, s=27, alpha=.8)
        ax.axhline(0, color="0.45", lw=.7)
        ax.set_title(str(date))
    axes[0, 0].set_xscale("log")
    axes[0, 0].set_xticks([.2, .4, .8, 1.6, 3.2], labels=["0.2", "0.4", "0.8", "1.6", "3.2"])
    axes[0, 0].legend(frameon=False)
    fig.supxlabel("Apparent thermal footprint (% of central ROI, log scale)")
    fig.supylabel("Gain in true-class log probability (nats)")
    fig.savefig(OUT / "gain_by_date_seed42.png", dpi=250)
    plt.close(fig)


def main():
    area = measure(pd.read_csv(STUDY / "cohort.csv"))
    scores, tests, strata = [], [], []
    for seed in SEEDS:
        s, t, g = evaluate_seed(seed, area)
        scores.extend(s)
        tests.extend(t)
        strata.extend(g)
    pd.DataFrame(scores).to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(tests).to_csv(OUT / "association.csv", index=False)
    pd.DataFrame(strata).to_csv(OUT / "within_date_class.csv", index=False)
    plot_gain(pd.read_csv(OUT / "42" / "test_predictions.csv"))


if __name__ == "__main__":
    main()
