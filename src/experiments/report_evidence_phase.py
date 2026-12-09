"""Recompute the fixed evidence and phase comparisons from per-observation predictions."""
import json
import time

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits
from torch.utils.data import default_collate

from src.experiments.confirm_paired_evidence import CONFIRM, NEW_SEEDS, RAW_ARMS, reference
from src.experiments.run_paired_evidence import ARMS, OUT, SEEDS, digest, extract, setup
from src.experiments.run_phase_average import OUT as PHASE_OUT
from src.train.metrics import compute_metrics
from src.train.datamodule import build_dataset
from src.train.inference import calibrated_probability, inference_precision, model_inputs
from src.features.pipeline import _RAW_CACHE
from src.utils.paths import resolve_path


@torch.inference_mode()
def verify_raw_head(seed):
    base = reference(seed)
    cfg, pipe, model, device, alpha, *_ = setup(seed, base)
    rows = pd.read_csv(base / "cache" / f"split_test_seed{seed}.csv")
    ds = build_dataset(cfg, rows, pipe, train=False)
    batch = default_collate([ds[i] for i in range(len(ds))])
    head = joblib.load(CONFIRM / str(seed) / "raw_joint.joblib")
    frame = pd.read_csv(CONFIRM / str(seed) / "predictions.csv")
    stored = frame[[f"raw_joint_{j}" for j in range(len(cfg.data.classes))]].to_numpy()
    records = []
    for target in dict.fromkeys(("cpu", device)):
        model.to(target)
        inputs = model_inputs(model, batch, target)
        worst = 0.
        archived_error = 0.
        with inference_precision(target):
            for attempt, size in enumerate((len(ds), 1, 2, 16, len(ds))):
                order = np.random.default_rng(seed+size).permutation(len(ds)) if attempt else np.arange(len(ds))
                chunks = []
                for start in range(0, len(order), size):
                    idx = torch.as_tensor(order[start:start+size], device=target)
                    view = {k: v.index_select(0, idx) for k, v in inputs.items()}
                    logits, f = model(**view, return_features=True)
                    p = calibrated_probability(logits.softmax(1), view["spectral_prior"], alpha)
                    evidence = head.evidence(view["spectrum"][:, 0].cpu().numpy(),
                                             view["image"].cpu().numpy(), f["image"].cpu().numpy())
                    chunks.append(head.probabilities(p.cpu().numpy(), evidence))
                replayed = np.concatenate(chunks)[np.argsort(order)]
                np.testing.assert_array_equal(replayed.argmax(1), stored.argmax(1))
                if attempt == 0:
                    full_batch = replayed
                np.testing.assert_allclose(replayed, full_batch, rtol=0, atol=1e-5 if target == "cpu" else 1e-3)
                np.testing.assert_allclose(replayed, stored, rtol=0, atol=1e-3)
                worst = max(worst, float(np.abs(replayed-full_batch).max()))
                archived_error = max(archived_error, float(np.abs(replayed-stored).max()))
        records.append(dict(seed=seed, device=target, n=len(ds), max_batch_error=worst,
                            max_saved_error=archived_error, beta=head.beta))
    return records


def time_predictor():
    from scripts.predict_one import predict_result
    base = reference(42)
    path = CONFIRM / "42" / "raw_joint.joblib"
    rows = pd.read_csv(base / "cache" / "split_test_seed42.csv")
    timings = []
    for i in range(40):
        row = rows.iloc[i]
        arms = ("baseline", "raw_joint") if i % 2 == 0 else ("raw_joint", "baseline")
        for arm in arms:
            _RAW_CACHE.pop(str(resolve_path(row.spectrum_path)), None)
            start = time.perf_counter()
            predict_result(row.image_path, row.spectrum_path, config=str(base / "config.yaml"),
                           checkpoint=str(base / "checkpoints" / "best_macro_f1_seed42.pth"),
                           evidence_head=str(path) if arm == "raw_joint" else None)
            if i >= 10:
                timings.append(dict(arm=arm, repetition=i-10, end_to_end_ms=1000*(time.perf_counter()-start),
                                    extra_bytes=path.stat().st_size if arm == "raw_joint" else 0))
    return timings


def phase_predictions(seed):
    compared = None
    for prefix, run in (("standard", reference(seed)), ("retrained", PHASE_OUT / str(seed))):
        state = setup(seed, run)
        for mode in ("single", "integrated"):
            state[2].roi_phase_average = mode == "integrated"
            test, values = extract(seed, "test", state, run)
            if compared is None:
                compared = test[["sample_id", "label_id"]].copy()
            np.testing.assert_array_equal(compared.sample_id, test.sample_id)
            prob = values["base"]
            if (prefix == "retrained") == (mode == "integrated"):
                train_table = pd.read_csv(run / "tables" / f"main_predictions_seed{seed}.csv")
                np.testing.assert_array_equal(prob.argmax(1), train_table.y_pred)
            for j in range(prob.shape[1]):
                compared[f"{prefix}_{mode}_{j}"] = prob[:, j]
    compared.to_csv(PHASE_OUT / str(seed) / "phase_predictions.csv", index=False)
    return compared


def draw_validation(metrics, dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5), sharey=True, constrained_layout=True)
    colors = {"baseline": "#656973", "raw_joint": "#126b66"}
    for ax, study, title in zip(axes, ("discovery", "additional"),
                                ("Original development splits", "Additional random splits")):
        groups = metrics[metrics.study == study].pivot(index="seed", columns="arm", values="correct")
        for pos, (seed, group) in enumerate(groups.iterrows()):
            values = [int(group.baseline), int(group.raw_joint)]
            ax.plot([pos-.13, pos+.13], values, color="#979da1", zorder=1)
            for dx, arm, k, marker, label in ((-.13, "baseline", 0, "o", "Standard"),
                                               (.13, "raw_joint", 1, "s", "Paired evidence")):
                ax.scatter(pos+dx, values[k], color=colors[arm], marker=marker, s=46,
                           label=label if pos == 0 else None, zorder=2)
        ax.set_xticks(range(len(groups)), labels=[str(i) for i in groups.index])
        ax.set_xlabel("Random split seed")
        ax.set_xlim(-.45, len(groups)-.55)
        ax.set_title(title, fontsize=11)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Correct predictions out of 47")
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.savefig(dest / "paired_random_splits.png", dpi=300)
    plt.close(fig)


def main():
    torch.set_num_threads(2)
    results, paired, changed = [], [], []

    def score(study, seed, frame, arms):
        split = pd.read_csv(reference(seed) / "cache" / f"split_test_seed{seed}.csv")
        np.testing.assert_array_equal(frame.sample_id, split.sample_id)
        labels = frame.label_id.to_numpy()
        np.testing.assert_array_equal(labels, split.label_id)
        classes = len(np.unique(labels))
        flags = {}
        for arm in arms:
            prob = frame[[f"{arm}_{j}" for j in range(classes)]].to_numpy()
            np.testing.assert_allclose(prob.sum(axis=1), 1., atol=1e-6)
            predicted = prob.argmax(1)
            stats = compute_metrics(labels, predicted, prob, classes)
            cm = np.asarray(stats.pop("confusion_matrix"))
            flags[arm] = predicted == labels
            results.append(dict(study=study, seed=seed, arm=arm, n=len(labels), correct=int(cm.trace()),
                                nll=log_loss(labels, prob / prob.sum(axis=1, keepdims=True)),
                                confusion=json.dumps(cm.tolist()), **stats,
                                **{f"recall_class_{j}": cm[j, j] / cm[j].sum() for j in range(classes)}))
        for arm in arms[1:]:
            refs = [arms[0]]
            if arm == "raw_joint" and "raw_additive" in flags:
                refs.extend(["raw_additive", "raw_shuffled", "matched_raw_additive", "matched_raw_shuffled"])
            for ref in refs:
                fixes, new_errors = flags[arm] & ~flags[ref], flags[ref] & ~flags[arm]
                paired.append(dict(study=study, seed=seed, reference=ref, arm=arm, fixes=int(fixes.sum()),
                                   new_errors=int(new_errors.sum()), net=int(fixes.sum() - new_errors.sum())))
                for j in np.flatnonzero(fixes | new_errors):
                    changed.append(dict(study=study, seed=seed, reference=ref, arm=arm,
                                        sample_id=frame.sample_id.iloc[j], label=labels[j], fixed=bool(fixes[j])))

    with threadpool_limits(limits=2):
        for root, seeds, arms in ((OUT, SEEDS, ARMS), (CONFIRM, (*SEEDS, *NEW_SEEDS), RAW_ARMS)):
            hashes = json.loads((root / "frozen_heads.json").read_text())
            for seed in seeds:
                for arm in arms:
                    assert hashes[str(seed)][arm] == digest(root / str(seed) / (arm + ".joblib"))
                table = pd.read_csv(root / str(seed) / "predictions.csv")
                if root == CONFIRM and seed in SEEDS:
                    original = pd.read_csv(OUT / str(seed) / "predictions.csv")
                    np.testing.assert_allclose(table[["raw_joint_0", "raw_joint_1"]],
                                               original[["raw_joint_0", "raw_joint_1"]], atol=1e-8)
                label = "discovery" if root == OUT else ("additional" if seed in NEW_SEEDS else "posthoc")
                matched = ["matched_" + arm for arm in arms] if root == CONFIRM else []
                score(label, seed, table, ["baseline", *arms, *matched])
        for seed in SEEDS:
            score("phase", seed, phase_predictions(seed), ["standard_single", "standard_integrated",
                                                         "retrained_single", "retrained_integrated"])
        checks = [check for seed in (*SEEDS, *NEW_SEEDS) for check in verify_raw_head(seed)]
        timings = time_predictor()
    dest = OUT / "report"
    dest.mkdir(exist_ok=True)
    metrics = pd.DataFrame(results)
    metrics.to_csv(dest / "metrics.csv", index=False)
    summary = metrics.groupby(["study", "arm"])[["accuracy", "macro_f1", "precision", "recall", "auc", "nll"]].agg(["mean", "std"])
    summary.columns = ["_".join(pair) for pair in summary.columns]
    summary.to_csv(dest / "summary.csv")
    pd.DataFrame(paired).to_csv(dest / "paired_changes.csv", index=False)
    pd.DataFrame(changed).to_csv(dest / "changed_samples.csv", index=False)
    pd.DataFrame(checks).to_csv(dest / "replay.csv", index=False)
    pd.DataFrame(timings).to_csv(dest / "latency.csv", index=False)
    draw_validation(metrics, dest)
    print(metrics.pivot_table(index=["study", "arm"], columns="seed", values="correct"))


if __name__ == "__main__":
    main()
