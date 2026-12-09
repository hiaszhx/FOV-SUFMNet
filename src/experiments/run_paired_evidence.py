"""Freeze train/validation-only paired evidence heads, then evaluate the random test splits."""
import argparse
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits

from src.config import load_config
from src.experiments.run_ablation_innovations import SEEDS, freeze, loader_for
from src.experiments.run_roi_detail import baseline_run
from src.features.paired_evidence import PairedEvidence
from src.features.pipeline import PreprocessPipeline
from src.models.build import build_model
from src.train.inference import calibrated_probability, inference_precision, model_inputs
from src.train.metrics import compute_metrics
from src.utils.paths import resolve_path, select_device

OUT = resolve_path("outputs/paired_evidence_random")
ARMS = ("raw_joint", "spectrum_only", "additive", "shuffled", "paired")
BETAS = (0., .25, .5, .75, 1.)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_heads(path, seeds, arms):
    hashes = json.loads(path.read_text())
    for seed in seeds:
        for arm in arms:
            head = path.parent / str(seed) / (arm + ".joblib")
            if digest(head) != hashes[str(seed)][arm]:
                raise ValueError(f"Frozen evidence head does not match its manifest: {head}")
    return hashes


def setup(seed, base=None):
    base = baseline_run(seed) if base is None else base
    cfg = load_config(base / "config.yaml")
    assert cfg.band_selection.method == "interval_relieff" and cfg.band_selection.top_k == 660
    assert not cfg.model.mixstyle_enabled and not cfg.style_crossfit.enabled and cfg.train.ensemble_folds == 1
    assert not cfg.model.use_context and not cfg.model.use_image_stats and not cfg.spectral_prior.use_context
    path = base / "checkpoints" / f"best_macro_f1_seed{seed}.pth"
    checkpoint_hash = digest(path)
    assert checkpoint_hash == json.loads((base / "complete.json").read_text())["checkpoint_sha256"]
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    cache = base / "cache" / f"pipeline_seed{seed}.joblib"
    pipe = PreprocessPipeline.load(cache)
    model = build_model(cfg, pipe.spectrum_dim, pipe.abundance_dim, pipe.spectral_prior_dim, pipeline=pipe)
    model.load_state_dict(checkpoint["model_state"])
    device = select_device(cfg.project.device)
    model.to(device).eval()
    return cfg, pipe, model, device, checkpoint["prior_alpha"], checkpoint_hash, digest(cache)


@torch.inference_mode()
def extract(seed, partition, setup_values, base_run=None):
    cfg, pipe, model, device, alpha, *_ = setup_values
    base_run = baseline_run(seed) if base_run is None else base_run
    path = base_run / "cache" / f"split_{partition}_seed{seed}.csv"
    rows = pd.read_csv(path)
    if partition == "train":
        assert set(rows.sample_id) == set(pipe.spectral_prior_oof_)
    arrays = {k: [] for k in ("spectrum", "image", "image_feature", "base")}
    with inference_precision(device):
        for batch in loader_for(cfg, pipe, rows, seed):
            inputs = model_inputs(model, batch, device)
            if partition == "train":
                # Only the image embedding is needed from training samples.
                feature = model.image_encoder(inputs["image"])
            else:
                logits, features = model(**inputs, return_features=True)
                feature = features["image"]
                prob = calibrated_probability(logits.softmax(1), inputs["spectral_prior"], alpha)
                arrays["base"].append(prob.cpu().numpy())
            arrays["image_feature"].append(feature.cpu().numpy())
            arrays["spectrum"].append(batch["spectrum"][:, 0].numpy())
            arrays["image"].append(batch["image"].numpy())
    return rows, {k: np.concatenate(v) for k, v in arrays.items() if v}


def select(seed, arms=ARMS, output=OUT, base_run=None):
    state = setup(seed, base_run)
    pipe = state[1]
    train, x = extract(seed, "train", state, base_run)
    valid, v = extract(seed, "val", state, base_run)
    assert set(train.sample_id).isdisjoint(valid.sample_id)
    dest = output / str(seed)
    dest.mkdir(parents=True, exist_ok=True)
    validation = []
    for arm in arms:
        head = PairedEvidence(pipe.band_selector_.selected_indices_, pipe.selected_wavenumbers_, arm)
        head.fit(x["spectrum"], x["image"], x["image_feature"], train.label_id)
        ev = head.evidence(v["spectrum"], v["image"], v["image_feature"])
        results = []
        for beta in BETAS:
            head.beta = beta
            p = head.probabilities(v["base"], ev)
            metrics = compute_metrics(valid.label_id, p.argmax(1), p, p.shape[1])
            loss = log_loss(valid.label_id, p)
            results.append((metrics["macro_f1"], -loss, -beta))
            validation.append(dict(arm=arm, beta=beta, scale=head.scale, correct=int((p.argmax(1)==valid.label_id).sum()),
                                   macro_f1=metrics["macro_f1"], nll=loss))
        head.beta = -max(results)[2]
        head.checkpoint_sha256, head.pipeline_sha256 = state[-2:]
        path = dest / (arm + ".joblib")
        tmp = path.with_suffix(".tmp")
        joblib.dump(head, tmp)
        tmp.replace(path)
        print(seed, arm, "validation", max(results), flush=True)
    pd.DataFrame(validation).to_csv(dest / "validation.csv", index=False)
    return {arm: digest(dest / (arm + ".joblib")) for arm in arms}


def evaluate(seed, hashes, arms=ARMS, output=OUT, base_run=None):
    base_run = baseline_run(seed) if base_run is None else base_run
    state = setup(seed, base_run)
    test, values = extract(seed, "test", state, base_run)
    base = values["base"]
    dest = output / str(seed)
    frame = test[["sample_id", "label_id"]].copy()
    past = pd.read_csv(base_run / "tables" / f"main_predictions_seed{seed}.csv")
    np.testing.assert_array_equal(frame.sample_id, past.sample_id)
    np.testing.assert_array_equal(base.argmax(1), past.y_pred)
    for i in range(base.shape[1]):
        frame[f"baseline_{i}"] = base[:, i]
    for arm in arms:
        path = dest / (arm + ".joblib")
        if digest(path) != hashes[arm]:
            raise ValueError(f"Changed head: {path}")
        head = joblib.load(path)
        assert (head.checkpoint_sha256, head.pipeline_sha256) == state[-2:]
        ev = head.evidence(values["spectrum"], values["image"], values["image_feature"])
        prob = head.probabilities(base, ev)
        for i in range(base.shape[1]):
            frame[f"{arm}_{i}"] = prob[:, i]
            frame[f"{arm}_head_{i}"] = softmax(ev, axis=1)[:, i]
        # Each test observation must produce the same result as a singleton.
        individual = np.concatenate([head.probabilities(base[j:j+1], head.evidence(
            values["spectrum"][j:j+1], values["image"][j:j+1], values["image_feature"][j:j+1]))
            for j in range(len(test))])
        np.testing.assert_allclose(individual, prob, atol=1e-8, rtol=0)
        np.testing.assert_array_equal(individual.argmax(1), prob.argmax(1))
    frame.to_csv(dest / "predictions.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select", "evaluate"))
    phase = parser.parse_args().phase
    torch.set_num_threads(2)
    lock = OUT / "frozen_heads.json"
    with threadpool_limits(limits=2):
        if phase == "select":
            if lock.exists():
                frozen_heads(lock, SEEDS, ARMS)
                return
            hashes = {str(seed): select(seed) for seed in SEEDS}
            freeze(lock, json.dumps(hashes, sort_keys=True, indent=2).encode())
        else:
            hashes = frozen_heads(lock, SEEDS, ARMS)
            for seed in SEEDS:
                evaluate(seed, hashes[str(seed)])


if __name__ == "__main__":
    main()
