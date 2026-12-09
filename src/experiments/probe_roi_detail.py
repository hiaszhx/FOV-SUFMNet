"""Measure sensitivity to local ROI smoothing on the frozen ReliefF validation splits."""

import pandas as pd
import torch
from torch.nn import functional as F

from src.config import load_config
from src.experiments.run_ablation_innovations import SEEDS, loader_for
from src.experiments.run_paired_intervals import run_path
from src.features.pipeline import PreprocessPipeline
from src.models.build import build_model
from src.train.inference import calibrated_probability, model_inputs


def local_changes(image):
    """Return additive smoothing perturbations at the center and four peripheral sites."""
    if image.shape[1:] != (1, 64, 64):
        raise ValueError("This probe uses the standard 64 x 64 grayscale ROI input")
    grid = torch.arange(-4, 5, device=image.device, dtype=image.dtype)
    gaussian = (-grid.square() / 8).exp()
    gaussian /= gaussian.sum()
    kernel = (gaussian[:, None] * gaussian[None, :])[None, None]
    smooth = F.conv2d(F.pad(image, (4, 4, 4, 4), mode="reflect"), kernel)
    edge = torch.hann_window(18, periodic=False, device=image.device)[1:-1]
    window = edge[:, None] * edge[None, :]
    window /= window.max()
    changes = []
    for y, x in ((24, 24), (8, 8), (8, 40), (40, 8), (40, 40)):
        region = (..., slice(y, y + 16), slice(x, x + 16))
        change = torch.zeros_like(image)
        change[region] = window * (smooth[region] - image[region])
        changes.append(change)
    return changes


@torch.inference_mode()
def probe(seed, device):
    run = run_path("interval_relieff", seed)
    cfg = load_config(run / "config.yaml")
    checkpoint = torch.load(run / "checkpoints" / f"best_macro_f1_seed{seed}.pth",
                            map_location="cpu", weights_only=False)
    pipe = PreprocessPipeline.load(run / "cache" / f"pipeline_seed{seed}.joblib")
    rows = pd.read_csv(run / "cache" / f"split_val_seed{seed}.csv")
    model = build_model(cfg, pipe.spectrum_dim, pipe.abundance_dim, pipe.spectral_prior_dim, pipeline=pipe)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    records = []
    for batch in loader_for(cfg, pipe, rows, seed):
        inputs = model_inputs(model, batch, device)
        image = inputs["image"]
        labels = batch["label"].to(device)

        def predict(view):
            deep = model(**{**inputs, "image": view}).softmax(1)
            prob = calibrated_probability(deep, inputs["spectral_prior"], checkpoint["prior_alpha"])
            return prob.gather(1, labels[:, None]).flatten(), prob.argmax(1) == labels

        baseline, correct = predict(image)
        center, *periphery = local_changes(image)
        for site, peripheral in enumerate(periphery):
            center_norm = center.flatten(1).norm(dim=1)
            other_norm = peripheral.flatten(1).norm(dim=1)
            shared_norm = torch.minimum(center_norm, other_norm)
            for position, change, norm in (("center", center, center_norm), ("periphery", peripheral, other_norm)):
                matched = change * (shared_norm / norm.clamp_min(1e-12))[:, None, None, None]
                for strength, perturbation in (("full", change), ("equal_l2", matched)):
                    prob, perturbed_correct = predict(image + perturbation)
                    for i, sample_id in enumerate(batch["sample_id"]):
                        records.append((seed, sample_id, site, strength, position, correct[i].item(),
                                        perturbed_correct[i].item(), (baseline[i] - prob[i]).item()))
    return records


if __name__ == "__main__":
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = [row for seed in SEEDS for row in probe(seed, device)]
    table = pd.DataFrame(records, columns=["seed", "sample_id", "site", "strength", "position",
                                           "original_correct", "perturbed_correct", "probability_drop"])
    print(table.groupby(["seed", "strength", "position"]).agg(
        n=("sample_id", "nunique"), baseline_acc=("original_correct", "mean"),
        perturbed_acc=("perturbed_correct", "mean"), drop=("probability_drop", "mean"),
    ).to_string(float_format="{:.6f}".format))
