"""Train-only interval scoring with spectral or visual hit/miss neighbours."""
import cv2
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

from ..data.image_io import crop_center_roi, load_grayscale
from ..utils.paths import resolve_path


METHODS = {"interval_relieff", "roi_interval", "roi_interval_shuffled"}
WIDTH = 33
REPEATS = 24
TRAIN_FRACTION = .8
NEIGHBORS = 5


def roi_descriptor(path, roi_size):
    roi = crop_center_roi(load_grayscale(resolve_path(path)), roi_size)
    residual = roi - cv2.medianBlur(roi.astype("uint8"), 15).astype("float32")
    smooth = cv2.GaussianBlur(residual, (3, 3), .8)
    y, x = np.indices(roi.shape)
    r = np.hypot(y-(roi_size-1)/2, x-(roi_size-1)/2)
    peak = np.argmax(np.where(r <= roi_size/4, np.abs(smooth)/(1+(r/10)**2), -1))
    cy, cx = np.unravel_index(peak, roi.shape)
    patch = cv2.getRectSubPix(residual, (24, 24), (float(cx), float(cy)))
    appearance = cv2.resize(patch, (8, 8), interpolation=cv2.INTER_AREA).ravel()
    dx = cv2.Sobel(patch, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(patch, cv2.CV_32F, 0, 1)
    magnitude, angle = cv2.cartToPolar(dx, dy, angleInDegrees=True)
    bins = ((angle % 180) * (8/180)).astype(int).clip(0, 7)
    histograms = []
    for row in (0, 12):
        for col in (0, 12):
            tile = np.s_[row:row+12, col:col+12]
            histograms.append(np.bincount(bins[tile].ravel(), weights=magnitude[tile].ravel(), minlength=8))
    gradients = np.concatenate(histograms)
    return np.r_[appearance/(np.linalg.norm(appearance)+1e-8), gradients/(np.linalg.norm(gradients)+1e-8)]


def within_class_shuffle(labels, rng):
    permutation = np.arange(len(labels))
    for label in np.unique(labels):
        members = rng.permutation(np.flatnonzero(labels == label))
        permutation[members] = np.roll(members, 1)
    return permutation


def native_windows(axis):
    steps = np.diff(axis)
    if not np.all(np.isfinite(axis)) or not len(steps) or np.any(steps <= 0):
        raise ValueError("interval selection requires a strictly increasing native wavenumber axis")
    parts = np.split(np.arange(len(axis)), np.flatnonzero(steps > 3*np.median(steps))+1)
    return [part[i:i+WIDTH] for part in parts for i in range(0, len(part), WIDTH)]


def hit_miss_indices(distances, anchor, members, other, visually_matched):
    same = members[members != anchor]
    k = min(NEIGHBORS, len(same), len(other))
    miss = other[np.argsort(distances[anchor, other], kind="stable")[:k]]
    if not visually_matched:
        return same[np.argsort(distances[anchor, same], kind="stable")[:k]], miss
    gaps = np.abs(distances[anchor, same, None] - distances[anchor, miss])
    hits = []
    for j in range(k):
        index = np.argmin(gaps[:, j])
        hits.append(same[index])
        gaps[index, :] = np.inf
    return np.array(hits), miss


def score_intervals(spectrum, labels, axis, budget, seed, method, descriptors=None):
    labels = np.asarray(labels)
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) < 2 or counts.min() < 2:
        raise ValueError("interval ReliefF requires two or more samples in each class")
    windows = native_windows(axis)
    # Each interval stores mean per-point absolute differences for training pairs.
    # Column range scaling matches the continuous-feature ReliefF difference.
    ranges = np.ptp(spectrum, axis=0)
    x = np.divide(spectrum-spectrum.min(axis=0), ranges, out=np.zeros_like(spectrum), where=ranges>0)
    delta = np.stack([squareform(pdist(x[:, win], metric="cityblock") / len(win)).astype(np.float32)
                      for win in windows], axis=-1)
    visual = method != "interval_relieff"
    if visual:
        if descriptors is None or len(descriptors) != len(labels):
            raise ValueError("paired interval training requires aligned ROI descriptors")
        permutation = np.arange(len(labels))
        if method == "roi_interval_shuffled":
            permutation = within_class_shuffle(labels, np.random.default_rng(seed + 1103))
        distances = squareform(pdist(descriptors[permutation]))
    else:
        permutation = None
        distances = np.average(delta, axis=-1, weights=[len(w) for w in windows])
    rng = np.random.default_rng(seed)
    scores = np.zeros((REPEATS, len(windows)))
    for repeat in range(REPEATS):
        groups = [rng.choice(np.flatnonzero(labels == label), max(2, int(n*TRAIN_FRACTION)),
                             replace=False) for label, n in zip(classes, counts)]
        for i, group in enumerate(groups):
            for anchor in group:
                for j, other in enumerate(groups):
                    if i == j:
                        continue
                    hit, miss = hit_miss_indices(distances, anchor, group, other, visual)
                    contrast = (delta[anchor, miss] - delta[anchor, hit]).mean(axis=0)
                    scores[repeat] += contrast / (len(groups)*(len(groups)-1)*len(group))
    # Use the fraction of repeated subsets selecting a window, then mean contrast.
    def choose(order):
        selected = []
        remaining = min(budget, len(axis))
        for i in order:
            idx = windows[i][:remaining]
            selected.append((i, idx))
            remaining -= len(idx)
            if not remaining:
                break
        return selected
    votes = np.zeros(len(windows))
    for row in scores:
        for i, indices in choose(np.argsort(-row, kind="stable")):
            votes[i] += len(indices)/len(windows[i])
    freq = votes / REPEATS
    mean = scores.mean(axis=0)
    selected = choose(np.lexsort((np.arange(len(windows)), -mean, -freq)))
    indices = np.sort(np.concatenate([idx for _, idx in selected]))
    table = pd.DataFrame({"start_index": [w[0] for w in windows], "end_index": [w[-1] for w in windows],
                          "wavenumber_min": [axis[w[0]] for w in windows],
                          "wavenumber_max": [axis[w[-1]] for w in windows],
                          "mean_contrast": mean, "selection_frequency": freq})
    return indices, np.repeat(mean, [len(w) for w in windows]), table, permutation
