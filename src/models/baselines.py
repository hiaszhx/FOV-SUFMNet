"""Classical scikit-learn baselines operating on spectral features."""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ..train.metrics import compute_metrics


def _svm():
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True))


def build_sklearn_baseline(name: str):
    """Return ``(estimator, feature_key)`` where feature_key in {spectrum, abundance}."""
    name = name.lower()
    if name == "svm":
        return _svm(), "spectrum"
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, random_state=0), "spectrum"
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=5), "spectrum"
    if name == "pca_svm":
        return make_pipeline(StandardScaler(), PCA(n_components=32), SVC(kernel="rbf", probability=True)), "spectrum"
    if name == "chi2_svm":
        # spectrum is already chi2-selected by the pipeline.
        return _svm(), "spectrum"
    if name == "nmf_svm":
        return _svm(), "abundance"
    raise ValueError(f"unknown sklearn baseline: {name}")


def run_sklearn_baseline(name: str, feats: dict, num_classes: int) -> dict:
    """Train on train split, evaluate on test split; return metric dict."""
    est, key = build_sklearn_baseline(name)
    x_train, y_train = feats["train"][key], feats["train"]["y"]
    x_test, y_test = feats["test"][key], feats["test"]["y"]
    est.fit(x_train, y_train)
    y_pred = est.predict(x_test)
    try:
        y_prob = est.predict_proba(x_test)
    except (AttributeError, ValueError):
        y_prob = None
    m = compute_metrics(y_test, y_pred, y_prob, num_classes=num_classes)
    return {k: m[k] for k in ["accuracy", "precision", "recall", "macro_f1", "auc"]}
