"""Classification metrics and confusion-matrix plotting."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    num_classes: int = 2,
) -> dict:
    """Compute the standard metric suite.

    ``y_prob`` is ``[N, num_classes]`` softmax probabilities (for AUC).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    metrics["auc"] = _safe_auc(y_true, y_prob, num_classes)
    metrics["confusion_matrix"] = confusion_matrix(
        y_true, y_pred, labels=list(range(num_classes))
    ).tolist()
    return metrics


def _safe_auc(y_true, y_prob, num_classes) -> float:
    if y_prob is None:
        return float("nan")
    try:
        if num_classes == 2:
            return float(roc_auc_score(y_true, np.asarray(y_prob)[:, 1]))
        return float(
            roc_auc_score(
                y_true, y_prob, multi_class="ovr", average="macro", labels=list(range(num_classes))
            )
        )
    except ValueError:
        return float("nan")


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    out_path: str | Path,
    title: str = "Confusion Matrix",
    dpi: int = 300,
) -> None:
    """Save a confusion-matrix heatmap to ``out_path``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                int(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
