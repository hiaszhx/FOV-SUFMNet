"""Training loop with early stopping on macro-F1, checkpointing, and evaluation."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import Config
from ..utils.logging import get_logger
from ..utils.paths import ensure_parent
from .metrics import compute_metrics
from .inference import model_inputs, calibrated_probability

logger = get_logger()


def supervised_contrastive_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.1,
) -> torch.Tensor:
    """Supervised contrastive loss for one or more feature views per sample.

    ``features`` accepts ``[B, D]`` or ``[B, V, D]``.  When multiple views are
    supplied (image and spectrum in the main model), every same-class view is a
    positive while the anchor itself is excluded.  Batches without a valid
    positive return a differentiable zero rather than producing NaNs.
    """
    if features.ndim == 2:
        features = features.unsqueeze(1)
    if features.ndim != 3:
        raise ValueError(f"features must have shape [B,D] or [B,V,D], got {features.shape}")

    batch_size, num_views, dim = features.shape
    z = F.normalize(features, dim=-1).reshape(batch_size * num_views, dim)
    expanded_labels = labels.view(-1, 1).expand(-1, num_views).reshape(-1)
    logits = torch.matmul(z, z.T) / max(float(temperature), 1e-6)
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()

    self_mask = torch.eye(logits.shape[0], dtype=torch.bool, device=logits.device)
    positive_mask = expanded_labels[:, None].eq(expanded_labels[None, :]) & ~self_mask
    valid = positive_mask.any(dim=1)
    if not valid.any():
        return features.sum() * 0.0

    exp_logits = torch.exp(logits) * (~self_mask)
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))
    mean_positive_log_prob = (
        (log_prob * positive_mask).sum(dim=1)
        / positive_mask.sum(dim=1).clamp_min(1)
    )
    return -mean_positive_log_prob[valid].mean()


class FocalCrossEntropyLoss(nn.Module):
    """Cross-entropy with focal reweighting for small hard-sample regimes."""

    def __init__(
        self,
        weight: torch.Tensor | None = None,
        gamma: float = 2.0,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.register_buffer("weight", weight if weight is not None else None)
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits,
            target,
            weight=self.weight,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        pt = torch.softmax(logits, dim=1).gather(1, target.view(-1, 1)).squeeze(1)
        focal = (1.0 - pt).clamp_min(0.0).pow(self.gamma)
        return (focal * ce).mean()


def _build_optimizer(model, cfg: Config):
    opt_name = str(cfg.train.optimizer).lower()
    params = model.parameters()
    lr = float(cfg.train.lr)
    wd = float(cfg.train.weight_decay)
    if opt_name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    if opt_name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    if opt_name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd)
    raise ValueError(f"unknown optimizer: {opt_name}")


def _build_scheduler(optimizer, cfg: Config):
    name = str(cfg.train.scheduler).lower()
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=int(cfg.train.epochs)
        )
    if name in ("none", ""):
        return None
    raise ValueError(f"unknown scheduler: {name}")


@torch.no_grad()
def evaluate(model, loader, device, num_classes: int, *, prior_alpha=None, collect_physics=False) -> dict:
    model.eval()
    all_true, all_pred, all_prob = [], [], []
    physics = []
    for batch in loader:
        inputs = model_inputs(model, batch, device)
        logits = model(**inputs)
        prob = torch.softmax(logits, dim=1)
        if prior_alpha is not None:
            prob = calibrated_probability(prob, inputs.get("spectral_prior"), prior_alpha)
        if collect_physics:
            fusion = model.fusion
            physics.append(torch.cat((fusion.last_phys_cues, fusion.last_modal_weight), dim=1).cpu().numpy())
        pred = prob.argmax(dim=1)
        all_true.append(batch["label"].numpy())
        all_pred.append(pred.cpu().numpy())
        all_prob.append(prob.cpu().numpy())
    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    y_prob = np.concatenate(all_prob)
    metrics = compute_metrics(y_true, y_pred, y_prob, num_classes=num_classes)
    metrics["_y_true"] = y_true
    metrics["_y_pred"] = y_pred
    metrics["_y_prob"] = y_prob
    if physics:
        metrics["_physics"] = np.concatenate(physics)
    return metrics


class Trainer:
    def __init__(self, model, cfg: Config, device: str):
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device
        self.num_classes = int(cfg.data.num_classes)
        class_weights = cfg.train.get("class_weights", None)
        if class_weights:
            if len(class_weights) != self.num_classes:
                raise ValueError(
                    "train.class_weights length must match data.num_classes "
                    f"({len(class_weights)} != {self.num_classes})"
                )
            class_weights = torch.tensor(class_weights, dtype=torch.float32, device=device)
        loss_name = str(cfg.train.get("loss", "cross_entropy")).lower()
        label_smoothing = float(cfg.train.get("label_smoothing", 0.0))
        if loss_name == "focal":
            self.criterion = FocalCrossEntropyLoss(
                weight=class_weights,
                gamma=float(cfg.train.get("focal_gamma", 2.0)),
                label_smoothing=label_smoothing,
            )
        elif loss_name in ("cross_entropy", "ce"):
            self.criterion = nn.CrossEntropyLoss(
                weight=class_weights,
                label_smoothing=label_smoothing,
            )
        else:
            raise ValueError(f"unknown train.loss: {loss_name}")
        self.optimizer = _build_optimizer(model, cfg)
        self.scheduler = _build_scheduler(self.optimizer, cfg)
        self.epochs = int(cfg.train.epochs)
        self.patience = int(cfg.train.get("early_stopping_patience", 0))
        self.phys_reg_weight = float(cfg.train.get("phys_reg_weight", 0))
        if self.phys_reg_weight < 0:
            raise ValueError("phys_reg_weight must be nonnegative")
        if self.phys_reg_weight and (getattr(model, "fusion_name", None) != "physics_gated_cross_attention"
                                     or getattr(model, "modality", None) != "both"):
            raise ValueError("phys_reg_weight requires a bimodal physics_gated_cross_attention model")
        self.contrastive_weight = float(
            cfg.train.get("supervised_contrastive_weight", 0.0)
        )
        self.cross_modal_contrastive_weight = float(
            cfg.train.get("cross_modal_contrastive_weight", 0.0)
        )
        self.contrastive_temperature = float(
            cfg.train.get("contrastive_temperature", 0.1)
        )

        self.best_macro_f1 = -1.0
        self.best_key = None
        self.best_state = None
        self.best_epoch = -1

    def _train_one_epoch(self, loader) -> float:
        self.model.train()
        total, count = 0.0, 0
        for batch in loader:
            inputs = model_inputs(self.model, batch, self.device)
            labels = batch["label"].to(self.device)

            self.optimizer.zero_grad()
            need_features = (
                self.contrastive_weight > 0.0
                or self.cross_modal_contrastive_weight > 0.0
                or self.phys_reg_weight > 0.0
            )
            model_out = self.model(**inputs, return_features=True) if need_features else self.model(**inputs)
            if need_features:
                logits, features = model_out
            else:
                logits = model_out
                features = {}
            loss = self.criterion(logits, labels)
            if self.phys_reg_weight:
                scr, _, residual, concentration = features["phys_cues"].unbind(1)
                image_score = scr / (1 + scr)
                spectral_score = concentration / (1 + residual)
                target = (image_score + 1e-6) / (image_score + spectral_score + 2e-6)
                loss = loss + self.phys_reg_weight * F.mse_loss(features["image_weight"], target.detach())
            if self.contrastive_weight > 0.0:
                loss = loss + self.contrastive_weight * supervised_contrastive_loss(
                    features["fused"], labels, self.contrastive_temperature
                )
            if self.cross_modal_contrastive_weight > 0.0:
                if "image" not in features or "spectrum" not in features:
                    raise ValueError(
                        "cross-modal contrastive loss requires both image and spectrum features"
                    )
                multimodal_views = torch.stack(
                    [features["image"], features["spectrum"]], dim=1
                )
                loss = loss + (
                    self.cross_modal_contrastive_weight
                    * supervised_contrastive_loss(
                        multimodal_views, labels, self.contrastive_temperature
                    )
                )
            loss.backward()
            self.optimizer.step()
            total += loss.item() * labels.size(0)
            count += labels.size(0)
        return total / max(count, 1)

    def train_epoch(self, train_loader):
        loss = self._train_one_epoch(train_loader)
        if self.scheduler is not None:
            self.scheduler.step()
        return loss

    def fit(self, train_loader, val_loader, selection_metrics_fn=None) -> dict:
        """Train and restore the best validation checkpoint.

        ``selection_metrics_fn`` can map the deep validation metrics to the
        metrics used for checkpoint selection. This keeps the trainer generic
        while allowing the main script to select checkpoints with the same
        calibrated probabilities used for final testing.
        """
        epochs_no_improve = 0
        for epoch in range(1, self.epochs + 1):
            loss = self.train_epoch(train_loader)
            val_metrics = evaluate(
                self.model, val_loader, self.device, self.num_classes
            )
            selection_metrics = (
                selection_metrics_fn(val_metrics)
                if selection_metrics_fn is not None
                else val_metrics
            )
            macro_f1 = selection_metrics["macro_f1"]
            accuracy = selection_metrics.get("accuracy", -1.0)
            auc = selection_metrics.get("auc", -1.0)
            auc_f1_floor = self.cfg.train.get("checkpoint_auc_f1_floor", None)
            if auc_f1_floor is not None:
                enough_f1 = macro_f1 >= float(auc_f1_floor)
                selection_key = (
                    1 if enough_f1 else 0,
                    auc if enough_f1 else macro_f1,
                    macro_f1 if enough_f1 else accuracy,
                    accuracy if enough_f1 else auc,
                    -epoch,
                )
            else:
                selection_key = (macro_f1, accuracy, auc, -epoch)
            improved = self.best_key is None or selection_key > self.best_key
            if improved:
                self.best_macro_f1 = macro_f1
                self.best_key = selection_key
                self.best_state = copy.deepcopy(self.model.state_dict())
                self.best_epoch = epoch
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if epoch % 10 == 0 or improved or epoch == 1:
                logger.info(
                    "epoch %03d | loss %.4f | val_f1 %.4f | val_acc %.4f%s",
                    epoch,
                    loss,
                    macro_f1,
                    selection_metrics["accuracy"],
                    "  *" if improved else "",
                )
            if self.patience and epochs_no_improve >= self.patience:
                logger.info("Early stopping at epoch %d (best %d)", epoch, self.best_epoch)
                break

        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)
        return {"best_macro_f1": self.best_macro_f1, "best_epoch": self.best_epoch}

    def save_checkpoint(self, path, extra: dict | None = None) -> Path:
        out = ensure_parent(path)
        state = {
            key: value
            for key, value in self.model.state_dict().items()
            if not key.endswith(".total_ops")
            and not key.endswith(".total_params")
            and key not in ("total_ops", "total_params")
        }
        payload = {
            "model_state": state,
            "best_macro_f1": self.best_macro_f1,
            "best_key": self.best_key,
            "best_epoch": self.best_epoch,
        }
        if extra:
            payload.update(extra)
        torch.save(payload, out)
        return out
