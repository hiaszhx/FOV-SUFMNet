"""Training loop with early stopping on macro-F1, checkpointing, and evaluation."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..config import Config
from ..utils.logging import get_logger
from ..utils.paths import ensure_parent
from .metrics import compute_metrics

logger = get_logger()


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
def evaluate(model, loader, device, num_classes: int) -> dict:
    model.eval()
    all_true, all_pred, all_prob = [], [], []
    for batch in loader:
        image = batch["image"].to(device)
        spectrum = batch["spectrum"].to(device)
        abundance = batch["abundance"].to(device)
        logits = model(image=image, spectrum=spectrum, abundance=abundance)
        prob = torch.softmax(logits, dim=1)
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
    return metrics


class Trainer:
    def __init__(self, model, cfg: Config, device: str):
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device
        self.num_classes = int(cfg.data.num_classes)
        self.criterion = nn.CrossEntropyLoss(
            label_smoothing=float(cfg.train.get("label_smoothing", 0.0))
        )
        self.optimizer = _build_optimizer(model, cfg)
        self.scheduler = _build_scheduler(self.optimizer, cfg)
        self.epochs = int(cfg.train.epochs)
        self.patience = int(cfg.train.get("early_stopping_patience", 0))

        self.best_macro_f1 = -1.0
        self.best_state = None
        self.best_epoch = -1

    def _train_one_epoch(self, loader) -> float:
        self.model.train()
        total, count = 0.0, 0
        for batch in loader:
            image = batch["image"].to(self.device)
            spectrum = batch["spectrum"].to(self.device)
            abundance = batch["abundance"].to(self.device)
            labels = batch["label"].to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(image=image, spectrum=spectrum, abundance=abundance)
            loss = self.criterion(logits, labels)
            loss.backward()
            self.optimizer.step()
            total += loss.item() * labels.size(0)
            count += labels.size(0)
        return total / max(count, 1)

    def fit(self, train_loader, val_loader) -> dict:
        epochs_no_improve = 0
        for epoch in range(1, self.epochs + 1):
            loss = self._train_one_epoch(train_loader)
            if self.scheduler is not None:
                self.scheduler.step()
            val_metrics = evaluate(
                self.model, val_loader, self.device, self.num_classes
            )
            macro_f1 = val_metrics["macro_f1"]
            improved = macro_f1 > self.best_macro_f1
            if improved:
                self.best_macro_f1 = macro_f1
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
                    val_metrics["accuracy"],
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
        payload = {
            "model_state": self.model.state_dict(),
            "best_macro_f1": self.best_macro_f1,
            "best_epoch": self.best_epoch,
        }
        if extra:
            payload.update(extra)
        torch.save(payload, out)
        return out
