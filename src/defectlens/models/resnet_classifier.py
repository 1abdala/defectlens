"""Approach A: ImageNet-pretrained ResNet-18 fine-tuned to classify good vs defective."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.models import ResNet18_Weights, resnet18

from defectlens.utils.seed import seed_worker


def build_resnet18(pretrained: bool = True, num_classes: int = 2) -> nn.Module:
    """ResNet-18 with its 1000-class ImageNet head replaced by a ``num_classes`` linear layer."""
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def class_weights(labels: list[int] | np.ndarray, num_classes: int = 2) -> torch.Tensor:
    """Inverse-frequency weights ``N / (C * n_c)``: each class contributes equally to the loss."""
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=num_classes).astype(float)
    if (counts == 0).any():
        raise ValueError(f"every class needs at least one example, got counts {counts}")
    return torch.tensor(counts.sum() / (num_classes * counts), dtype=torch.float32)


@torch.no_grad()
def predict_scores(model: nn.Module, loader: DataLoader, device: str) -> tuple[np.ndarray, ...]:
    """Return ``(labels, defect_probabilities, uids)`` for every item in ``loader``."""
    model.eval()
    labels, scores, uids = [], [], []
    for batch in loader:
        logits = model(batch["image"].to(device))
        scores.append(F.softmax(logits, dim=1)[:, 1].cpu().numpy())
        labels.append(batch["label"].numpy())
        uids += list(batch["uid"])
    return np.concatenate(labels), np.concatenate(scores), np.array(uids)


def make_train_loader(
    dataset: Any, labels: list[int], rcfg: dict[str, Any], seed: int
) -> DataLoader:
    """Training DataLoader; with ``imbalance: weighted_sampler`` defects are oversampled."""
    g = torch.Generator().manual_seed(seed)
    kwargs: dict[str, Any] = {
        "batch_size": rcfg["batch_size"],
        "num_workers": rcfg["num_workers"],
        "worker_init_fn": seed_worker,
        "generator": g,
        "persistent_workers": rcfg["num_workers"] > 0,
    }
    if rcfg["imbalance"] == "weighted_sampler":
        w = class_weights(labels)[torch.tensor(labels)]
        kwargs["sampler"] = WeightedRandomSampler(w.double(), len(labels), generator=g)
    else:
        kwargs["shuffle"] = True
    return DataLoader(dataset, **kwargs)


def train_resnet(
    train_ds: Any,
    val_ds: Any,
    rcfg: dict[str, Any],
    seed: int,
    device: str,
    checkpoint_path: str | Path,
    history_path: str | Path,
    log: Any = print,
) -> dict[str, Any]:
    """Fine-tune ResNet-18 with early stopping on validation loss.

    * Loss: cross-entropy, class-weighted on the training set when
      ``imbalance == "weighted_loss"``. Validation loss is plain (unweighted) cross-entropy.
    * Optimiser: AdamW with a smaller learning rate for the pretrained backbone
      (``lr_backbone``) than for the new head (``lr_head``).
    * Early stopping: keep the weights with the lowest validation loss; stop after
      ``patience`` epochs without improvement.

    Returns:
        Summary dict (best epoch, best val loss, epochs run, seconds).
    """
    train_labels = [s.label for s in train_ds.samples]
    model = build_resnet18(rcfg["pretrained"]).to(device)
    weight = (
        class_weights(train_labels).to(device) if rcfg["imbalance"] == "weighted_loss" else None
    )
    train_loss_fn = nn.CrossEntropyLoss(weight=weight)
    backbone = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    opt = torch.optim.AdamW(
        [
            {"params": backbone, "lr": rcfg["lr_backbone"]},
            {"params": model.fc.parameters(), "lr": rcfg["lr_head"]},
        ],
        weight_decay=rcfg["weight_decay"],
    )
    train_loader = make_train_loader(train_ds, train_labels, rcfg, seed)
    val_loader = DataLoader(val_ds, batch_size=rcfg["batch_size"], shuffle=False, num_workers=0)

    best_loss, best_epoch, bad_epochs = float("inf"), -1, 0
    history: list[dict[str, float]] = []
    t0 = time.time()
    for epoch in range(rcfg["max_epochs"]):
        train_ds.set_epoch(epoch)
        model.train()
        total, n = 0.0, 0
        for batch in train_loader:
            x, y = batch["image"].to(device), batch["label"].to(device)
            opt.zero_grad(set_to_none=True)
            loss = train_loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
            n += len(y)
        y_val, p_val, _ = predict_scores(model, val_loader, device)
        val_loss = float(
            F.binary_cross_entropy(
                torch.tensor(p_val).clamp(1e-7, 1 - 1e-7), torch.tensor(y_val, dtype=torch.float32)
            )
        )
        val_auroc = float(roc_auc_score(y_val, p_val))
        row = {
            "epoch": epoch + 1,
            "train_loss": total / n,
            "val_loss": val_loss,
            "val_auroc": val_auroc,
            "seconds": time.time() - t0,
        }
        history.append(row)
        improved = val_loss < best_loss - 1e-4
        if improved:
            best_loss, best_epoch, bad_epochs = val_loss, epoch + 1, 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "epoch": epoch + 1,
                    "val_loss": val_loss,
                    "rcfg": rcfg,
                    "seed": seed,
                },
                checkpoint_path,
            )
        else:
            bad_epochs += 1
        log(
            f"  epoch {epoch + 1:>2}  train_loss {row['train_loss']:.4f}  val_loss {val_loss:.4f}"
            f"  val_auroc {val_auroc:.3f}  {'*' if improved else ''}  ({row['seconds']:.0f}s)"
        )
        if bad_epochs >= rcfg["patience"]:
            log(f"  early stop: no val-loss improvement for {rcfg['patience']} epochs")
            break

    Path(history_path).parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    return {
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "epochs_run": len(history),
        "seconds": time.time() - t0,
    }


def load_resnet(checkpoint_path: str | Path, device: str = "cpu") -> nn.Module:
    """Load a fine-tuned ResNet-18 checkpoint in eval mode."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_resnet18(pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()
