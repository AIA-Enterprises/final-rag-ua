from __future__ import annotations

from typing import Dict

import torch


def _binary_confusion_components(
    predictions: torch.Tensor, targets: torch.Tensor
) -> Dict[str, torch.Tensor]:
    tp = (predictions * targets).sum()
    tn = ((1 - predictions) * (1 - targets)).sum()
    fp = (predictions * (1 - targets)).sum()
    fn = ((1 - predictions) * targets).sum()
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def _binary_roc_auc(probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    positives = targets.sum()
    negatives = (1 - targets).sum()
    if positives == 0 or negatives == 0:
        return torch.nan

    sorted_probs, indices = torch.sort(probs, descending=True)
    sorted_targets = targets[indices]

    cum_tp = torch.cumsum(sorted_targets, dim=0)
    cum_fp = torch.cumsum(1 - sorted_targets, dim=0)

    tpr = cum_tp / positives
    fpr = cum_fp / negatives

    tpr = torch.cat([torch.zeros(1, device=probs.device, dtype=probs.dtype), tpr])
    fpr = torch.cat([torch.zeros(1, device=probs.device, dtype=probs.dtype), fpr])

    return torch.trapz(tpr, fpr)


def compute_binary_metrics(
    probs: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
) -> Dict[str, float | list[list[int]]]:
    probs = probs.flatten()
    targets = targets.flatten()
    preds = (probs >= threshold).to(targets.dtype)

    components = _binary_confusion_components(preds, targets)
    tp = components["tp"]
    tn = components["tn"]
    fp = components["fp"]
    fn = components["fn"]

    total = tp + tn + fp + fn
    eps = torch.finfo(probs.dtype).eps

    accuracy = (tp + tn) / total if total > 0 else torch.nan
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = (2 * precision * recall) / (precision + recall + eps)
    brier_score = torch.mean((probs - targets) ** 2)
    roc_auc = _binary_roc_auc(probs, targets)

    confusion_matrix = torch.stack(
        [
            torch.stack([tn, fp]),
            torch.stack([fn, tp]),
        ]
    )

    return {
        "roc_auc": float(roc_auc.item()) if torch.isfinite(roc_auc) else float("nan"),
        "f1": float(f1.item()),
        "precision": float(precision.item()),
        "recall": float(recall.item()),
        "accuracy": float(accuracy.item()) if torch.isfinite(accuracy) else float("nan"),
        "brier_score": float(brier_score.item()),
        "confusion_matrix": confusion_matrix.to(torch.int32).tolist(),
    }
