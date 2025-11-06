from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import torch
from torch.utils.data import DataLoader

from .config import ExperimentConfig
from .data import build_datasets, build_dataloaders
from .metrics import compute_binary_metrics
from .model import build_model
from .train import resolve_device, set_seed


def load_checkpoint(checkpoint_path: Path):
    return torch.load(checkpoint_path, map_location="cpu")


@torch.no_grad()
def evaluate_model(config: ExperimentConfig) -> Dict[str, float]:
    set_seed(config.training.seed)
    train_dataset, val_dataset, sample_weights, in_features = build_datasets(
        config, fit_preprocessor=False
    )
    _, val_loader = build_dataloaders(train_dataset, val_dataset, sample_weights, config)

    checkpoint_path = config.paths.checkpoints_dir / "best.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}. Run training first.")

    payload = load_checkpoint(checkpoint_path)
    model = build_model(config.model, in_features)
    model.load_state_dict(payload["model_state_dict"])
    device = resolve_device(config.training.device)
    model.to(device)
    model.eval()

    all_probs: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []

    for features, targets in val_loader:
        features = features.to(device)
        targets = targets.to(device)
        logits = model(features)
        probs = torch.sigmoid(logits)
        all_probs.append(probs.detach())
        all_targets.append(targets.detach())

    concatenated_probs = torch.cat(all_probs, dim=0)
    concatenated_targets = torch.cat(all_targets, dim=0)
    metrics = compute_binary_metrics(concatenated_probs, concatenated_targets)

    metrics_path = config.paths.logs_dir / "metrics_pytorch.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
