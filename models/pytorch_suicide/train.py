from __future__ import annotations

import json
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from rich.console import Console
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader
from .config import ExperimentConfig
from .data import build_datasets, build_dataloaders
from .metrics import compute_binary_metrics
from .model import build_model

console = Console()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(target: str) -> torch.device:
    if target == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if target == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if target == "dml":
        try:
            import torch_directml  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "DirectML device requested but torch-directml is not installed."
            ) from exc
        return torch_directml.device()
    return torch.device("cpu")


def _amp_mode_for(device: torch.device) -> str | None:
    if device.type == "cuda":
        return "cuda"
    if device.type == "mps":
        return "mps"
    if device.type == "privateuseone":
        return "dml"
    return None


def autocast_context(device: torch.device, enabled: bool):
    if not enabled:
        return nullcontext()
    mode = _amp_mode_for(device)
    if mode is None:
        return nullcontext()
    try:
        return torch.amp.autocast(mode)
    except (RuntimeError, TypeError, ValueError):
        return nullcontext()


def create_grad_scaler(device: torch.device, enabled: bool):
    if not enabled:
        return None
    mode = _amp_mode_for(device)
    if mode is None:
        return None
    try:
        return torch.amp.GradScaler(enabled=True, device=mode)
    except (RuntimeError, TypeError, ValueError):
        return None


def describe_device(device: torch.device) -> Dict[str, str | int]:
    info: Dict[str, str | int] = {"device": device.type}
    if device.index is not None:
        info["device_index"] = int(device.index)
    if device.type == "cuda":
        info["device_name"] = torch.cuda.get_device_name(device.index or 0)
    elif device.type == "mps":
        info["device_name"] = "apple-mps"
    elif device.type == "privateuseone":
        try:
            import torch_directml  # type: ignore[import-not-found]

            index = device.index or 0
            info["device_name"] = torch_directml.device_name(index).rstrip("\x00")
        except Exception:
            info["device_name"] = "directml"
    else:
        info["device_name"] = "cpu"
    return info


class DirectMLBCEWithLogitsLoss(nn.Module):
    """DirectML-safe BCE loss that avoids CPU fallbacks."""

    def __init__(self) -> None:
        super().__init__()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        eps = torch.finfo(probs.dtype).eps
        probs = probs.clamp(min=eps, max=1 - eps)
        targets = targets.clamp(min=0.0, max=1.0)
        loss = -targets * torch.log(probs) - (1 - targets) * torch.log(1 - probs)
        return loss.mean()


def build_components(
    config: ExperimentConfig, in_features: int, device: torch.device
) -> Tuple[torch.nn.Module, torch.optim.Optimizer, torch.optim.lr_scheduler._LRScheduler | None]:
    model = build_model(config.model, in_features).to(device)
    adamw_kwargs = {
        "lr": config.training.optimizer.lr,
        "weight_decay": config.training.optimizer.weight_decay,
        "betas": config.training.optimizer.betas,
    }
    if device.type == "privateuseone":
        adamw_kwargs["foreach"] = False  # DirectML lacks foreach kernel coverage
    optimizer = AdamW(
        model.parameters(),
        **adamw_kwargs,
    )
    scheduler = None
    if config.training.scheduler.enabled:
        scheduler = StepLR(
            optimizer,
            step_size=config.training.scheduler.step_size,
            gamma=config.training.scheduler.gamma,
        )
    return model, optimizer, scheduler


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None,
    config: ExperimentConfig,
) -> float:
    model.train()
    running_loss = 0.0
    for features, targets in dataloader:
        features = features.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, config.training.mixed_precision):
            logits = model(features)
            loss = criterion(logits, targets)
        if scaler:
            scaler.scale(loss).backward()
            if config.training.gradient_clip_val:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.gradient_clip_val)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if config.training.gradient_clip_val:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.gradient_clip_val)
            optimizer.step()
        running_loss += loss.item() * features.size(0)
    return running_loss / len(dataloader.dataset)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    running_loss = 0.0
    all_probs: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    for features, targets in dataloader:
        features = features.to(device)
        targets = targets.to(device)
        logits = model(features)
        loss = criterion(logits, targets)
        probs = torch.sigmoid(logits)
        running_loss += loss.item() * features.size(0)
        all_probs.append(probs.detach())
        all_targets.append(targets.detach())

    concatenated_probs = torch.cat(all_probs, dim=0)
    concatenated_targets = torch.cat(all_targets, dim=0)
    metrics = compute_binary_metrics(concatenated_probs, concatenated_targets)

    return {
        "val_loss": running_loss / len(dataloader.dataset),
        **metrics,
    }


def ensure_directories(config: ExperimentConfig) -> None:
    config.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    config.paths.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    config.paths.logs_dir.mkdir(parents=True, exist_ok=True)
    config.paths.models_dir.mkdir(parents=True, exist_ok=True)


def log_epoch(payload: Dict[str, float | int | str], log_path: Path) -> None:
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload) + "\n")


def train_model(config: ExperimentConfig) -> Dict[str, float | int | str]:
    set_seed(config.training.seed)
    ensure_directories(config)

    train_dataset, val_dataset, sample_weights, in_features = build_datasets(config, fit_preprocessor=True)
    train_loader, val_loader = build_dataloaders(train_dataset, val_dataset, sample_weights, config)

    device = resolve_device(config.training.device)
    device_info = describe_device(device)
    model, optimizer, scheduler = build_components(config, in_features, device)
    criterion: nn.Module
    if device.type == "privateuseone":
        criterion = DirectMLBCEWithLogitsLoss()
    else:
        criterion = nn.BCEWithLogitsLoss()
    scaler = create_grad_scaler(device, config.training.mixed_precision)

    log_path = config.paths.logs_dir / "pytorch_training.log"
    start_time = time.perf_counter()

    best_metric = -float("inf")
    best_metrics: Dict[str, float | int | str] = {}

    for epoch in range(1, config.training.epochs + 1):
        train_loss = train_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            config=config,
        )
        metrics = evaluate(model, val_loader, criterion, device)
        metrics["train_loss"] = train_loss
        metrics["epoch"] = epoch
        metrics.update(device_info)
        log_epoch(metrics, log_path)
        console.log(
            f"Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={metrics['val_loss']:.4f}, roc_auc={metrics['roc_auc']:.4f}"
        )

        if metrics["roc_auc"] > best_metric:
            best_metric = metrics["roc_auc"]
            best_metrics = metrics | {"in_features": in_features}
            checkpoint_path = config.paths.checkpoints_dir / "best.pt"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config.model_dump(mode="json"),
                    "metrics": best_metrics,
                },
                checkpoint_path,
            )
            model_artifact = config.paths.models_dir / "suicide_risk_classifier.pt"
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "config": config.model_dump(mode="json"),
                    "metrics": best_metrics,
                },
                model_artifact,
            )
        if scheduler:
            scheduler.step()

    duration = time.perf_counter() - start_time
    summary_payload: Dict[str, float | int | str] = {
        "event": "training_summary",
        "epochs": config.training.epochs,
        "run_seconds": round(duration, 2),
    }
    summary_payload.update(device_info)
    log_epoch(summary_payload, log_path)

    best_metrics["run_seconds"] = round(duration, 2)
    return best_metrics
