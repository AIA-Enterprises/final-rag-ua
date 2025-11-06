from __future__ import annotations

from typing import List

import torch
from torch import nn

from .config import ModelConfig

ACTIVATIONS = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
    "elu": nn.ELU,
}


class SuicideRiskClassifier(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_dims: List[int] | None = None,
        dropout: float = 0.0,
        activation: str = "relu",
        use_batch_norm: bool = False,
    ):
        super().__init__()
        hidden_dims = hidden_dims or []
        layers: list[nn.Module] = []
        prev_features = in_features
        activation_cls = ACTIVATIONS.get(activation.lower(), nn.ReLU)

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_features, hidden_dim))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(activation_cls())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_features = hidden_dim

        layers.append(nn.Linear(prev_features, 1))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.model(x)
        return logits.squeeze(dim=-1)


def build_model(model_config: ModelConfig, in_features: int) -> SuicideRiskClassifier:
    return SuicideRiskClassifier(
        in_features=in_features if model_config.in_features is None else model_config.in_features,
        hidden_dims=model_config.hidden_dims,
        dropout=model_config.dropout,
        activation=model_config.activation,
        use_batch_norm=model_config.use_batch_norm,
    )
