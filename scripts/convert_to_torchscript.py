#!/usr/bin/env python
"""
Convert the trained PyTorch suicide risk classifier to TorchScript for deployment targets.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from models.pytorch_suicide.config import ExperimentConfig
from models.pytorch_suicide.model import build_model


def convert(config: ExperimentConfig, output_path: Path) -> Path:
    checkpoint_path = config.paths.checkpoints_dir / "best.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}. Run training first.")

    payload = torch.load(checkpoint_path, map_location="cpu")
    in_features = payload["metrics"]["in_features"]
    model = build_model(config.model, in_features)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    example = torch.randn(1, in_features)
    scripted = torch.jit.trace(model, example)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scripted.save(str(output_path))
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PyTorch suicide risk model to TorchScript.")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config override.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts") / "models" / "suicide_risk_classifier.ts",
        help="Output TorchScript path.",
    )
    args = parser.parse_args()

    config = ExperimentConfig.from_yaml(args.config) if args.config else ExperimentConfig()
    output_path = convert(config, args.output)
    print(f"TorchScript artifact written to {output_path}")


if __name__ == "__main__":
    main()
