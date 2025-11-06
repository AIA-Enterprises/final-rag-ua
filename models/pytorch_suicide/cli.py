import json
from pathlib import Path
from typing import Optional

import torch
import typer
from rich.console import Console

from .config import ExperimentConfig
from .data import preprocess_record
from .evaluate import evaluate_model
from .model import build_model
from .train import train_model

app = typer.Typer(help="PyTorch suicide risk classifier utilities.")
console = Console()


def load_config(config_path: Optional[Path]) -> ExperimentConfig:
    if config_path:
        return ExperimentConfig.from_yaml(config_path)
    return ExperimentConfig()


@app.command()
def train(config_path: Optional[Path] = typer.Option(None, "--config")):
    """Train the PyTorch model and persist checkpoints."""
    config = load_config(config_path)
    metrics = train_model(config)
    console.print("[green]Training complete[/green]")
    console.print_json(data=metrics)


@app.command()
def evaluate(config_path: Optional[Path] = typer.Option(None, "--config")):
    """Evaluate the latest checkpoint on the validation split."""
    config = load_config(config_path)
    metrics = evaluate_model(config)
    console.print("[green]Evaluation complete[/green]")
    console.print_json(data=metrics)


@app.command()
def predict(
    input_path: str = typer.Argument(..., help="Path to JSON input file."),
    config_path: Optional[Path] = typer.Option(None, "--config"),
):
    """Run inference for a single record using the saved checkpoint."""
    config = load_config(config_path)
    record_path = Path(input_path)
    if not record_path.exists():
        raise typer.BadParameter(f"Input file not found: {record_path}")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    features = preprocess_record(record, config)

    checkpoint_path = config.paths.checkpoints_dir / "best.pt"
    if not checkpoint_path.exists():
        raise typer.BadParameter(f"Checkpoint not found at {checkpoint_path}. Train the model first.")

    payload = torch.load(checkpoint_path, map_location="cpu")
    in_features = features.shape[1]
    model = build_model(config.model, in_features)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    with torch.no_grad():
        logits = model(features)
        probability = torch.sigmoid(logits).item()

    threshold = config.inference.threshold
    prediction = int(probability >= threshold)
    console.print_json(
        data={
            "probability": probability,
            "prediction": prediction,
            "threshold": threshold,
        }
    )


def main():
    app()


if __name__ == "__main__":
    main()
