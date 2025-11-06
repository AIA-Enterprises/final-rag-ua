import json
import subprocess
import sys
from pathlib import Path

import pytest

from models.pytorch_suicide.config import ExperimentConfig, PreprocessingMode
from models.pytorch_suicide.train import train_model


@pytest.fixture(scope="session")
def checkpoint_path() -> Path:
    config = ExperimentConfig()
    config.data.preprocessing_mode = PreprocessingMode.HYBRID
    config.data.batch_size = 128
    config.data.num_workers = 0
    config.training.device = "cpu"
    config.training.epochs = 5
    config.training.mixed_precision = False
    metrics = train_model(config)
    assert metrics["roc_auc"] > 0.9
    return config.paths.checkpoints_dir / "best.pt"


def test_cli_predict_returns_probability(tmp_path: Path, checkpoint_path: Path) -> None:
    input_payload = json.loads(Path("tests/fixtures/baseline_sample.json").read_text())["input"]
    input_file = tmp_path / "input.json"
    input_file.write_text(json.dumps(input_payload), encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "models.pytorch_suicide.cli",
            "predict",
            str(input_file),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    output = json.loads(result.stdout)
    assert 0.0 <= output["probability"] <= 1.0
    assert output["prediction"] in (0, 1)
