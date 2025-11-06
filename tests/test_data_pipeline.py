import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from models.pytorch_suicide.config import ExperimentConfig, PreprocessingMode
from models.pytorch_suicide.data import (
    build_datasets,
    resolve_preprocessor,
)


@pytest.fixture(scope="module")
def config() -> ExperimentConfig:
    return ExperimentConfig()


def test_hybrid_preprocessing_parity(config: ExperimentConfig) -> None:
    df = pd.read_csv(config.paths.dataset_path)
    sample = df.head(32).copy()

    pipeline = joblib.load(config.paths.column_transformer_path)
    baseline = pipeline.named_steps["preprocess"].transform(sample.drop(columns=[config.data.target_column]))

    config.data.preprocessing_mode = PreprocessingMode.HYBRID
    hybrid_preprocessor = resolve_preprocessor(sample, config.data, config.paths, fit=False)
    hybrid_output = hybrid_preprocessor.transform(sample.drop(columns=[config.data.target_column]))

    assert np.allclose(baseline, hybrid_output)


def test_pure_torch_preprocessing_parity(config: ExperimentConfig) -> None:
    df = pd.read_csv(config.paths.dataset_path)
    sample = df.head(32).copy()

    pipeline = joblib.load(config.paths.column_transformer_path)
    baseline = pipeline.named_steps["preprocess"].transform(sample.drop(columns=[config.data.target_column]))

    config.data.preprocessing_mode = PreprocessingMode.PURE_TORCH
    torch_preprocessor = resolve_preprocessor(sample, config.data, config.paths, fit=True)
    torch_output = torch_preprocessor.transform(sample.drop(columns=[config.data.target_column]))

    assert np.allclose(baseline, torch_output, atol=1e-6)


def test_dataset_splits_and_weights(config: ExperimentConfig) -> None:
    config.data.preprocessing_mode = PreprocessingMode.HYBRID
    train_dataset, val_dataset, sample_weights, in_features = build_datasets(config, fit_preprocessor=True)

    assert len(train_dataset) > 0
    assert len(val_dataset) > 0
    assert sample_weights.shape[0] == len(train_dataset)
    assert in_features > 0
