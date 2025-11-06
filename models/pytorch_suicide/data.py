from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Literal, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .config import DataConfig, ExperimentConfig, PathsConfig, PreprocessingMode

NUMERIC_COLUMNS: List[str] = [
    "Year",
    "Age",
    "Lifetime Psychiatric Hospitalizations",
    "Past Suicide Attempts",
    "Any suicidal thoughts mentioned",
    "Self-Injurious Behaviour",
    "Anger",
    "Sleep Problem",
    "Social Iscolation",
    "Sad/ Weary",
    "Humilated",
]

CATEGORICAL_COLUMNS: List[str] = [
    "Gender",
    "Religon",
    "Race",
    "Nature Of Occupation",
    "Civil Status",
    "Education Level",
    "Reason",
    "Psychiatric Disorders",
    "Past Illnesses",
    "Alcohol/ drug Consumption",
]


@dataclass
class TorchPreprocessingStats:
    numeric_mean: dict
    numeric_std: dict
    categorical_vocab: dict
    categorical_fill: dict

    def to_json(self) -> dict:
        return {
            "numeric_mean": self.numeric_mean,
            "numeric_std": self.numeric_std,
            "categorical_vocab": self.categorical_vocab,
            "categorical_fill": self.categorical_fill,
        }

    @classmethod
    def from_json(cls, payload: dict) -> "TorchPreprocessingStats":
        return cls(
            numeric_mean=payload["numeric_mean"],
            numeric_std=payload["numeric_std"],
            categorical_vocab=payload["categorical_vocab"],
            categorical_fill=payload["categorical_fill"],
        )


class TorchPreprocessor:
    def __init__(self, stats: TorchPreprocessingStats):
        self.stats = stats

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        numeric = []
        for col in NUMERIC_COLUMNS:
            values = df[col].astype(float).fillna(self.stats.numeric_mean[col])
            std = self.stats.numeric_std[col]
            if std == 0:
                numeric.append(values.to_numpy(dtype=np.float32))
            else:
                numeric.append(((values - self.stats.numeric_mean[col]) / std).to_numpy())

        numeric_matrix = np.column_stack(numeric) if numeric else np.empty((len(df), 0))

        categorical_arrays = []
        for col in CATEGORICAL_COLUMNS:
            vocab = self.stats.categorical_vocab[col]
            fill_value = self.stats.categorical_fill[col]
            cat_values = df[col].fillna(fill_value).astype(str)
            encoded = np.zeros((len(df), len(vocab)), dtype=np.float32)
            index_lookup = {token: idx for idx, token in enumerate(vocab)}
            for row_idx, value in enumerate(cat_values):
                idx = index_lookup.get(value)
                if idx is not None:
                    encoded[row_idx, idx] = 1.0
            categorical_arrays.append(encoded)

        categorical_matrix = (
            np.concatenate(categorical_arrays, axis=1)
            if categorical_arrays
            else np.empty((len(df), 0))
        )

        return np.concatenate([numeric_matrix, categorical_matrix], axis=1)


def build_torch_preprocessor(
    df: pd.DataFrame, data_config: DataConfig, paths: PathsConfig
) -> TorchPreprocessor:
    pipeline = joblib.load(paths.column_transformer_path)
    transformer = (
        pipeline.named_steps.get("preprocess") if hasattr(pipeline, "named_steps") else pipeline
    )
    num_pipeline = transformer.named_transformers_["num"]
    cat_pipeline = transformer.named_transformers_["cat"]

    num_imputer = num_pipeline.named_steps["imputer"]
    num_scaler = num_pipeline.named_steps["scaler"]

    numeric_mean = {
        col: float(num_imputer.statistics_[idx])
        for idx, col in enumerate(NUMERIC_COLUMNS)
    }
    numeric_std = {
        col: float(num_scaler.scale_[idx]) for idx, col in enumerate(NUMERIC_COLUMNS)
    }

    cat_imputer = cat_pipeline.named_steps["imputer"]
    cat_encoder = cat_pipeline.named_steps["encoder"]

    categorical_fill = {
        col: str(cat_imputer.statistics_[idx])
        for idx, col in enumerate(CATEGORICAL_COLUMNS)
    }
    categorical_vocab = {
        col: [str(token) for token in cat_encoder.categories_[idx]]
        for idx, col in enumerate(CATEGORICAL_COLUMNS)
    }

    stats = TorchPreprocessingStats(
        numeric_mean=numeric_mean,
        numeric_std=numeric_std,
        categorical_vocab=categorical_vocab,
        categorical_fill=categorical_fill,
    )
    stats_path = paths.preprocessing_stats_path
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats.to_json(), indent=2), encoding="utf-8")
    return TorchPreprocessor(stats)


def load_torch_preprocessor(stats_path: Path) -> TorchPreprocessor:
    payload = json.loads(stats_path.read_text(encoding="utf-8"))
    return TorchPreprocessor(TorchPreprocessingStats.from_json(payload))


class HybridPreprocessor:
    def __init__(self, transformer: ColumnTransformer):
        self.transformer = transformer

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.transformer.transform(df)


class SuicideDataset(Dataset):
    def __init__(
        self,
        features: np.ndarray,
        targets: np.ndarray,
    ):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.targets[idx]


def load_dataframe(dataset_path: Path, data_config: DataConfig, split: Literal["train", "val"]) -> pd.DataFrame:
    df = pd.read_csv(dataset_path)
    if data_config.drop_columns:
        df = df.drop(columns=data_config.drop_columns, errors="ignore")
    if split == "train":
        return df

    # For validation, deterministic shuffling based on target column distribution
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return df


def train_val_split(
    df: pd.DataFrame, data_config: DataConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    val_size = int(len(df) * data_config.val_split)
    shuffled = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    val_df = shuffled.iloc[:val_size]
    train_df = shuffled.iloc[val_size:]
    return train_df, val_df


def resolve_preprocessor(
    df: pd.DataFrame, data_config: DataConfig, paths: PathsConfig, fit: bool
):
    if data_config.preprocessing_mode == PreprocessingMode.HYBRID:
        pipeline = joblib.load(paths.column_transformer_path)
        transformer = pipeline.named_steps.get("preprocess") if hasattr(pipeline, "named_steps") else pipeline
        return HybridPreprocessor(transformer)

    stats_path = paths.preprocessing_stats_path
    if fit or not stats_path.exists():
        return build_torch_preprocessor(df, data_config, paths)
    return load_torch_preprocessor(stats_path)


def build_datasets(
    config: ExperimentConfig,
    fit_preprocessor: bool = True,
) -> tuple[SuicideDataset, SuicideDataset, torch.Tensor, int]:
    df = load_dataframe(config.paths.dataset_path, config.data, split="train")
    train_df, val_df = train_val_split(df, config.data)

    preprocessor = resolve_preprocessor(train_df, config.data, config.paths, fit=fit_preprocessor)
    feature_matrix = preprocessor.transform(train_df.drop(columns=[config.data.target_column]))
    val_features = preprocessor.transform(val_df.drop(columns=[config.data.target_column]))

    train_targets = train_df[config.data.target_column].astype(np.float32).to_numpy()
    val_targets = val_df[config.data.target_column].astype(np.float32).to_numpy()

    train_dataset = SuicideDataset(feature_matrix, train_targets)
    val_dataset = SuicideDataset(val_features, val_targets)

    class_counts = np.bincount(train_targets.astype(int), minlength=2)
    class_counts = np.where(class_counts == 0, class_counts[class_counts > 0].max(), class_counts)
    class_weights = (class_counts.max() / class_counts) ** config.data.class_weight_power
    sample_weights = class_weights[train_targets.astype(int)]
    weight_tensor = torch.tensor(sample_weights, dtype=torch.float32)
    in_features = feature_matrix.shape[1]
    return train_dataset, val_dataset, weight_tensor, in_features


def build_dataloaders(
    train_dataset: SuicideDataset,
    val_dataset: SuicideDataset,
    sample_weights: torch.Tensor,
    config: ExperimentConfig,
) -> tuple[DataLoader, DataLoader]:
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.data.batch_size,
        sampler=sampler,
        num_workers=config.data.num_workers,
        pin_memory=config.data.pin_memory,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.data.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        pin_memory=config.data.pin_memory,
    )

    return train_loader, val_loader


def load_inference_preprocessor(
    config: ExperimentConfig,
):
    if config.data.preprocessing_mode == PreprocessingMode.HYBRID:
        pipeline = joblib.load(config.paths.column_transformer_path)
        transformer = pipeline.named_steps.get("preprocess") if hasattr(pipeline, "named_steps") else pipeline
        return HybridPreprocessor(transformer)

    stats_path = config.paths.preprocessing_stats_path
    if not stats_path.exists():
        raise FileNotFoundError(
            f"Preprocessing stats not found at {stats_path}. Train the pure torch preprocessing first."
        )
    return load_torch_preprocessor(stats_path)


def preprocess_record(record: dict, config: ExperimentConfig) -> torch.Tensor:
    preprocessor = load_inference_preprocessor(config)
    normalized = {
        key: (np.nan if value is None else value) for key, value in record.items()
    }
    df = pd.DataFrame([normalized])
    df = df.infer_objects(copy=False)
    features = preprocessor.transform(df)
    return torch.tensor(features, dtype=torch.float32)
