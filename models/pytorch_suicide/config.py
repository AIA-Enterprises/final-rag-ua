from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class PreprocessingMode(str, Enum):
    HYBRID = "hybrid"
    PURE_TORCH = "pure_torch"


class PathsConfig(BaseModel):
    dataset_path: Path = Field(default=Path("FINAL_DATASET") / "annotated_cases_training.csv")
    column_transformer_path: Path = Field(
        default=Path("models") / "suicide_classifier.joblib"
    )
    preprocessing_stats_path: Path = Field(
        default=Path("artifacts") / "preprocessing.json"
    )
    artifacts_dir: Path = Field(default=Path("artifacts"))
    checkpoints_dir: Path = Field(default=Path("artifacts") / "checkpoints")
    logs_dir: Path = Field(default=Path("logs"))
    models_dir: Path = Field(default=Path("artifacts") / "models")
    torchscript_path: Path = Field(default=Path("artifacts") / "models" / "suicide_risk_classifier.ts")


class DataConfig(BaseModel):
    target_column: str = Field(default="Not Suicide(0)/Suicide(1)")
    batch_size: int = Field(default=128, ge=1)
    num_workers: int = Field(default=4, ge=0)
    pin_memory: bool = Field(default=True)
    val_split: float = Field(default=0.2, ge=0.0, le=0.5)
    preprocessing_mode: PreprocessingMode = Field(default=PreprocessingMode.HYBRID)
    drop_columns: List[str] = Field(default_factory=list)
    class_weight_power: float = Field(
        default=1.0, description="Exponent to modulate class weights."
    )


class ModelConfig(BaseModel):
    in_features: Optional[int] = Field(default=None)
    hidden_dims: List[int] = Field(default_factory=list)
    dropout: float = Field(default=0.0, ge=0.0, le=0.5)
    use_batch_norm: bool = Field(default=False)
    activation: str = Field(default="relu")


class OptimizerConfig(BaseModel):
    lr: float = Field(default=1e-3, gt=0)
    weight_decay: float = Field(default=1e-4, ge=0.0)
    betas: tuple[float, float] = Field(default=(0.9, 0.999))


class SchedulerConfig(BaseModel):
    step_size: int = Field(default=10, ge=1)
    gamma: float = Field(default=0.5, gt=0, lt=1)
    enabled: bool = Field(default=False)


class TrainingConfig(BaseModel):
    epochs: int = Field(default=30, ge=1)
    gradient_clip_val: float = Field(default=1.0, gt=0)
    mixed_precision: bool = Field(default=False)
    device: str = Field(default="cuda")
    seed: int = Field(default=42)
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)


class EvaluationConfig(BaseModel):
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    metrics: List[str] = Field(
        default_factory=lambda: ["roc_auc", "f1", "precision", "recall", "accuracy"]
    )


class InferenceConfig(BaseModel):
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    batch_size: int = Field(default=64, ge=1)


class ExperimentConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PYSUICIDE_", env_nested_delimiter="__")

    paths: PathsConfig = Field(default_factory=PathsConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)

    @classmethod
    def from_yaml(cls, path: Path | str) -> "ExperimentConfig":
        import yaml

        with Path(path).open("r", encoding="utf-8") as fh:
            payload = yaml.safe_load(fh)
        return cls(**payload)

    def dump(self, path: Path | str) -> None:
        import json

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.model_dump(mode="json"), indent=2), encoding="utf-8"
        )
