#!/usr/bin/env python
"""
Re-run the existing scikit-learn suicide risk classifier to capture baseline
metrics, regression fixtures, and model metadata for the PyTorch migration.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "FINAL_DATASET" / "annotated_cases_training.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "suicide_classifier.joblib"
LOG_DIR = PROJECT_ROOT / "logs" / "baseline"
REPORT_DIR = PROJECT_ROOT / "reports"
FIXTURE_PATH = PROJECT_ROOT / "tests" / "fixtures" / "baseline_sample.json"


@dataclass
class BaselineMetrics:
    roc_auc: float
    f1: float
    accuracy: float
    confusion_matrix: np.ndarray
    classification_report: Dict[str, Any]


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(DATA_PATH)
    target_col = "Not Suicide(0)/Suicide(1)"
    y = df[target_col]
    X = df.drop(columns=[target_col])
    return X, y


def compute_metrics(model, X: pd.DataFrame, y: pd.Series) -> BaselineMetrics:
    proba = model.predict_proba(X)[:, 1]
    preds = (proba >= 0.5).astype(int)
    return BaselineMetrics(
        roc_auc=float(roc_auc_score(y, proba)),
        f1=float(f1_score(y, preds)),
        accuracy=float(accuracy_score(y, preds)),
        confusion_matrix=confusion_matrix(y, preds),
        classification_report=classification_report(
            y, preds, output_dict=True, zero_division=0
        ),
    )


def persist_metrics(metrics: BaselineMetrics, metadata: Dict[str, Any]) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    metrics_payload: Dict[str, Any] = {
        "metrics": {
            "roc_auc": metrics.roc_auc,
            "f1": metrics.f1,
            "accuracy": metrics.accuracy,
            "confusion_matrix": metrics.confusion_matrix.tolist(),
            "classification_report": metrics.classification_report,
        },
        "metadata": metadata,
    }

    with (LOG_DIR / "baseline_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(metrics_payload, fh, indent=2)

    report_lines = [
        "# Baseline Metrics Report",
        "",
        f"- ROC-AUC: {metrics.roc_auc:.4f}",
        f"- F1 Score: {metrics.f1:.4f}",
        f"- Accuracy: {metrics.accuracy:.4f}",
        "",
        "## Confusion Matrix (rows=true, cols=predicted)",
        "",
        "| | Pred 0 | Pred 1 |",
        "| --- | --- | --- |",
        f"| True 0 | {metrics.confusion_matrix[0, 0]} | {metrics.confusion_matrix[0, 1]} |",
        f"| True 1 | {metrics.confusion_matrix[1, 0]} | {metrics.confusion_matrix[1, 1]} |",
        "",
        "## Classification Report",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "| --- | --- | --- | --- | --- |",
    ]

    for label, stats in metrics.classification_report.items():
        if label in {"accuracy", "macro avg", "weighted avg"}:
            continue
        report_lines.append(
            f"| {label} | {stats['precision']:.4f} | {stats['recall']:.4f} | "
            f"{stats['f1-score']:.4f} | {int(stats['support'])} |"
        )

    report_lines.extend(
        [
            "",
            "## Metadata",
            "",
            f"- Model checksum: `{metadata['artifact_sha256']}`",
            f"- Baseline dataset SHA256: `{metadata['dataset_sha256']}`",
            f"- Records evaluated: {metadata['num_records']}",
        ]
    )

    (REPORT_DIR / "baseline_metrics.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )


def _sanitize_for_json(payload: Dict[str, Any]) -> Dict[str, Any]:
    def transform(value: Any) -> Any:
        if isinstance(value, float) and np.isnan(value):
            return None
        return value

    return {key: transform(value) for key, value in payload.items()}


def persist_fixture(model, X: pd.DataFrame) -> None:
    fixture_row = _sanitize_for_json(X.iloc[0].to_dict())
    probability = float(model.predict_proba(X.iloc[[0]])[0, 1])
    payload = {
        "input": fixture_row,
        "expected_probability": probability,
        "model_artifact": MODEL_PATH.name,
    }
    FIXTURE_PATH.write_text(
        json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8"
    )


def compute_sha256(path: Path) -> str:
    import hashlib

    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def main() -> None:
    model = joblib.load(MODEL_PATH)
    X, y = load_data()

    metrics = compute_metrics(model, X, y)
    metadata = {
        "artifact_path": str(MODEL_PATH),
        "artifact_sha256": compute_sha256(MODEL_PATH),
        "dataset_path": str(DATA_PATH),
        "dataset_sha256": compute_sha256(DATA_PATH),
        "num_records": int(len(X)),
    }

    persist_metrics(metrics, metadata)
    persist_fixture(model, X)
    print("Baseline metrics and fixture generated.")


if __name__ == "__main__":
    main()
