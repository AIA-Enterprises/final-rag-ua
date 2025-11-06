#!/usr/bin/env python3
"""Train a suicide-risk classifier on FINAL_DATASET/annotated_cases_training.csv.

The script builds a scikit-learn pipeline with basic preprocessing (one-hot
encoding for categorical features, scaling for numeric ones) and trains a
logistic regression classifier. Metrics and the fitted pipeline are persisted
under `logs/` and `models/` respectively.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DEFAULT_DATA_PATH = Path("FINAL_DATASET") / "annotated_cases_training.csv"
DEFAULT_MODEL_PATH = Path("models/suicide_classifier.joblib")
DEFAULT_REPORT_PATH = Path("logs/suicide_model_metrics.json")


def load_dataset(path: Path) -> Tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    df.columns = [col.strip() for col in df.columns]

    target_column = "Not Suicide(0)/Suicide(1)"
    if target_column not in df.columns:
        raise SystemExit(f"Target column '{target_column}' not found in {path}")

    y = df[target_column].astype(int)
    X = df.drop(columns=[target_column])
    return X, y


def build_pipeline(X: pd.DataFrame) -> Pipeline:
    numeric_cols = [col for col in X.columns if pd.api.types.is_numeric_dtype(X[col])]
    categorical_cols = [col for col in X.columns if col not in numeric_cols]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    clf = LogisticRegression(
        max_iter=10_000,
        class_weight="balanced",
        solver="lbfgs",
    )

    return Pipeline(steps=[("preprocess", preprocessor), ("model", clf)])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train suicide classification model")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()

    X, y = load_dataset(args.data)
    pipeline = build_pipeline(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=42,
        stratify=y,
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    report = classification_report(y_test, y_pred, output_dict=True)
    auc = roc_auc_score(y_test, y_prob)

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, args.model_out)

    metrics = {
        "classification_report": report,
        "roc_auc": auc,
        "test_size": args.test_size,
        "samples": int(y.shape[0]),
    }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(json.dumps({
        "model_path": str(args.model_out.resolve()),
        "report_path": str(args.report.resolve()),
        "roc_auc": auc,
    }, indent=2))


if __name__ == "__main__":
    main()
