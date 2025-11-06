#!/usr/bin/env python3
"""Train a binary classifier for book extraction success.

This script consumes the CSV export produced by the book conversion pipeline
(`Books/books_complete_data_*.csv`) and trains a logistic regression model to
predict whether the extraction succeeded. The training routine performs the
following steps:

- Detects the most recent dataset snapshot when `--data` is not provided.
- Cleans and type-casts relevant features, keeping a curated set of numeric,
  boolean, categorical, and free-text fields.
- Builds a `ColumnTransformer` that handles heterogeneous features, including
  TF-IDF vectorisation for text columns.
- Trains a class-balanced logistic regression model with a deterministic
  train/test split.
- Logs both train and test metrics (classification report, ROC-AUC, confusion
  matrix) and persists the fitted pipeline as a Joblib artifact.

The outputs are written under:
- `artifacts/models/books_extraction_classifier.joblib`
- `logs/books_extraction_metrics.json`
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RANDOM_STATE = 42

NUMERIC_FEATURES: list[str] = [
    "file_size_bytes",
    "file_size_mb",
    "text_length",
    "word_count",
    "unique_word_count",
    "sentence_count",
    "paragraph_count",
    "page_count",
    "chapter_count",
]

BOOLEAN_FEATURES: list[str] = [
    "metadata_complete",
    "content_complete",
    "cover_image_present",
    "table_of_contents",
]

CATEGORICAL_FEATURES: list[str] = [
    "file_format",
    "language",
    "encoding_detected",
    "publisher",
    "author",
    "subject",
]

TEXT_FEATURES: list[str] = [
    "description",
    "extraction_errors",
]

DEFAULT_MODEL_PATH = Path("artifacts/models/books_extraction_classifier.joblib")
DEFAULT_METRICS_PATH = Path("logs/books_extraction_metrics.json")
NUMERIC_CLIP_QUANTILES = (0.01, 0.99)
DEFAULT_CV_SPLITS = 3
DEFAULT_CV_REPEATS = 5


def discover_latest_dataset(books_dir: Path) -> Path:
    """Return the newest books_complete_data CSV under the given directory."""
    candidates = sorted(books_dir.glob("books_complete_data_*.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"No dataset matching 'books_complete_data_*.csv' found in {books_dir}"
        )
    return candidates[-1]


def load_dataset(path: Path) -> pd.DataFrame:
    """Load the Books dataset and apply basic cleaning."""
    df = pd.read_csv(path)

    # Normalise column names (strip whitespace) and coerce text features.
    df.columns = [col.strip() for col in df.columns]

    # Ensure numeric columns are numeric and clip extreme outliers to reduce leakage.
    for col in NUMERIC_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            lower, upper = df[col].quantile(NUMERIC_CLIP_QUANTILES).tolist()
            if pd.notna(lower) and pd.notna(upper) and lower != upper:
                df[col] = df[col].clip(lower=lower, upper=upper)

    # Coerce text columns to string; fill missing values later in the pipeline.
    for col in TEXT_FEATURES + ["publisher", "author", "subject", "encoding_detected"]:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)

    # Ensure boolean features are boolean typed; fallback to False where missing.
    for col in BOOLEAN_FEATURES:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype("boolean", copy=False)
                .fillna(False)
                .astype(bool)
            )

    # Coerce categorical features that may have been cast to float.
    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            df[col] = df[col].replace({np.nan: ""}).astype(str)

    return df


def build_preprocessor(max_text_features: int, min_text_df: int) -> ColumnTransformer:
    """Construct the ColumnTransformer for heterogeneous feature handling."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    def make_text_pipeline() -> Pipeline:
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value="")),
                (
                    "flatten",
                    FunctionTransformer(np.ravel, validate=False),
                ),
                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=max_text_features,
                        ngram_range=(1, 2),
                        min_df=min_text_df,
                        strip_accents="unicode",
                    ),
                ),
            ]
        )

    transformers: list[tuple[str, Pipeline, Iterable[str] | str]] = []

    numeric_feature_set = [*NUMERIC_FEATURES, *BOOLEAN_FEATURES]
    if numeric_feature_set:
        transformers.append(("numeric", numeric_pipeline, numeric_feature_set))

    if CATEGORICAL_FEATURES:
        transformers.append(("categorical", categorical_pipeline, CATEGORICAL_FEATURES))

    for text_feature in TEXT_FEATURES:
        transformers.append(
            (
                f"text_{text_feature}",
                make_text_pipeline(),
                [text_feature],
            )
        )

    return ColumnTransformer(transformers=transformers, sparse_threshold=0.3)


def build_pipeline(
    max_text_features: int,
    min_text_df: int,
) -> Pipeline:
    """Create an unfitted pipeline using the configured preprocessing and classifier."""
    preprocessor = build_preprocessor(
        max_text_features=max_text_features,
        min_text_df=min_text_df,
    )

    classifier = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=RANDOM_STATE,
    )

    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("classifier", classifier),
        ]
    )


def compute_cross_validation_metrics(
    X: pd.DataFrame,
    y: pd.Series,
    max_text_features: int,
    min_text_df: int,
    cv_splits: int,
    cv_repeats: int,
) -> Dict[str, object]:
    """Run repeated stratified cross-validation and aggregate fold metrics."""
    positive = int(y.sum())
    negative = int(len(y) - positive)
    cv_repeats = max(1, int(cv_repeats))
    cv_splits = int(cv_splits)
    max_splits = min(cv_splits, positive, negative)

    if max_splits < 2:
        return {
            "enabled": False,
            "reason": "Insufficient minority-class samples for stratified cross-validation.",
            "requested_splits": cv_splits,
            "requested_repeats": cv_repeats,
            "usable_splits": max_splits,
        }

    cv = RepeatedStratifiedKFold(
        n_splits=max_splits,
        n_repeats=cv_repeats,
        random_state=RANDOM_STATE,
    )

    estimator = build_pipeline(
        max_text_features=max_text_features,
        min_text_df=min_text_df,
    )

    scoring = {
        "accuracy": "accuracy",
        "f1": "f1",
        "precision": "precision",
        "recall": "recall",
        "roc_auc": "roc_auc",
    }

    try:
        results = cross_validate(
            estimator,
            X,
            y,
            cv=cv,
            scoring=scoring,
            return_train_score=False,
            n_jobs=None,
            error_score=np.nan,
        )
    except ValueError as exc:
        return {
            "enabled": False,
            "reason": f"Cross-validation failed: {exc}",
            "requested_splits": cv_splits,
            "requested_repeats": cv_repeats,
            "usable_splits": max_splits,
        }

    aggregated: Dict[str, Optional[Dict[str, float]]] = {}
    any_valid_metric = False

    for metric_name, values in results.items():
        if not metric_name.startswith("test_"):
            continue

        metric_key = metric_name[len("test_") :]
        array = np.asarray(values, dtype=float)
        array = array[~np.isnan(array)]

        if array.size == 0:
            aggregated[metric_key] = None
            continue

        any_valid_metric = True
        aggregated[metric_key] = {
            "mean": float(array.mean()),
            "std": float(array.std(ddof=1)) if array.size > 1 else 0.0,
            "min": float(array.min()),
            "max": float(array.max()),
        }

    if not any_valid_metric:
        return {
            "enabled": False,
            "reason": "All cross-validation folds returned undefined metrics.",
            "requested_splits": cv_splits,
            "requested_repeats": cv_repeats,
            "usable_splits": max_splits,
        }

    fit_times = np.asarray(results.get("fit_time", []), dtype=float)
    score_times = np.asarray(results.get("score_time", []), dtype=float)

    def summarise_times(values: np.ndarray) -> Dict[str, Optional[float]]:
        if values.size == 0:
            return {"mean": None, "std": None}
        mean_value = float(np.nanmean(values))
        std_value = float(np.nanstd(values, ddof=1)) if values.size > 1 else 0.0
        if np.isnan(mean_value):
            mean_value = None
        if np.isnan(std_value):
            std_value = None
        return {"mean": mean_value, "std": std_value}

    return {
        "enabled": True,
        "splits": int(max_splits),
        "repeats": int(cv_repeats),
        "folds": int(max_splits * cv_repeats),
        "metrics": aggregated,
        "fit_time": summarise_times(fit_times),
        "score_time": summarise_times(score_times),
    }


def train_model(
    df: pd.DataFrame,
    dataset_path: Path,
    model_path: Path,
    metrics_path: Path,
    test_size: float,
    max_text_features: int,
    min_text_df: int,
    cv_splits: int,
    cv_repeats: int,
) -> Dict[str, object]:
    """Train the classifier and persist artifacts/metrics."""
    if "extraction_successful" not in df.columns:
        raise ValueError("Dataset missing required target column 'extraction_successful'")

    y = df["extraction_successful"].astype(int)

    feature_columns = sorted(
        set(NUMERIC_FEATURES + BOOLEAN_FEATURES + CATEGORICAL_FEATURES + TEXT_FEATURES)
        - {"extraction_successful"}
    )
    missing_features = [col for col in feature_columns if col not in df.columns]
    if missing_features:
        raise ValueError(f"Dataset missing expected feature columns: {missing_features}")

    X = df[feature_columns].copy()

    # Convert boolean features to integers to align with numeric pipeline.
    for col in BOOLEAN_FEATURES:
        if col in X.columns:
            X[col] = X[col].astype(int)

    pipeline = build_pipeline(
        max_text_features=max_text_features,
        min_text_df=min_text_df,
    )
    classifier = pipeline.named_steps["classifier"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    pipeline.fit(X_train, y_train)

    train_prob = pipeline.predict_proba(X_train)[:, 1]
    test_prob = pipeline.predict_proba(X_test)[:, 1]
    y_train_pred = pipeline.predict(X_train)
    y_test_pred = pipeline.predict(X_test)

    def safe_metric(metric_fn, true: np.ndarray, scores: np.ndarray) -> Optional[float]:
        try:
            return float(metric_fn(true, scores))
        except ValueError:
            return None
    train_roc_auc = safe_metric(roc_auc_score, y_train, train_prob)
    test_roc_auc = safe_metric(roc_auc_score, y_test, test_prob)
    train_brier = safe_metric(brier_score_loss, y_train, train_prob)
    test_brier = safe_metric(brier_score_loss, y_test, test_prob)

    train_metrics = {
        "classification_report": classification_report(
            y_train,
            y_train_pred,
            output_dict=True,
            zero_division=0,
        ),
        "roc_auc": train_roc_auc,
        "brier_score": train_brier,
        "confusion_matrix": confusion_matrix(y_train, y_train_pred).tolist(),
        "support": {
            "positive": int(y_train.sum()),
            "negative": int((1 - y_train).sum()),
        },
    }

    test_metrics = {
        "classification_report": classification_report(
            y_test,
            y_test_pred,
            output_dict=True,
            zero_division=0,
        ),
        "roc_auc": test_roc_auc,
        "brier_score": test_brier,
        "confusion_matrix": confusion_matrix(y_test, y_test_pred).tolist(),
        "support": {
            "positive": int(y_test.sum()),
            "negative": int((1 - y_test).sum()),
        },
    }

    cross_validation = compute_cross_validation_metrics(
        X=X,
        y=y,
        max_text_features=max_text_features,
        min_text_df=min_text_df,
        cv_splits=cv_splits,
        cv_repeats=cv_repeats,
    )

    metrics = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(dataset_path.resolve()),
        "rows": int(df.shape[0]),
        "feature_columns": feature_columns,
        "class_distribution": {
            "positive": int(y.sum()),
            "negative": int((1 - y).sum()),
        },
        "split": {
            "train": int(X_train.shape[0]),
            "test": int(X_test.shape[0]),
            "test_size": test_size,
        },
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "cross_validation": cross_validation,
        "model_params": {
            "max_iter": classifier.max_iter,
            "class_weight": "balanced",
            "solver": classifier.solver,
            "random_state": classifier.random_state,
            "max_text_features": max_text_features,
            "min_text_df": min_text_df,
        },
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a classifier to predict book extraction success."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Path to books_complete_data CSV. Defaults to latest snapshot under ./Books.",
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Destination for the trained pipeline artifact (Joblib).",
    )
    parser.add_argument(
        "--metrics-out",
        type=Path,
        default=DEFAULT_METRICS_PATH,
        help="Path to write evaluation metrics JSON.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proportion of data to reserve for evaluation.",
    )
    parser.add_argument(
        "--max-text-features",
        type=int,
        default=2000,
        help="Maximum TF-IDF feature count per text column.",
    )
    parser.add_argument(
        "--min-text-df",
        type=int,
        default=2,
        help="Minimum document frequency for TF-IDF vocab inclusion.",
    )
    parser.add_argument(
        "--cv-splits",
        type=int,
        default=DEFAULT_CV_SPLITS,
        help="Number of folds for repeated stratified cross-validation (<= minority class count).",
    )
    parser.add_argument(
        "--cv-repeats",
        type=int,
        default=DEFAULT_CV_REPEATS,
        help="Number of repeats for repeated stratified cross-validation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dataset_path = args.data
    if dataset_path is None:
        dataset_path = discover_latest_dataset(Path("Books"))

    df = load_dataset(dataset_path)

    np.random.seed(RANDOM_STATE)

    metrics = train_model(
        df=df,
        dataset_path=dataset_path,
        model_path=args.model_out,
        metrics_path=args.metrics_out,
        test_size=args.test_size,
        max_text_features=args.max_text_features,
        min_text_df=args.min_text_df,
        cv_splits=args.cv_splits,
        cv_repeats=args.cv_repeats,
    )

    cv_accuracy_mean = None
    cross_validation = metrics.get("cross_validation", {})
    if cross_validation.get("enabled"):
        accuracy_metrics = cross_validation.get("metrics", {}).get("accuracy")
        if accuracy_metrics:
            cv_accuracy_mean = accuracy_metrics.get("mean")

    print(json.dumps(
        {
            "model_path": str(Path(args.model_out).resolve()),
            "metrics_path": str(Path(args.metrics_out).resolve()),
            "test_roc_auc": metrics["test_metrics"]["roc_auc"],
            "test_accuracy": metrics["test_metrics"]["classification_report"]["accuracy"],
            "train_roc_auc": metrics["train_metrics"]["roc_auc"],
            "cv_accuracy_mean": cv_accuracy_mean,
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
