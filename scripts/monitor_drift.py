#!/usr/bin/env python
"""
Compute simple feature drift statistics against the training baseline.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.pytorch_suicide.config import ExperimentConfig


def summarize(df: pd.DataFrame) -> dict:
    summary = {}
    for column in df.columns:
        if pd.api.types.is_numeric_dtype(df[column]):
            summary[column] = {
                "mean": float(df[column].mean()),
                "std": float(df[column].std()),
            }
        else:
            counts = df[column].fillna("__MISSING__").value_counts(normalize=True)
            summary[column] = counts.to_dict()
    return summary


def compare(numerator: dict, denominator: dict) -> dict:
    deltas = {}
    for key, value in numerator.items():
        if key not in denominator:
            continue
        baseline = denominator[key]
        if isinstance(value, dict) and isinstance(baseline, dict):
            delta = {cat: value.get(cat, 0.0) - baseline.get(cat, 0.0) for cat in set(value) | set(baseline)}
            deltas[key] = delta
        else:
            deltas[key] = value - baseline
    return deltas


def main():
    parser = argparse.ArgumentParser(description="Simple drift detector.")
    parser.add_argument("--incoming", type=Path, required=True, help="Incoming CSV to evaluate.")
    parser.add_argument("--output", type=Path, default=Path("logs") / "drift_report.json")
    args = parser.parse_args()

    config = ExperimentConfig()
    baseline_df = pd.read_csv(config.paths.dataset_path)
    incoming_df = pd.read_csv(args.incoming)

    baseline_summary = summarize(baseline_df)
    incoming_summary = summarize(incoming_df)
    deltas = compare(incoming_summary, baseline_summary)

    payload = {
        "baseline_dataset": str(config.paths.dataset_path),
        "incoming_dataset": str(args.incoming),
        "deltas": deltas,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
