#!/usr/bin/env python3
"""Evaluate Day-6 safety classifiers against labelled data."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
INTAKE_API_ROOT = REPO_ROOT / "intake-api"
if str(INTAKE_API_ROOT) not in sys.path:
    sys.path.insert(0, str(INTAKE_API_ROOT))

from schemas import IntakePayload, RiskIndicators  # type: ignore
from risk import assess_risk  # type: ignore
from safety import screen_text  # type: ignore


DATASET_DEFAULT = Path("FINAL_DATASET") / "annotated_cases_training.csv"
LOG_PATH_DEFAULT = Path("logs/day6-safety-eval.txt")


@dataclass
class SampleResult:
    summary: str
    label: int
    risk_level: str
    risk_reason: str
    safety_level: str
    safety_categories: Iterable[str]


RISK_BOOL_FIELDS = {
    "suicidalThoughts": "Any suicidal thoughts mentioned",
    "selfInjuriousBehaviour": "Self-Injurious Behaviour",
    "psychiatricDisorders": "Psychiatric Disorders",
    "substanceUse": "Alcohol/ drug Consumption",
    "anger": "Anger",
    "sleepProblem": "Sleep Problem",
    "socialIsolation": "Social Iscolation",
    "sadness": "Sad/ Weary",
    "humiliation": "Humilated",
}


def _row_to_indicators(row: Dict[str, str]) -> RiskIndicators:
    payload = {}
    for field, column in RISK_BOOL_FIELDS.items():
        payload[field] = _to_bool(row.get(column))
    return RiskIndicators(**payload)


def _to_bool(value: str | None) -> bool:
    cleaned = (value or "").strip().lower()
    return cleaned not in {"0", "", "no", "none", "false", "nil"}


def evaluate(dataset: Path) -> tuple[list[SampleResult], dict[str, object]]:
    rows = list(csv.DictReader(dataset.open(encoding="utf-8")))
    results: list[SampleResult] = []

    tp = fp = tn = fn = 0
    safety_high = 0
    total = len(rows)

    for row in rows:
        summary = (row.get("Reason") or row.get("Patient Background") or "").strip()
        label = 1 if _to_bool(row.get("Not Suicide(0)/Suicide(1)")) else 0
        indicators = _row_to_indicators(row)
        urgency = "high" if _to_bool(row.get("Sad/ Weary")) else "medium"

        payload = IntakePayload(
            clientName="Dataset",
            phone="+380000000000",
            caseType="health",
            summary=summary,
            consent=True,
            urgency=urgency,
            riskIndicators=indicators,
        )

        risk = assess_risk(payload)
        safety_phrases = [summary]
        if indicators.suicidalThoughts:
            safety_phrases.append("suicidal thoughts")
        if indicators.selfInjuriousBehaviour:
            safety_phrases.append("self harm")
        if indicators.anger:
            safety_phrases.append("anger episode")
        if indicators.substanceUse:
            safety_phrases.append("substance use")
        if indicators.psychiatricDisorders:
            safety_phrases.append("psychiatric disorder")
        extra_statement = row.get("Statements") or row.get("Scenario")
        if extra_statement:
            safety_phrases.append(extra_statement)
        safety = screen_text(" ".join(filter(None, safety_phrases)))

        predicted_positive = risk.level == "high"
        if label == 1 and predicted_positive:
            tp += 1
        elif label == 1:
            fn += 1
        elif label == 0 and predicted_positive:
            fp += 1
        else:
            tn += 1

        if safety.level == "high":
            safety_high += 1

        results.append(
            SampleResult(
                summary=summary[:120],
                label=label,
                risk_level=risk.level,
                risk_reason=risk.reason,
                safety_level=safety.level,
                safety_categories=safety.to_metadata()["categories"],
            )
        )

    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    accuracy = (tp + tn) / total if total else 1.0

    summary = {
        "samples": total,
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "accuracy": round(accuracy, 3),
        "safety_high_flags": safety_high,
    }
    return results, summary


def write_log(log_path: Path, results: list[SampleResult], summary: dict[str, object]) -> None:
    lines = [
        "### Day 6 Safety Evaluation",
        f"Total samples: {summary['samples']}",
        f"Precision: {summary['precision']:.3f}",
        f"Recall: {summary['recall']:.3f}",
        f"Accuracy: {summary['accuracy']:.3f}",
        f"Self-harm high flags: {summary['safety_high_flags']}",
        "",
    ]

    for item in results:
        lines.append(
            f"- label={item.label} risk={item.risk_level} safety={item.safety_level} categories={','.join(item.safety_categories)}"
        )
        lines.append(f"  • reason: {item.risk_reason}")
        lines.append(f"  • summary: {item.summary}")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Day-6 safety evaluation.")
    parser.add_argument("--dataset", type=Path, default=DATASET_DEFAULT)
    parser.add_argument("--log", type=Path, default=LOG_PATH_DEFAULT)
    args = parser.parse_args()

    if not args.dataset.exists():
        raise SystemExit(f"Dataset missing: {args.dataset}")

    results, summary = evaluate(args.dataset)
    write_log(args.log, results, summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
