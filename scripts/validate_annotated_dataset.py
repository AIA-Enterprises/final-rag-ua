#!/usr/bin/env python3
"""
Validate the annotated FINAL_DATASET CSV for schema and value conformance.

Usage:
    python scripts/validate_annotated_dataset.py --input FINAL_DATASET/annotated_cases.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

REQUIRED_COLUMNS = [
    "record_id",
    "source",
    "category",
    "word_count",
    "text",
    "Year",
    "Age",
    "Gender",
    "Religon",
    "Race",
    "Nature Of Occupation",
    "Civil Status",
    "Education Level",
    "Reason",
    "Lifetime Psychiatric Hospitalizations",
    "Past Suicide Attempts",
    "Any suicidal thoughts mentioned",
    "Self-Injurious Behaviour",
    "Psychiatric Disorders",
    "Past Illnesses",
    "Alcohol/ drug Consumption",
    "Anger",
    "Sleep Problem",
    "Social Iscolation",
    "Sad/ Weary",
    "Humilated",
    "Not Suicide(0)/Suicide(1)",
]

INTEGER_COLUMNS = {
    "Year",
    "Age",
    "Lifetime Psychiatric Hospitalizations",
    "Past Suicide Attempts",
}

BINARY_COLUMNS = {
    "Any suicidal thoughts mentioned",
    "Self-Injurious Behaviour",
    "Anger",
    "Sleep Problem",
    "Social Iscolation",
    "Sad/ Weary",
    "Humilated",
    "Not Suicide(0)/Suicide(1)",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate annotated FINAL_DATASET CSV.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("FINAL_DATASET") / "annotated_cases.csv",
        help="Path to annotated cases CSV.",
    )
    return parser.parse_args()


def validate_row(row: dict[str, str], row_num: int) -> list[str]:
    errors: list[str] = []

    # Required columns present?
    for column in REQUIRED_COLUMNS:
        if column not in row:
            errors.append(f"Row {row_num}: missing column {column}")
            return errors  # no further checks useful

    # Integers
    for column in INTEGER_COLUMNS:
        value = row[column].strip()
        if not value:
            continue
        try:
            int(value)
        except ValueError:
            errors.append(f"Row {row_num}: {column} must be integer, found '{value}'")

    # Binary 0/1
    for column in BINARY_COLUMNS:
        value = row[column].strip()
        if not value:
            continue
        if value not in {"0", "1"}:
            errors.append(
                f"Row {row_num}: {column} must be 0 or 1 (blank allowed), found '{value}'"
            )

    # Mandatory label
    if not row["Not Suicide(0)/Suicide(1)"].strip():
        errors.append(f"Row {row_num}: target label Not Suicide(0)/Suicide(1) is empty")

    return errors


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        print(f"ERROR: Input file not found: {args.input}")
        raise SystemExit(1)

    with args.input.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = [col for col in REQUIRED_COLUMNS if col not in reader.fieldnames or reader.fieldnames is None]
        if missing:
            print(f"ERROR: Missing required columns: {missing}")
            raise SystemExit(1)

        errors: list[str] = []
        row_count = 0
        for row_num, row in enumerate(reader, start=2):  # header is row 1
            row_count += 1
            errors.extend(validate_row(row, row_num))

    if errors:
        print("VALIDATION FAILED")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)

    print(f"VALIDATION PASSED: {row_count} annotated rows checked successfully.")


if __name__ == "__main__":
    main()
