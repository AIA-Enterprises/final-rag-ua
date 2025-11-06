#!/usr/bin/env python3
"""
Generate an annotation template for the FINAL_DATASET corpus.

The template includes metadata columns plus all required training features,
with empty cells ready for SME population.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from textwrap import shorten

DEFAULT_INPUT = (
    Path("FINAL_DATASET")
    / "01_MAIN_DATASET"
    / "ukrainian_psychology_complete_dataset.json"
)
DEFAULT_OUTPUT = Path("FINAL_DATASET") / "annotated_cases_template.csv"

METADATA_COLUMNS = [
    "record_id",
    "source",
    "category",
    "word_count",
    "text_excerpt",
    "text",
]

CONTROL_COLUMNS = [
    "split_needed",
    "status",
    "review_notes",
]

FEATURE_COLUMNS = [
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate annotation template CSV for FINAL_DATASET."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to ukrainian_psychology_complete_dataset.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination CSV path for the annotation template.",
    )
    parser.add_argument(
        "--excerpt-length",
        type=int,
        default=400,
        help="Number of characters to include in text_excerpt column.",
    )
    return parser.parse_args()


def load_entries(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    content = payload.get("content")
    if not isinstance(content, list):
        raise ValueError("JSON payload missing `content` list.")
    return content


def build_rows(entries: list[dict], excerpt_length: int) -> list[dict[str, str | int]]:
    rows: list[dict[str, str | int]] = []
    for item in entries:
        record_id = item.get("id") or ""
        text = (item.get("text") or "").strip()
        excerpt = shorten(
            text.replace("\r\n", "\n").replace("\r", "\n"),
            width=excerpt_length,
            placeholder="…",
        )
        row: dict[str, str | int] = {
            "record_id": record_id,
            "source": item.get("source") or "",
            "category": item.get("category") or "",
            "word_count": item.get("word_count") or "",
            "text_excerpt": excerpt,
            "text": text,
            "split_needed": "",
            "status": "pending",
            "review_notes": "",
        }
        for column in FEATURE_COLUMNS:
            row[column] = ""
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict[str, str | int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = METADATA_COLUMNS + CONTROL_COLUMNS + FEATURE_COLUMNS
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    entries = load_entries(args.input)
    rows = build_rows(entries, args.excerpt_length)
    write_csv(args.output, rows)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
