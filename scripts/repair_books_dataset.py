#!/usr/bin/env python3
"""Repair failed book extraction rows by re-reading source PDFs.

The original conversion pipeline left a handful of rows with
``extraction_successful == False`` because the PDF reader lacked AES support
and because Windows Unicode paths were mishandled.  This helper attempts to
patch those failures in-place by extracting text directly with ``pypdf`` (which
uses ``pycryptodome`` for encrypted documents).

Usage
-----
    python scripts/repair_books_dataset.py \
        --input Books/books_complete_data_20251019_154218.csv \
        --output Books/books_complete_data_repaired.csv

The script writes a repaired CSV containing the original rows plus any
successful fixes, and produces a JSON summary alongside the output file.
Rows that still cannot be recovered (e.g. zero-byte PDFs) are listed in the
summary so the caller can re-source the assets.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd
from pypdf import PdfReader
from pypdf.errors import PdfReadError


# Column names used across the exported CSV.
TEXT_FIELDS = [
    "text_content",
    "text_length",
    "word_count",
    "unique_word_count",
    "sentence_count",
    "paragraph_count",
]


@dataclass
class RepairOutcome:
    repaired_rows: List[int] = field(default_factory=list)
    still_failed: Dict[int, str] = field(default_factory=dict)


def _normalise_whitespace(text: str) -> str:
    """Collapse intrusive carriage returns while keeping paragraph breaks."""
    return "\n".join(line.strip() for line in text.splitlines()).strip()


def _summarise_text(text: str) -> Dict[str, int]:
    """Compute lightweight textual metrics compatible with the export schema."""
    cleaned = text.strip()
    if not cleaned:
        return {key: 0 for key in TEXT_FIELDS[1:]}

    words = [token for token in cleaned.split() if token]
    sentences = [segment for segment in cleaned.split(".") if segment.strip()]
    paragraphs = [segment for segment in cleaned.split("\n\n") if segment.strip()]

    return {
        "text_length": len(cleaned),
        "word_count": len(words),
        "unique_word_count": len(set(words)),
        "sentence_count": len(sentences),
        "paragraph_count": len(paragraphs),
    }


def _extract_pdf(path: Path) -> str:
    """Return the full text content of a PDF, handling encryption when possible."""
    if not path.exists():
        raise FileNotFoundError(f"Source PDF missing: {path}")
    if path.stat().st_size == 0:
        raise ValueError("Source PDF is empty (0 bytes)")

    try:
        reader = PdfReader(path)
    except PdfReadError as exc:
        raise RuntimeError(f"Unable to read PDF structure: {exc}") from exc

    if reader.is_encrypted:
        try:
            decrypt_result = reader.decrypt("")
        except NotImplementedError as exc:
            raise RuntimeError(
                "PDF is encrypted and no crypto backend is available; "
                "install pycryptodome."
            ) from exc
        if decrypt_result == 0:
            raise RuntimeError("PDF is encrypted and requires a password")

    pages: List[str] = []
    for idx, page in enumerate(reader.pages):
        try:
            page_text = page.extract_text() or ""
        except Exception as exc:  # pragma: no cover - defensive
            raise RuntimeError(f"Failed extracting text from page {idx}") from exc
        pages.append(page_text)

    combined = "\n".join(pages)
    return _normalise_whitespace(combined)


def repair_dataset(input_path: Path, output_path: Path) -> RepairOutcome:
    df = pd.read_csv(input_path)
    outcome = RepairOutcome()

    if "extraction_successful" not in df.columns:
        raise ValueError("Input dataset is missing the 'extraction_successful' column.")

    for index, row in df[df["extraction_successful"] == False].iterrows():  # noqa: E712
        filepath = str(row.get("filepath") or "").strip()
        if not filepath:
            outcome.still_failed[index] = "Row missing 'filepath'; cannot repair"
            continue

        source_path = Path(filepath)
        if source_path.suffix.lower() != ".pdf":
            outcome.still_failed[index] = f"Unsupported file type: {source_path.suffix}"
            continue

        try:
            text = _extract_pdf(source_path)
        except Exception as exc:  # pylint: disable=broad-except
            outcome.still_failed[index] = str(exc)
            continue

        if not text:
            outcome.still_failed[index] = "Text extraction returned empty payload"
            continue

        metrics = _summarise_text(text)
        df.at[index, "text_content"] = text
        for key, value in metrics.items():
            df.at[index, key] = value

        df.at[index, "extraction_successful"] = True
        df.at[index, "content_complete"] = True
        df.at[index, "extraction_errors"] = ""

        if math.isclose(df.at[index, "file_size_mb"], 0.0, abs_tol=1e-9):
            df.at[index, "file_size_mb"] = round(source_path.stat().st_size / (1024 * 1024), 3)
            df.at[index, "file_size_bytes"] = int(source_path.stat().st_size)

        outcome.repaired_rows.append(index)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    summary_path = output_path.with_suffix(".summary.json")
    summary_payload = {
        "input": str(input_path),
        "output": str(output_path),
        "repaired_row_count": len(outcome.repaired_rows),
        "repaired_row_indices": outcome.repaired_rows,
        "unresolved": outcome.still_failed,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return outcome


def main() -> None:
    parser = argparse.ArgumentParser(description="Repair failed book extraction rows in-place.")
    parser.add_argument("--input", type=Path, required=True, help="Path to the exported books CSV.")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination for the repaired dataset CSV.",
    )
    args = parser.parse_args()

    outcome = repair_dataset(args.input, args.output)
    print(
        json.dumps(
            {
                "repaired_row_count": len(outcome.repaired_rows),
                "unresolved_row_count": len(outcome.still_failed),
                "output": str(args.output.resolve()),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

