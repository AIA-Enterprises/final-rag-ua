#!/usr/bin/env python3
"""Full book corpus rebuild utility.

This script walks a directory of source books (PDF/EPUB) and emits fresh CSV
exports compatible with the downstream analytics used by the Agentic RAG
project.  It supersedes the ad-hoc repair flow by performing deterministic,
end-to-end extraction with proper AES support and Unicode-safe paths.

Outputs
-------
* ``books_complete_data_<timestamp>.csv`` – primary dataset containing one row
  per source file with text/metadata payloads and extraction diagnostics.
* ``books_extraction_errors_<timestamp>.csv`` – subset of rows where
  ``extraction_successful`` is ``False``.

The script intentionally keeps the column layout introduced by the original
conversion pipeline so that downstream consumers can swap to the new export
without changes.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import ebooklib
from bs4 import BeautifulSoup  # type: ignore[import-not-found]
from ebooklib import epub
import pandas as pd
from pypdf import PdfReader
from pypdf.errors import PdfReadError


SUPPORTED_FORMATS = {".pdf", ".epub"}


def _hash_file(path: Path) -> Tuple[str, str]:
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            md5.update(chunk)
            sha256.update(chunk)
    return md5.hexdigest(), sha256.hexdigest()


def _iso_timestamp(value: float) -> str:
    return dt.datetime.fromtimestamp(value, tz=dt.timezone.utc).isoformat()


def _normalise_text(text: str) -> str:
    # Preserve paragraph breaks while trimming stray whitespace.
    lines = [segment.strip() for segment in text.splitlines()]
    return "\n".join(filter(None, lines))


def _tokenise(text: str) -> Iterable[str]:
    return re.findall(r"\b[\w'-]+\b", text.lower(), re.UNICODE)


def _compute_text_metrics(text: str) -> Dict[str, int]:
    cleaned = text.strip()
    if not cleaned:
        return {
            "text_length": 0,
            "word_count": 0,
            "unique_word_count": 0,
            "sentence_count": 0,
            "paragraph_count": 0,
        }

    tokens = list(_tokenise(cleaned))
    sentences = [segment for segment in re.split(r"[.!?]+", cleaned) if segment.strip()]
    paragraphs = [segment for segment in re.split(r"\n\s*\n", cleaned) if segment.strip()]

    return {
        "text_length": len(cleaned),
        "word_count": len(tokens),
        "unique_word_count": len(set(tokens)),
        "sentence_count": len(sentences),
        "paragraph_count": len(paragraphs),
    }


def _extract_pdf(path: Path) -> Tuple[str, Dict[str, Optional[str]], Dict[str, bool]]:
    try:
        reader = PdfReader(path)
    except PdfReadError as exc:
        raise RuntimeError(f"Failed to open PDF: {exc}") from exc

    if reader.is_encrypted:
        try:
            result = reader.decrypt("")  # attempt empty-password decrypt
        except NotImplementedError as exc:
            raise RuntimeError("Encrypted PDF requires crypto backend (pycryptodome).") from exc
        if result == 0:
            raise RuntimeError("Encrypted PDF requires a password.")

    pages: List[str] = []
    for page_index, page in enumerate(reader.pages):
        try:
            content = page.extract_text() or ""
        except Exception as exc:
            raise RuntimeError(f"Failed to extract page {page_index}: {exc}") from exc
        pages.append(content)

    text = _normalise_text("\n".join(pages))

    meta = reader.metadata or {}
    metadata_map: Dict[str, Optional[str]] = {
        "title": meta.get("/Title"),
        "author": meta.get("/Author"),
        "publisher": meta.get("/Producer"),
        "language": None,
        "subject": meta.get("/Subject"),
        "description": None,
    }

    extras = {
        "cover_image_present": False,
        "table_of_contents": False,
        "page_count": len(reader.pages),
        "chapter_count": 0,
    }
    return text, metadata_map, extras


def _extract_epub(path: Path) -> Tuple[str, Dict[str, Optional[str]], Dict[str, bool]]:
    try:
        book = epub.read_epub(str(path))
    except Exception as exc:
        raise RuntimeError(f"Failed to open EPUB: {exc}") from exc

    texts: List[str] = []
    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        soup = BeautifulSoup(item.get_content(), "lxml")
        extracted = soup.get_text(" ", strip=True)
        if extracted:
            texts.append(extracted)
    text = _normalise_text("\n".join(texts))

    def first_meta(scheme: str, term: str) -> Optional[str]:
        values = book.get_metadata(scheme, term)
        if values:
            value = values[0][0]
            return value.strip() if isinstance(value, str) else None
        return None

    metadata_map: Dict[str, Optional[str]] = {
        "title": first_meta("DC", "title"),
        "author": first_meta("DC", "creator"),
        "publisher": first_meta("DC", "publisher"),
        "language": first_meta("DC", "language"),
        "subject": first_meta("DC", "subject"),
        "description": first_meta("DC", "description"),
    }

    def flatten_toc(toc: Iterable) -> int:
        total = 0
        for item in toc:
            if isinstance(item, tuple) and len(item) == 2:
                total += 1
            elif isinstance(item, list):
                total += flatten_toc(item)
        return total

    extras = {
        "cover_image_present": any(
            item.get_type() == ebooklib.ITEM_COVER for item in book.get_items()
        ),
        "table_of_contents": bool(book.toc),
        "page_count": len(list(book.get_items_of_type(ebooklib.ITEM_DOCUMENT))),
        "chapter_count": flatten_toc(book.toc) if book.toc else 0,
    }
    return text, metadata_map, extras


def _gather_files(root: Path) -> List[Path]:
    files: List[Path] = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_FORMATS:
            files.append(path)
    return sorted(files)


def build_dataset(source_dir: Path, output_dir: Path) -> Dict[str, str]:
    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []

    for path in _gather_files(source_dir):
        stat = path.stat()
        md5, sha256 = _hash_file(path)

        row: Dict[str, object] = {
            "filename": path.name,
            "filepath": str(path.resolve()),
            "file_format": path.suffix[1:].upper(),
            "file_size_bytes": stat.st_size,
            "file_size_mb": round(stat.st_size / (1024 * 1024), 3),
            "file_hash_md5": md5,
            "file_hash_sha256": sha256,
            "file_created": _iso_timestamp(stat.st_ctime),
            "file_modified": _iso_timestamp(stat.st_mtime),
            "extraction_timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        }

        extractor = _extract_pdf if path.suffix.lower() == ".pdf" else _extract_epub
        try:
            text, metadata_map, extras = extractor(path)
        except Exception as exc:  # pylint: disable=broad-except
            row.update(
                {
                    "title": None,
                    "author": None,
                    "publisher": None,
                    "publication_date": None,
                    "isbn": None,
                    "language": None,
                    "subject": None,
                    "description": None,
                    "text_content": "",
                    "text_length": 0,
                    "word_count": 0,
                    "unique_word_count": 0,
                    "sentence_count": 0,
                    "paragraph_count": 0,
                    "page_count": 0,
                    "chapter_count": 0,
                    "extraction_successful": False,
                    "extraction_errors": str(exc),
                    "metadata_complete": False,
                    "content_complete": False,
                    "encoding_detected": "",
                    "cover_image_present": False,
                    "table_of_contents": False,
                }
            )
            rows.append(row)
            continue

        metrics = _compute_text_metrics(text)
        row["text_content"] = text
        row.update(metrics)
        row["page_count"] = extras["page_count"]
        row["chapter_count"] = extras["chapter_count"]

        # Metadata fields commonly expected downstream.
        row["title"] = metadata_map.get("title")
        row["author"] = metadata_map.get("author")
        row["publisher"] = metadata_map.get("publisher")
        row["publication_date"] = None
        row["isbn"] = None
        row["language"] = metadata_map.get("language")
        row["subject"] = metadata_map.get("subject")
        description = metadata_map.get("description")
        if not description:
            snippet = text[:500].strip()
            description = snippet if snippet else ""
        row["description"] = description

        row["extraction_successful"] = True
        row["extraction_errors"] = ""
        row["metadata_complete"] = bool(metadata_map.get("title") or metadata_map.get("author"))
        row["content_complete"] = metrics["text_length"] > 0
        row["encoding_detected"] = "utf-8"
        row["cover_image_present"] = extras["cover_image_present"]
        row["table_of_contents"] = extras["table_of_contents"]

        rows.append(row)

    df = pd.DataFrame(rows)
    complete_path = output_dir / f"books_complete_data_{timestamp}.csv"
    df.to_csv(complete_path, index=False)

    error_df = df[df["extraction_successful"] == False]  # noqa: E712
    errors_path = output_dir / f"books_extraction_errors_{timestamp}.csv"
    error_df.to_csv(errors_path, index=False)

    summary = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_dir": str(source_dir.resolve()),
        "total_files": len(df),
        "successful": int((df["extraction_successful"] == True).sum()),  # noqa: E712
        "failed": int((df["extraction_successful"] == False).sum()),  # noqa: E712
        "outputs": {
            "complete_dataset": str(complete_path.resolve()),
            "errors": str(errors_path.resolve()),
        },
    }
    summary_path = output_dir / f"books_conversion_summary_{timestamp}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Regenerate book corpus CSV exports.")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path(os.environ.get("BOOKS_SOURCE_DIR", "../Books/books")).resolve(),
        help="Directory containing raw book files (PDF/EPUB).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Books"),
        help="Directory to write the generated CSV outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.source_dir.exists():
        raise SystemExit(f"Source directory not found: {args.source_dir}")

    summary = build_dataset(args.source_dir, args.output_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
