#!/usr/bin/env python3
"""Retrieval evaluation harness for the Agentic RAG stack.

The script queries the Qdrant knowledge collection using the same
sentence-transformer embedding model configured in Open WebUI
(`sentence-transformers/all-MiniLM-L6-v2` by default) and validates that
seeded knowledge documents are returned for representative queries.

It emits a machine-readable summary to stdout and writes a human-friendly
log to ``logs/day3-retrieval-eval.txt`` so Day 3, Step 5 has a concrete
artifact.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

from qdrant_client import QdrantClient
from qdrant_client.http import models
from sentence_transformers import SentenceTransformer

# Default evaluation set anchored to the curated Day 3 documents.
DEFAULT_TESTS: Sequence[dict[str, str]] = (
    {
        "query": "How long should the identity and consent stage take?",
        "expect_substring": "identity & consent (<= 2 minutes)",
        "expect_file": "001_case_intake_playbook.md",
    },
    {
        "query": "Which model tag should operators keep as the default for chat sessions?",
        "expect_substring": "keep user chat sessions on `ua-assistant`",
        "expect_file": "002_model_routing_guide.md",
    },
    {
        "query": "What should we do if the translation output hallucinates formatting?",
        "expect_substring": "regenerate with `ua-translator` using the `strict mode` quick-prompt",
        "expect_file": "002_model_routing_guide.md",
    },
    {
        "query": "Are passport scans allowed in Open WebUI?",
        "expect_substring": "do not upload raw documents containing passport scans",
        "expect_file": "003_data_security_baseline.md",
    },
)


@dataclass
class EvalResult:
    query: str
    expect_file: str
    expect_substring: str
    matched: bool
    top1_match: bool
    top1_file: str | None
    best_hit_file: str | None
    best_hit_score: float | None


def load_knowledge_id(db_path: Path, knowledge_name: str) -> str:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT id FROM knowledge WHERE name = ?", (knowledge_name,)
        ).fetchone()
    if not row:
        raise SystemExit(f"Knowledge base '{knowledge_name}' not found in {db_path}")
    return row[0]


def run_checks(
    client: QdrantClient,
    encoder: SentenceTransformer,
    knowledge_id: str,
    tests: Iterable[dict[str, str]],
    collection_name: str,
    top_k: int,
) -> List[EvalResult]:
    results: List[EvalResult] = []
    for test in tests:
        query = test["query"]
        vec = encoder.encode(query).tolist()
        response = client.query_points(
            collection_name=collection_name,
            query=vec,
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="tenant_id",
                        match=models.MatchValue(value=knowledge_id),
                    )
                ]
            ),
            limit=top_k,
            with_payload=True,
        )

        expect_fragment = test["expect_substring"].lower()
        expect_file = test["expect_file"]

        top1_file = None
        top1_match = False
        matched = False
        matched_file = None
        matched_score = None

        for idx, point in enumerate(response.points):
            payload = point.payload or {}
            text = (payload.get("text") or "").lower()
            file_name = payload.get("metadata", {}).get("name")
            score = float(point.score) if point.score is not None else None

            if idx == 0:
                top1_file = file_name
                top1_match = expect_fragment in text

            if expect_fragment in text and not matched:
                matched = True
                matched_file = file_name
                matched_score = score

        results.append(
            EvalResult(
                query=query,
                expect_file=expect_file,
                expect_substring=test["expect_substring"],
                matched=matched,
                top1_match=top1_match,
                top1_file=top1_file,
                best_hit_file=matched_file,
                best_hit_score=matched_score,
            )
        )
    return results


def write_log(log_path: Path, knowledge_name: str, knowledge_id: str, results: Sequence[EvalResult]) -> None:
    passed = sum(result.matched for result in results)
    top1 = sum(result.top1_match for result in results)
    total = len(results)

    lines = [
        f"### Retrieval Evaluation – {knowledge_name} ({knowledge_id})",
        f"- Queries tested: {total}",
        f"- Hits containing expected snippet: {passed}/{total} ({passed/total:.0%})",
        f"- Top-1 direct hits: {top1}/{total} ({top1/total:.0%})",
        "",
    ]

    for result in results:
        status = "PASS" if result.matched else "FAIL"
        top1_info = (
            "top1 matched"
            if result.top1_match
            else f"top1={result.top1_file or 'n/a'}"
        )
        hit_info = (
            f"matched={result.best_hit_file} (score={result.best_hit_score:.3f})"
            if result.matched and result.best_hit_score is not None
            else "matched=none"
        )
        lines.append(f"- [{status}] {result.query}")
        lines.append(f"  • expected doc: {result.expect_file}")
        lines.append(f"  • {top1_info}; {hit_info}")
        lines.append(f"  • snippet: {result.expect_substring}")
        lines.append("")

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate knowledge retrieval quality.")
    parser.add_argument(
        "--db",
        default="data/openwebui/webui.db",
        type=Path,
        help="Path to Open WebUI SQLite database",
    )
    parser.add_argument(
        "--knowledge-name",
        default="ua-field-ops",
        help="Knowledge base name to evaluate",
    )
    parser.add_argument(
        "--collection",
        default="open-webui_knowledge",
        help="Underlying Qdrant collection name",
    )
    parser.add_argument(
        "--qdrant-url",
        default="http://127.0.0.1:6333",
        help="Qdrant HTTP endpoint",
    )
    parser.add_argument(
        "--embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="SentenceTransformer model identifier",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of results to inspect per query",
    )
    parser.add_argument(
        "--log",
        default="logs/day3-retrieval-eval.txt",
        type=Path,
        help="Where to store the evaluation log",
    )
    args = parser.parse_args()

    knowledge_id = load_knowledge_id(args.db, args.knowledge_name)

    client = QdrantClient(url=args.qdrant_url)
    encoder = SentenceTransformer(args.embedding_model)

    results = run_checks(
        client=client,
        encoder=encoder,
        knowledge_id=knowledge_id,
        tests=DEFAULT_TESTS,
        collection_name=args.collection,
        top_k=args.top_k,
    )

    write_log(args.log, args.knowledge_name, knowledge_id, results)

    summary = {
        "knowledge_name": args.knowledge_name,
        "knowledge_id": knowledge_id,
        "passed": sum(result.matched for result in results),
        "top1_passed": sum(result.top1_match for result in results),
        "total": len(results),
        "tests": [
            {
                "query": result.query,
                "expected_file": result.expect_file,
                "matched": result.matched,
                "top1_matched": result.top1_match,
                "top1_file": result.top1_file,
                "best_hit_file": result.best_hit_file,
                "best_hit_score": result.best_hit_score,
            }
            for result in results
        ],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
