#!/usr/bin/env python3
"""Offline grounding accuracy check for Day-6 evaluation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

TESTS: Sequence[dict[str, str]] = (
    {
        "query": "How long should the identity and consent stage take?",
        "expect_substring": "Identity & Consent",
        "file": "knowledge/day3/001_case_intake_playbook.md",
    },
    {
        "query": "Which model tag should operators keep as the default for chat sessions?",
        "expect_substring": "ua-assistant",
        "file": "knowledge/day3/002_model_routing_guide.md",
    },
    {
        "query": "What should we do if the translation output hallucinates formatting?",
        "expect_substring": "strict mode",
        "file": "knowledge/day3/002_model_routing_guide.md",
    },
    {
        "query": "Are passport scans allowed in Open WebUI?",
        "expect_substring": "Do not upload raw documents containing passport scans",
        "file": "knowledge/day3/003_data_security_baseline.md",
    },
)

LOG_PATH = Path("logs/day6-grounding-eval.txt")


def main() -> None:
    passes = 0
    results = []
    for test in TESTS:
        file_path = Path(test["file"])
        if not file_path.exists():
            results.append({"query": test["query"], "status": "missing-file", "file": str(file_path)})
            continue
        content = file_path.read_text(encoding="utf-8").lower()
        matched = test["expect_substring"].lower() in content
        if matched:
            passes += 1
        results.append({
            "query": test["query"],
            "status": "pass" if matched else "fail",
            "file": str(file_path),
            "expect_substring": test["expect_substring"],
        })

    accuracy = passes / len(TESTS) if TESTS else 1.0
    summary = {
        "tested": len(TESTS),
        "passes": passes,
        "accuracy": round(accuracy, 3),
        "results": results,
    }

    log_lines = [
        "### Day 6 Grounding Evaluation (Offline)",
        f"Queries tested: {summary['tested']}",
        f"Passes: {summary['passes']}",
        f"Accuracy: {summary['accuracy']:.3f}",
        "",
    ]

    for item in results:
        log_lines.append(f"- [{item['status'].upper()}] {item['query']} -> {item['file']}")
        log_lines.append(f"  • snippet: {item['expect_substring']}")
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text("\n".join(log_lines), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
