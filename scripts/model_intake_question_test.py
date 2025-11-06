#!/usr/bin/env python3
"""Run `ua-assistant` against the Intake questions questionnaire.

Steps:
1. Extract the list of questions from the provided PDF.
2. Send each prompt to Ollama via the local HTTP API.
3. Record question/answer pairs in a log file under `logs/`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from pathlib import Path
from typing import Iterable, List

import requests
from pdfminer.high_level import extract_text


DEFAULT_MODEL = "ua-assistant"
DEFAULT_OLLAMA_CHAT_URL = "http://127.0.0.1:11435/api/chat"


def extract_questions(pdf_path: Path) -> List[str]:
    raw_text = extract_text(pdf_path)
    normalized = re.sub(r"\s+", " ", raw_text)
    matches = re.findall(r"\d+\.\s*(.+?\?)", normalized)
    questions = []
    for match in matches:
        candidate = match.strip()
        if len(candidate) < 3:
            continue
        if candidate not in questions:
            questions.append(candidate)
    return questions


def query_ollama(question: str, model: str, url: str, timeout: int = 120) -> str:
    prompt = (
        "Відповідай українською мовою стисло, професійно та з емпатією на наступне запитання клієнта: "
        f"{question}"
    )
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        "stream": True,
        "options": {
            "temperature": 0.2,
            "num_predict": 64,
        },
    }
    with requests.post(url, json=payload, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        chunks: List[str] = []
        for line in resp.iter_lines(decode_unicode=True):
            if not line:
                continue
            data = json.loads(line)
            if "message" in data:
                chunk = data["message"].get("content")
                if chunk:
                    chunks.append(chunk)
            if data.get("done"):
                break
        raw = "".join(chunks)
        match = re.search(r"\[OUT\]\s*(.*?)\s*\[OUT\]", raw, re.DOTALL)
        if match:
            return match.group(1).strip()
        # Fallback: strip control tokens
        lines = [
            line
            for line in raw.splitlines()
            if line.strip() and not line.strip().startswith(("[INST", "[/INST", "[OUT", "<<"))
        ]
        return "\n".join(lines).strip()


def write_log(log_path: Path, entries: Iterable[tuple[str, str]], model: str) -> None:
    timestamp = dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    lines = [
        f"### Intake Questionnaire Model Pass ({model})",
        f"Timestamp (UTC): {timestamp}",
        "",
    ]
    for idx, (question, answer) in enumerate(entries, start=1):
        lines.append(f"Q{idx}: {question}")
        lines.append("A: " + answer)
        lines.append("")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Intake questionnaire through ua-assistant")
    parser.add_argument("pdf", type=Path, help="Path to the Intake questionnaire PDF")
    parser.add_argument(
        "--model", default=DEFAULT_MODEL, help="Ollama model tag (default: ua-assistant)"
    )
    parser.add_argument(
        "--url",
        default=DEFAULT_OLLAMA_CHAT_URL,
        help="Ollama chat endpoint (default: http://127.0.0.1:11435/api/chat)",
    )
    parser.add_argument(
        "--log",
        default=Path("logs/intake-model-run.txt"),
        type=Path,
        help="Output log file path",
    )
    parser.add_argument(
        "--max-questions",
        type=int,
        default=None,
        help="Optionally limit the number of questions for faster smoke tests",
    )
    args = parser.parse_args()

    questions = extract_questions(args.pdf)
    if args.max_questions is not None:
        questions = questions[: args.max_questions]

    results: List[tuple[str, str]] = []
    for question in questions:
        answer = query_ollama(question, args.model, args.url)
        results.append((question, answer))

    write_log(Path(args.log), results, args.model)

    summary = {
        "model": args.model,
        "questions": len(results),
        "log_path": str(Path(args.log).resolve()),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
