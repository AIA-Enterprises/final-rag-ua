#!/usr/bin/env python3
"""Conduct a conversational interview with ua-assistant using an intake questionnaire."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from pathlib import Path
from typing import Iterable, List, Tuple

import requests
from pdfminer.high_level import extract_text

DEFAULT_MODEL = "ua-assistant"
DEFAULT_URL = "http://127.0.0.1:11435/api/chat"
DEFAULT_LOG = Path("logs/intake-model-interview.txt")


def extract_questions(pdf_path: Path) -> List[str]:
    raw_text = extract_text(pdf_path)
    normalized = re.sub(r"\s+", " ", raw_text)
    matches = re.findall(r"\d+\.\s*(.+?\?)", normalized)
    questions: List[str] = []
    for match in matches:
        candidate = match.strip()
        if candidate and candidate not in questions:
            questions.append(candidate)
    return questions


def clean_response(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"\[(?:INST|/INST|OUT|/OUT|SYS|/SYS)\]", "", text)
    text = text.replace("<<SYS>>", "").replace("<</SYS>>", "")
    text = re.sub(r"<EOS_TOKEN>.*", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def chat(messages: List[dict], model: str, url: str, timeout: int = 120) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "options": {
            "temperature": 0.2,
            "num_predict": 48,
        },
    }
    with requests.post(url, json=payload, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        chunks: List[str] = []
        for line in resp.iter_lines(decode_unicode=True):
            if not line:
                continue
            data = json.loads(line)
            message = data.get("message", {})
            if message:
                chunk = message.get("content")
                if chunk:
                    chunks.append(chunk)
            if data.get("done"):
                break
    raw = "".join(chunks)
    return clean_response(raw)


def write_log(log_path: Path, transcript: Iterable[Tuple[str, str]]) -> None:
    timestamp = dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    lines = [
        "### Intake Conversation with ua-assistant (Mistral-7B-Instruct-Ukrainian)",
        f"Timestamp (UTC): {timestamp}",
        "",
    ]
    for idx, (question, answer) in enumerate(transcript, start=1):
        lines.append(f"Q{idx}: {question}")
        lines.append(f"A{idx}: {answer if answer else '[no response]'}")
        lines.append("")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Interview ua-assistant with an intake questionnaire")
    parser.add_argument("pdf", type=Path, help="Path to Intake questions PDF")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--max-questions", type=int, default=None)
    args = parser.parse_args()

    questions = extract_questions(args.pdf)
    if args.max_questions is not None:
        questions = questions[: args.max_questions]

    messages: List[dict] = [
        {
            "role": "system",
            "content": (
                "Ти гуманітарний консультант. Відповідай на запитання інтерв'юера"
                " коротко (до двох речень), українською, з емпатією та без повторення"
                " самого запитання чи додаткових питань."
            ),
        }
    ]
    transcript: List[Tuple[str, str]] = []

    for idx, question in enumerate(questions, start=1):
        prompt = f"Питання {idx}: {question}"
        messages.append({"role": "user", "content": prompt})
        answer = chat(messages, args.model, args.url)
        transcript.append((question, answer))
        messages.append({"role": "assistant", "content": answer})

    write_log(args.log, transcript)

    summary = {
        "model": args.model,
        "questions": len(transcript),
        "log_path": str(args.log.resolve()),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
