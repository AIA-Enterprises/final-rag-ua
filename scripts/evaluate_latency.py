#!/usr/bin/env python3
"""Measure Ollama model latency for Day-6 evaluation."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List

import requests


@dataclass
class ModelProbe:
    name: str
    prompt: str
    runs: int


DEFAULT_MODELS = (
    ModelProbe(
        name="ua-assistant",
        prompt="Розкажи коротко про підтримку ВПО у сфері житла.",
        runs=2,
    ),
    ModelProbe(
        name="ua-reasoner",
        prompt="Склади план реагування на кризову ситуацію для родини з дітьми, яка втратила житло.",
        runs=1,
    ),
)

LOG_PATH_DEFAULT = Path("logs/day6-latency-eval.txt")


def measure_latency(base_url: str, probe: ModelProbe, timeout: float) -> List[float]:
    latencies: List[float] = []
    payload = {
        "model": probe.name,
        "prompt": probe.prompt,
        "stream": False,
        "options": {
            "temperature": 0.2,
            "num_ctx": 2048,
            "num_predict": 96,
        },
    }

    for _ in range(probe.runs):
        start = time.perf_counter()
        response = requests.post(
            f"{base_url}/api/generate",
            json=payload,
            timeout=(3, timeout),
        )
        response.raise_for_status()
        # Drain body to ensure latency captures generation completion.
        response.json()
        latencies.append(time.perf_counter() - start)
    return latencies


def write_log(log_path: Path, results: dict[str, object]) -> None:
    lines = ["### Day 6 Latency Evaluation", ""]
    for name, data in results.get("models", {}).items():
        if not data:
            lines.append(f"- {name}: unavailable")
            continue
        lines.append(
            f"- {name}: runs={data['runs']} p50={data['p50']:.2f}s p95={data['p95']:.2f}s"
        )
        lines.append(f"  • samples={data['samples']}")
    if results.get("errors"):
        lines.append("")
        lines.append("Errors:")
        for err in results["errors"]:
            lines.append(f"- {err}")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure Ollama latency metrics.")
    parser.add_argument("--base-url", default="http://127.0.0.1:11435", help="Ollama base URL")
    parser.add_argument("--timeout", type=float, default=180.0, help="Maximum per-request read timeout in seconds")
    parser.add_argument("--log", type=Path, default=LOG_PATH_DEFAULT)
    args = parser.parse_args()

    results: dict[str, object] = {"models": {}, "errors": []}
    for probe in DEFAULT_MODELS:
        try:
            latencies = measure_latency(args.base_url, probe, args.timeout)
        except requests.RequestException as exc:
            results["models"][probe.name] = None
            results["errors"].append(f"{probe.name}: {exc}")
            continue
        latencies_sorted = sorted(latencies)
        p50 = statistics.median(latencies_sorted)
        p95 = _percentile(latencies_sorted, 0.95)
        results["models"][probe.name] = {
            "samples": [round(value, 3) for value in latencies_sorted],
            "runs": probe.runs,
            "p50": round(p50, 3),
            "p95": round(p95, 3),
        }

    write_log(args.log, results)
    print(json.dumps(results, ensure_ascii=False, default=list))


def _percentile(data: List[float], pct: float) -> float:
    if not data:
        raise ValueError("empty data")
    if len(data) == 1:
        return data[0]
    k = (len(data) - 1) * pct
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return data[int(k)]
    d0 = data[f] * (c - k)
    d1 = data[c] * (k - f)
    return d0 + d1


if __name__ == "__main__":
    main()
