#!/usr/bin/env python
"""
Measure inference latency for the PyTorch suicide risk classifier on CPU/GPU.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.pytorch_suicide.config import ExperimentConfig
from models.pytorch_suicide.data import preprocess_record
from models.pytorch_suicide.model import build_model
from models.pytorch_suicide.train import resolve_device


def measure_latency(config: ExperimentConfig, record: dict, runs: int, device: torch.device) -> dict:
    payload = torch.load(config.paths.checkpoints_dir / "best.pt", map_location="cpu")
    model = build_model(config.model, payload["metrics"]["in_features"])
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()

    features = preprocess_record(record, config).to(device)
    latencies = []
    with torch.no_grad():
        # warmup
        for _ in range(5):
            _ = model(features)
        for _ in range(runs):
            start = time.perf_counter()
            _ = model(features)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latencies.append(time.perf_counter() - start)

    return {
        "runs": runs,
        "p50": statistics.median(latencies),
        "p95": percentile(latencies, 0.95),
        "samples": [round(value, 6) for value in latencies],
        "device": device.type,
    }


def percentile(data, pct):
    data = sorted(data)
    if not data:
        return 0.0
    k = (len(data) - 1) * pct
    f = int(k)
    c = min(f + 1, len(data) - 1)
    if f == c:
        return data[f]
    return data[f] + (data[c] - data[f]) * (k - f)


def main():
    parser = argparse.ArgumentParser(description="Measure PyTorch suicide risk inference latency.")
    parser.add_argument("--runs", type=int, default=50, help="Number of timed runs.")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config.")
    parser.add_argument("--device", type=str, default="cpu", choices=("cpu", "cuda", "dml"))
    args = parser.parse_args()

    config = ExperimentConfig.from_yaml(args.config) if args.config else ExperimentConfig()
    record = (PROJECT_ROOT / "tests" / "fixtures" / "baseline_sample.json").read_text(encoding="utf-8")
    record_payload = json.loads(record)["input"]

    device = resolve_device(args.device)
    stats = measure_latency(config, record_payload, args.runs, device)
    output_path = config.paths.logs_dir / f"latency_{device.type}.json"
    output_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
