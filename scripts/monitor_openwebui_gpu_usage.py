#!/usr/bin/env python3
"""Monitor Open WebUI prompts and capture GPU utilisation snapshots.

This helper polls the Open WebUI SQLite database (``data/openwebui/webui.db``)
for new user-authored messages. Whenever a new prompt is detected, it samples
the Windows GPU performance counters via ``typeperf`` and records a summary
entry under ``logs/openwebui_gpu_sessions.jsonl``.

Each log entry includes:
- message metadata (channel, user, content preview, timestamp)
- raw GPU samples and basic statistics (max/avg utilisation)
- a derived boolean flag indicating whether GPU usage exceeded the configured
  threshold.

Run this script alongside Open WebUI:
```
python scripts/monitor_openwebui_gpu_usage.py
```
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

DEFAULT_DB_PATH = Path("data/openwebui/webui.db")
DEFAULT_LOG_PATH = Path("logs/openwebui_gpu_sessions.jsonl")


def read_gpu_samples(
    sample_count: int,
    interval_seconds: float,
) -> List[float]:
    """Collect GPU utilisation samples using Windows `typeperf`.

    Returns a list of utilisation percentages (0-100). If the counter is not
    available, an empty list is returned.
    """
    if sample_count <= 0 or interval_seconds <= 0:
        return []

    command = [
        "typeperf",
        r"\GPU Engine(*)\Utilization Percentage",
        "-sc",
        str(sample_count),
        "-si",
        str(interval_seconds),
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []

    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    # The payload typically looks like:
    # "01/01/2025 12:00:00.000","\\GPU Engine(...)",value1,value2,...
    samples: List[float] = []
    for line in lines:
        if line.startswith('"') and "," in line:
            parts = [segment.strip('"') for segment in line.split(",")]
            # Skip timestamp column
            numeric_parts = parts[1:]
            for item in numeric_parts:
                try:
                    samples.append(float(item))
                except ValueError:
                    continue
    return samples


def summarize_samples(
    samples: Iterable[float],
) -> Dict[str, Optional[float]]:
    values = [value for value in samples if value is not None]
    if not values:
        return {"max": None, "avg": None}
    return {
        "max": max(values),
        "avg": sum(values) / len(values),
    }


def fetch_new_messages(
    conn: sqlite3.Connection,
    last_seen_created_at: Optional[int],
) -> List[Dict[str, Any]]:
    query = """
        SELECT id, user_id, channel_id, content, data, meta, created_at
        FROM message
        WHERE (? IS NULL OR created_at > ?)
        ORDER BY created_at ASC
    """
    rows = conn.execute(query, (last_seen_created_at, last_seen_created_at)).fetchall()
    messages: List[Dict[str, Any]] = []
    for row in rows:
        (
            message_id,
            user_id,
            channel_id,
            content,
            data,
            meta,
            created_at,
        ) = row
        parsed_data = parse_json_field(data)
        parsed_meta = parse_json_field(meta)
        messages.append(
            {
                "id": message_id,
                "user_id": user_id,
                "channel_id": channel_id,
                "content": content or "",
                "data": parsed_data,
                "meta": parsed_meta,
                "created_at": created_at,
            }
        )
    return messages


def parse_json_field(payload: Any) -> Dict[str, Any]:
    if payload is None:
        return {}
    if isinstance(payload, dict):
        return payload
    try:
        return json.loads(payload)
    except (TypeError, ValueError):
        return {}


def format_timestamp(ms_since_epoch: int) -> str:
    # Open WebUI stores timestamps as millisecond epoch integers.
    seconds = ms_since_epoch / 1000.0
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def looks_like_user_message(message: Dict[str, Any]) -> bool:
    payload = message.get("data") or {}
    role = payload.get("role")
    if role:
        return role.lower() in {"user", "system"} and role.lower() != "assistant"
    # Fallback: messages with a user_id and no assistant flag
    meta = message.get("meta") or {}
    return (payload.get("type") != "tool") and meta.get("role") != "assistant"


def log_event(log_path: Path, payload: Dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def monitor(
    db_path: Path,
    log_path: Path,
    poll_interval: float,
    sample_count: int,
    sample_interval: float,
    gpu_threshold: float,
) -> None:
    if not db_path.exists():
        raise FileNotFoundError(f"Open WebUI database not found at {db_path}")

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    last_seen: Optional[int] = None
    try:
        while True:
            new_messages = fetch_new_messages(conn, last_seen)
            if new_messages:
                last_seen = new_messages[-1]["created_at"]
            for message in new_messages:
                if not looks_like_user_message(message):
                    continue
                gpu_samples = read_gpu_samples(sample_count, sample_interval)
                summary = summarize_samples(gpu_samples)
                event_payload = {
                    "timestamp": format_timestamp(message["created_at"]),
                    "message_id": message["id"],
                    "user_id": message.get("user_id"),
                    "channel_id": message.get("channel_id"),
                    "content_preview": (message.get("content") or "")[:160],
                    "gpu_samples": gpu_samples,
                    "gpu_summary": summary,
                    "gpu_active": (
                        summary["max"] is not None and summary["max"] >= gpu_threshold
                    ),
                    "threshold": gpu_threshold,
                }
                log_event(log_path, event_payload)
                print(
                    f"[{event_payload['timestamp']}] GPU active: "
                    f"{event_payload['gpu_active']} | "
                    f"max={summary['max'] or 'n/a':>5} avg={summary['avg'] or 'n/a':>5} "
                    f"| message_id={message['id']}",
                    flush=True,
                )
            time.sleep(poll_interval)
    except KeyboardInterrupt:
        print("Stopping monitor.")
    finally:
        conn.close()


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Monitor Open WebUI prompts and GPU utilisation."
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="Path to Open WebUI SQLite database.",
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=DEFAULT_LOG_PATH,
        help="Destination for JSONL event logs.",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=1.0,
        help="Polling interval (seconds) for new messages.",
    )
    parser.add_argument(
        "--sample-count",
        type=int,
        default=4,
        help="Number of GPU samples to collect per prompt.",
    )
    parser.add_argument(
        "--sample-interval",
        type=float,
        default=0.5,
        help="Seconds between GPU samples (matches typeperf -si).",
    )
    parser.add_argument(
        "--gpu-threshold",
        type=float,
        default=5.0,
        help="Minimum utilisation percentage to consider the GPU active.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    monitor(
        db_path=args.db_path,
        log_path=args.log_path,
        poll_interval=args.poll_interval,
        sample_count=args.sample_count,
        sample_interval=args.sample_interval,
        gpu_threshold=args.gpu_threshold,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
