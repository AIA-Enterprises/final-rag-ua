#!/usr/bin/env python3
"""Seed Open WebUI configuration for Day 1-5 plan completion.

This script is idempotent: re-running it will keep existing records in sync.
"""
from __future__ import annotations

import json
import datetime
import sqlite3
import time
import uuid
from pathlib import Path

DB_PATH = Path("data/openwebui/webui.db")
ADMIN_EMAIL = "admin@example.com"
OLLAMA_BASE_URL = "http://ollama:11434"
NOW_TS = int(time.time())
NOW_ISO = datetime.datetime.now(datetime.timezone.utc).isoformat()

MODELS = [
    {
        "name": "ua-assistant",
        "label": "UA Assistant",
        "description": "Primary Ukrainian assistant (Mistral-7B) for general enquiries and RAG responses. Specialized Ukrainian Q&A model.",
        "tags": ["ua", "assistant", "chat"],
    },
    {
        "name": "ua-reasoner",
        "label": "UA Reasoner",
        "description": "High-depth escalation model for complex policy and triage decisions.",
        "tags": ["ua", "reasoner", "analysis"],
    },
    {
        "name": "ua-translator",
        "label": "UA Translator",
        "description": "Bidirectional UA↔EN translation model preserving formatting.",
        "tags": ["ua", "translator", "bridge"],
    },
]

INTAKE_TOOL_SOURCE = '''"""HTTP wrappers for the humanitarian intake API."""
import json
import os
from typing import Any, Dict, Optional

import aiohttp

BASE_URL = os.environ.get("INTAKE_TOOL_BASE_URL", "http://intake-api:8000").rstrip('/')
TIMEOUT = aiohttp.ClientTimeout(total=30)


class Tools:
    """Expose intake-api endpoints to Open WebUI tools."""

    def __init__(self) -> None:
        self.base_url = BASE_URL

    async def save_intake(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Persist a consented intake payload via POST /intake."""
        endpoint = f"{self.base_url}/intake"
        async with aiohttp.ClientSession(timeout=TIMEOUT) as session:
            async with session.post(endpoint, json=payload) as response:
                body = await response.text()
                if response.status >= 400:
                    raise RuntimeError(f"save_intake failed ({response.status}): {body}")
                try:
                    return json.loads(body)
                except json.JSONDecodeError:
                    return {"detail": body}

    async def delete_my_data(
        self, clientId: str, reason: str, actor: Optional[str] = None
    ) -> Dict[str, Any]:
        """Forward a deletion request to POST /delete."""
        payload: Dict[str, Any] = {"clientId": clientId, "reason": reason}
        if actor:
            payload["actor"] = actor
        endpoint = f"{self.base_url}/delete"
        async with aiohttp.ClientSession(timeout=TIMEOUT) as session:
            async with session.post(endpoint, json=payload) as response:
                body = await response.text()
                if response.status >= 400:
                    raise RuntimeError(f"delete_my_data failed ({response.status}): {body}")
                try:
                    return json.loads(body)
                except json.JSONDecodeError:
                    return {"detail": body}

    async def lookup_services(self, q: Optional[str] = None) -> Dict[str, Any]:
        """Query GET /services for catalogue entries matching `q`."""
        params = {"q": q} if q else {}
        endpoint = f"{self.base_url}/services"
        async with aiohttp.ClientSession(timeout=TIMEOUT) as session:
            async with session.get(endpoint, params=params) as response:
                body = await response.text()
                if response.status >= 400:
                    raise RuntimeError(f"lookup_services failed ({response.status}): {body}")
                try:
                    return json.loads(body)
                except json.JSONDecodeError:
                    return {"detail": body}
'''


TOOLS = [
    {
        "name": "save_intake",
        "description": "Persist consented intake to FastAPI",
        "content": INTAKE_TOOL_SOURCE,
        "spec": {
            "name": "save_intake",
            "description": "Persist a consented intake payload via POST /intake.",
            "parameters": {
                "type": "object",
                "properties": {
                    "payload": {
                        "type": "object",
                        "description": "Intake payload conforming to POST /intake schema.",
                    }
                },
                "required": ["payload"],
            },
        },
    },
    {
        "name": "delete_my_data",
        "description": "Trigger GDPR deletion flow",
        "content": INTAKE_TOOL_SOURCE,
        "spec": {
            "name": "delete_my_data",
            "description": "Request deletion of a stored intake case.",
            "parameters": {
                "type": "object",
                "properties": {
                    "clientId": {
                        "type": "string",
                        "description": "Case identifier returned by save_intake.",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Justification for the deletion request.",
                    },
                    "actor": {
                        "type": "string",
                        "description": "Optional operator or system name initiating the request.",
                    },
                },
                "required": ["clientId", "reason"],
            },
        },
    },
    {
        "name": "lookup_services",
        "description": "Lookup humanitarian services catalogue",
        "content": INTAKE_TOOL_SOURCE,
        "spec": {
            "name": "lookup_services",
            "description": "Query the humanitarian services catalogue.",
            "parameters": {
                "type": "object",
                "properties": {
                    "q": {
                        "type": "string",
                        "description": "Search term used to filter services (optional).",
                    }
                },
                "required": [],
            },
        },
    },
]

EMBEDDING_CONFIG = {
    "provider": "sentence-transformers",
    "model": "BAAI/bge-m3",
}


def main() -> None:
    if not DB_PATH.exists():
        raise SystemExit(f"Database not found: {DB_PATH}")

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    try:
        user_id = _fetch_admin_user(conn)
        _ensure_models(conn, user_id)
        _ensure_tools(conn, user_id)
        _update_config(conn)
        _update_knowledge(conn, user_id)
        conn.commit()
    finally:
        conn.close()

    print("[ok] Open WebUI configuration updated")


def _fetch_admin_user(conn: sqlite3.Connection) -> str:
    row = conn.execute("SELECT id FROM user WHERE email = ?", (ADMIN_EMAIL,)).fetchone()
    if not row:
        raise RuntimeError(f"Admin user {ADMIN_EMAIL} not found in webui.db")
    return row["id"]


def _ensure_models(conn: sqlite3.Connection, user_id: str) -> None:
    for spec in MODELS:
        row = conn.execute("SELECT id FROM model WHERE name = ?", (spec["name"],)).fetchone()
        meta = {
            "label": spec["label"],
            "description": spec["description"],
            "tags": spec["tags"],
            "provider": "ollama",
        }
        params = {
            "base_url": OLLAMA_BASE_URL,
            "model": spec["name"],
            "mode": "chat",
        }
        if row:
            conn.execute(
                "UPDATE model SET meta = ?, params = ?, updated_at = ?, is_active = 1 WHERE id = ?",
                (json.dumps(meta, ensure_ascii=False), json.dumps(params, ensure_ascii=False), NOW_TS, row["id"]),
            )
        else:
            conn.execute(
                "INSERT INTO model (id, user_id, base_model_id, name, meta, params, created_at, updated_at, access_control, is_active)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1)",
                (
                    str(uuid.uuid4()),
                    user_id,
                    None,
                    spec["name"],
                    json.dumps(meta, ensure_ascii=False),
                    json.dumps(params, ensure_ascii=False),
                    NOW_TS,
                    NOW_TS,
                    json.dumps({}),
                ),
            )


def _ensure_tools(conn: sqlite3.Connection, user_id: str) -> None:
    for spec in TOOLS:
        row = conn.execute("SELECT id FROM tool WHERE name = ?", (spec["name"],)).fetchone()
        meta = {
            "description": spec["description"],
            "provider": "intake-api",
        }
        specs_payload = json.dumps([spec["spec"]], ensure_ascii=False)
        if row:
            conn.execute(
                "UPDATE tool SET content = ?, specs = ?, meta = ?, updated_at = ? WHERE id = ?",
                (
                    spec["content"],
                    specs_payload,
                    json.dumps(meta, ensure_ascii=False),
                    NOW_TS,
                    row["id"],
                ),
            )
        else:
            conn.execute(
                "INSERT INTO tool (id, user_id, name, content, specs, meta, created_at, updated_at, valves, access_control)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    str(uuid.uuid4()),
                    user_id,
                    spec["name"],
                    spec["content"],
                    specs_payload,
                    json.dumps(meta, ensure_ascii=False),
                    NOW_TS,
                    NOW_TS,
                    json.dumps([]),
                    json.dumps({}),
                ),
            )


def _update_config(conn: sqlite3.Connection) -> None:
    row = conn.execute("SELECT id, data FROM config WHERE id = 1").fetchone()
    config = {"version": 0, "ui": {"enable_signup": False}}
    if row:
        try:
            config = json.loads(row["data"])
        except (TypeError, json.JSONDecodeError):
            pass
    config.setdefault("ui", {})["enable_signup"] = False
    config["embeddings"] = EMBEDDING_CONFIG
    payload = json.dumps(config, ensure_ascii=False)
    if row:
        conn.execute("UPDATE config SET data = ?, updated_at = ? WHERE id = ?", (payload, NOW_ISO, row["id"]))
    else:
        conn.execute(
            "INSERT INTO config (id, data, version, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (1, payload, 0, NOW_ISO, NOW_ISO),
        )


def _update_knowledge(conn: sqlite3.Connection, user_id: str) -> None:
    row = conn.execute("SELECT id, data, meta FROM knowledge WHERE name = ?", ("ua-field-ops",)).fetchone()
    if not row:
        return
    try:
        data = json.loads(row["data"])
    except (TypeError, json.JSONDecodeError):
        data = {}
    data["embedding_model"] = EMBEDDING_CONFIG["model"]
    data["embedding_provider"] = EMBEDDING_CONFIG["provider"]
    payload = json.dumps(data, ensure_ascii=False)
    meta = json.dumps({"last_seeded_by": "scripts/seed_openwebui_day5.py", "user_id": user_id})
    conn.execute(
        "UPDATE knowledge SET data = ?, meta = ?, updated_at = ? WHERE id = ?",
        (payload, meta, NOW_TS, row["id"]),
    )


if __name__ == "__main__":
    main()
