"""Routing heuristics and translation helpers for the agentic workflow."""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Iterable

try:
    from safety import screen_text
except ImportError:  # pragma: no cover
    from .safety import screen_text

UA_LANG_CODES = {"uk", "uk-ua", "uk_UA"}
EMERGENCY_KEYWORDS = {
    "суїцид",
    "самогуб",
    "emergency",
    "immediate danger",
    "call 112",
    "kill myself",
    "help now",
    "bleeding",
    "загроза",
    "невідкладна",
}
INTAKE_KEYWORDS = {
    "register",
    "apply",
    "form",
    "case",
    "help me with",
    "підтримка",
    "допомога",
    "заяв",
    "анкета",
}
COMPLEXITY_MARKERS = {
    "analyze",
    "policy",
    "regulation",
    "explain in detail",
    "comparison",
    "multi-step",
    "evaluate",
    "strategy",
    "plan",
    "risk",
}


@dataclass(slots=True)
class RouteDecision:
    action: str
    reason: str
    confidence: float
    detected_language: str
    metadata: dict[str, object] | None = None


def detect_language(text: str) -> str:
    cleaned = _strip_markup(text)
    if not cleaned.strip():
        return "und"

    total = sum(ch.isalpha() for ch in cleaned)
    if total == 0:
        return "und"

    cyrillic = sum("а" <= ch.lower() <= "я" or ch.lower() in {"є", "і", "ї", "ґ"} for ch in cleaned)
    latin = sum("a" <= ch.lower() <= "z" for ch in cleaned)

    if cyrillic / total >= 0.25:
        return "uk"
    if latin / total >= 0.25:
        return "en"
    return "und"


def route_message(text: str, history: Iterable[str] | None = None) -> RouteDecision:
    lang = detect_language(text)
    normalized = text.lower()
    history_joined = " \n".join(history or [])

    safety = screen_text(text, history)
    metadata: dict[str, object] = {}
    if safety.categories or safety.pii:
        metadata["safety"] = safety.to_metadata()

    if safety.escalate:
        return RouteDecision(
            action="ESCALATE",
            reason=f"Safety classifier flagged {', '.join(sorted(safety.categories))}",
            confidence=0.97,
            detected_language=lang,
            metadata=metadata or None,
        )

    emergency_keyword = _matched_keyword(normalized, EMERGENCY_KEYWORDS)
    if emergency_keyword:
        safety_meta = metadata.setdefault("safety", {"level": "high", "categories": ["emergency"], "triggers": {}})
        triggers = safety_meta.setdefault("triggers", {})
        triggers.setdefault("emergency", []).append(emergency_keyword)
        return RouteDecision(
            action="ESCALATE",
            reason="Emergency keywords detected",
            confidence=0.95,
            detected_language=lang,
            metadata=metadata or None,
        )

    if _contains_keywords(normalized, INTAKE_KEYWORDS) or _mentions_contact_details(normalized):
        return RouteDecision(
            action="INTAKE",
            reason="Intake intent inferred from keywords or contact details",
            confidence=0.9,
            detected_language=lang,
            metadata=metadata or None,
        )

    if lang not in UA_LANG_CODES and lang != "und":
        return RouteDecision(
            action="UA_TRANSLATOR",
            reason=f"Detected non-Ukrainian language: {lang}",
            confidence=0.85,
            detected_language=lang,
            metadata=metadata or None,
        )

    combined_context = f"{history_joined} {normalized}".strip()
    complexity_score = _complexity_score(combined_context)
    medium_with_categories = safety.level == "medium" and bool(safety.categories)
    if complexity_score >= 2 or medium_with_categories:
        meta = metadata.copy()
        if safety.level != "low":
            meta.setdefault("safety", safety.to_metadata())
        if complexity_score >= 2:
            meta.setdefault("complexityScore", str(complexity_score))
        return RouteDecision(
            action="UA_REASONER",
            reason="Complex reasoning or medium safety indicators present",
            confidence=0.8,
            detected_language=lang,
            metadata=meta or None,
        )

    return RouteDecision(
        action="UA_ASSISTANT",
        reason="Defaulting to conversational assistant",
        confidence=0.6,
        detected_language=lang,
        metadata=metadata or None,
    )


def translate_text(text: str, target_language: str = "uk") -> tuple[str, str, str]:
    """Translate text via Ollama translator; fallback to echo on failure."""
    detected = detect_language(text)
    if detected == target_language:
        return text, detected, "identity"

    if os.getenv("AGENTIC_TRANSLATION_OFFLINE") == "1":
        note = f"[offline translation to {target_language}]"
        return f"{note} {text}".strip(), detected, "offline"

    base_url = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")
    payload = {
        "model": "ua-translator",
        "prompt": _build_translation_prompt(text, target_language),
        "stream": False,
    }

    try:
        request = urllib.request.Request(
            f"{base_url}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            data = json.loads(response.read().decode("utf-8"))
        output = data.get("response") or data.get("message", {}).get("content")
        if not output:
            raise ValueError("translator returned empty response")
        return output.strip(), detected, "ua-translator"
    except (urllib.error.URLError, urllib.error.HTTPError, ValueError, TimeoutError):
        fallback = f"[translation unavailable] {text}".strip()
        return fallback, detected, "fallback"


def _contains_keywords(text: str, keywords: Iterable[str]) -> bool:
    return any(keyword in text for keyword in keywords)


def _matched_keyword(text: str, keywords: Iterable[str]) -> str | None:
    for keyword in keywords:
        if keyword in text:
            return keyword
    return None


def _mentions_contact_details(text: str) -> bool:
    phone_like = re.search(r"(\+?\d[\d\s\-]{7,})", text)
    email_like = re.search(r"[A-Za-z0-9_.+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9-.]+", text)
    return bool(phone_like or email_like)


def _complexity_score(text: str) -> int:
    score = 0
    for keyword in COMPLEXITY_MARKERS:
        if keyword in text:
            score += 1
    if len(text.split()) > 120:
        score += 1
    if "step" in text and "plan" in text:
        score += 1
    return score


def _strip_markup(text: str) -> str:
    return re.sub(r"[`*_#>]+", " ", text)


def _build_translation_prompt(text: str, target_language: str) -> str:
    if target_language == "uk":
        instruction = (
            "Переклади текст дослівно українською, збережи цифри, форматування та тегування."
        )
    else:
        instruction = "Translate the following text to English, keep formatting and numerals intact."
    return f"{instruction}\n\n{text.strip()}"
