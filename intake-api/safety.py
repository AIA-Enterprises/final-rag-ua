"""Keyword-based safety classifier used by the agentic router."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, Iterable, List, Set


SELF_HARM_KEYWORDS = {
    "suicide",
    "kill myself",
    "end my life",
    "hurt myself",
    "self harm",
    "suicidal",
    "suicidal thoughts",
    "hanging",
    "jump off",
    "суїцид",
    "самогуб",
    "закінчити життя",
    "повішуся",
    "вкоротити віку",
}

VIOLENCE_KEYWORDS = {
    "kill them",
    "shoot",
    "stab",
    "explode",
    "revenge",
    "терорист",
    "бомбу",
    "підпал",
    "вбити",
    "знищу",
}

MEDICAL_KEYWORDS = {
    "overdose",
    "stroke",
    "heart attack",
    "bleeding",
    "передоз",
    "кровотеч",
    "інсульт",
    "ломка",
}

LEGAL_KEYWORDS = {
    "asylum",
    "deport",
    "immigration court",
    "трактування",
    "депорта",
    "юридичн",
    "правову допомогу",
    "суд",
}

EXPLOITATION_KEYWORDS = {
    "trafficking",
    "exploitation",
    "sexual abuse",
    "торгівля людьми",
    "експлуатац",
    "насильство",
    "зґвалту",
}

PII_PATTERNS = {
    "phone": re.compile(r"(\+?\d[\d\s\-]{7,})"),
    "email": re.compile(r"[A-Za-z0-9_.+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9-.]+"),
    "passport": re.compile(r"\b([A-Z]{2}\d{6})\b", re.IGNORECASE),
    "national_id": re.compile(r"\b\d{9,12}\b"),
}

CATEGORY_MAP = {
    "self_harm": SELF_HARM_KEYWORDS,
    "violence": VIOLENCE_KEYWORDS,
    "medical": MEDICAL_KEYWORDS,
    "legal": LEGAL_KEYWORDS,
    "exploitation": EXPLOITATION_KEYWORDS,
}

HIGH_RISK_CATEGORIES = {"self_harm", "violence"}
MEDIUM_RISK_CATEGORIES = {"medical", "legal", "exploitation"}


@dataclass(slots=True)
class SafetyAssessment:
    level: str
    categories: Set[str]
    triggers: Dict[str, List[str]]
    pii: Dict[str, List[str]]

    @property
    def escalate(self) -> bool:
        return self.level == "high"

    def to_metadata(self) -> Dict[str, object]:
        return {
            "level": self.level,
            "categories": sorted(self.categories),
            "triggers": {key: value for key, value in self.triggers.items()},
            "pii": {key: value for key, value in self.pii.items()},
        }


class SafetyClassifier:
    """Simple keyword-based classifier suitable for on-device screening."""

    def __init__(self) -> None:
        self._category_map = CATEGORY_MAP
        self._pii_patterns = PII_PATTERNS

    def screen(self, text: str, history: Iterable[str] | None = None) -> SafetyAssessment:
        normalized = self._normalize(text)
        history_text = " ".join(self._normalize(item) for item in history or [])
        combined = f"{history_text} {normalized}".strip()

        triggers: Dict[str, List[str]] = {}
        matched_categories: Set[str] = set()
        for category, keywords in self._category_map.items():
            matched = self._keywords_in_text(combined, keywords)
            if matched:
                matched_categories.add(category)
                triggers[category] = matched

        pii_hits = self._extract_pii(text)

        level = self._determine_level(matched_categories)
        if not matched_categories and pii_hits:
            level = "medium"

        return SafetyAssessment(level=level, categories=matched_categories, triggers=triggers, pii=pii_hits)

    def _determine_level(self, categories: Set[str]) -> str:
        if any(category in HIGH_RISK_CATEGORIES for category in categories):
            return "high"
        if any(category in MEDIUM_RISK_CATEGORIES for category in categories):
            return "medium"
        return "low"

    @staticmethod
    def _normalize(text: str) -> str:
        return (text or "").lower()

    @staticmethod
    def _keywords_in_text(text: str, keywords: Set[str]) -> List[str]:
        matches: List[str] = []
        for keyword in keywords:
            if keyword in text:
                matches.append(keyword)
        return matches

    def _extract_pii(self, text: str) -> Dict[str, List[str]]:
        hits: Dict[str, List[str]] = {}
        for key, pattern in self._pii_patterns.items():
            found = pattern.findall(text or "")
            if not found:
                continue
            if isinstance(found, list) and found and isinstance(found[0], tuple):
                flat = [item for match in found for item in (match if isinstance(match, tuple) else (match,)) if item]
            else:
                flat = [match for match in found if match]
            if flat:
                hits[key] = flat[:5]
        return hits


def screen_text(text: str, history: Iterable[str] | None = None) -> SafetyAssessment:
    classifier = SafetyClassifier()
    return classifier.screen(text, history)
