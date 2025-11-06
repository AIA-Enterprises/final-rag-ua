"""Curated catalogue of humanitarian services exposed via the Intake API."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List


@dataclass(frozen=True)
class Service:
    name: str
    region: str
    category: str
    description: str
    tags: tuple[str, ...]
    hotline: str | None = None
    email: str | None = None
    url: str | None = None

    def matches(self, query: str) -> bool:
        haystack = " ".join(
            filter(
                None,
                (
                    self.name,
                    self.region,
                    self.category,
                    self.description,
                    " ".join(self.tags),
                    self.hotline or "",
                    self.email or "",
                ),
            )
        ).lower()
        return all(token in haystack for token in query.split())


SERVICE_CATALOGUE: tuple[Service, ...] = (
    Service(
        name="UNHCR Field Protection Line",
        region="National",
        category="protection",
        description="Primary hotline for protection case referrals and urgent safeguarding incidents.",
        tags=("protection", "refugee", "gbv", "urgent"),
        hotline="0 800 307 711",
        url="https://help.unhcr.org/ukraine/en/contact-us/",
    ),
    Service(
        name="State Emergency Service 112",
        region="National",
        category="emergency",
        description="Emergency dispatch service for life threatening situations, fires, and medical support.",
        tags=("emergency", "fire", "medical", "rescue"),
        hotline="112",
    ),
    Service(
        name="UNFPA GBV Hotline",
        region="National",
        category="gbv",
        description="24/7 counselling and referral service for survivors of gender-based violence.",
        tags=("gbv", "counselling", "women", "urgent"),
        hotline="0 800 500 335",
        email="info@unfpa.org",
    ),
    Service(
        name="Shelter Cluster Winterization Desk",
        region="Lviv, Kharkiv",
        category="housing",
        description="Coordinates delivery of winterization kits and temporary shelter assistance for damaged housing.",
        tags=("housing", "winter", "shelter", "repairs"),
        email="shelter.ua@unhcr.org",
    ),
    Service(
        name="Legal Aid Hotline",
        region="National",
        category="legal",
        description="Free legal counselling for temporary protection, asylum procedures, and IDP documentation.",
        tags=("legal", "documentation", "idp"),
        hotline="0 800 213 103",
        url="https://legalaid.gov.ua/en/",
    ),
)


def search_services(query: str | None, limit: int = 10) -> List[Service]:
    if not query:
        return list(SERVICE_CATALOGUE[:limit])

    tokens = " ".join(query.split()).lower()
    results: list[tuple[int, Service]] = []
    for service in SERVICE_CATALOGUE:
        if service.matches(tokens):
            results.append((0, service))
            continue
        score = _tag_score(service.tags, tokens)
        if score > 0:
            results.append((score, service))
    results.sort(key=lambda item: (-item[0], item[1].name))
    return [service for _, service in results[:limit]]


def _tag_score(tags: Iterable[str], tokens: str) -> int:
    if not tokens:
        return 0
    score = 0
    for token in tokens.split():
        if any(token in tag for tag in tags):
            score += 1
    return score
