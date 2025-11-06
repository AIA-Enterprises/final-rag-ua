from dataclasses import dataclass
from typing import Dict, Tuple

try:
    from schemas import IntakePayload, RiskIndicators
except ImportError:  # pragma: no cover
    from .schemas import IntakePayload, RiskIndicators


HIGH_KEYWORDS = {
    "suicide",
    "self-harm",
    "kill myself",
    "kill him",
    "hurt myself",
    "hang",
    "відчай",
    "суїцид",
    "самогуб",
}

MEDIUM_KEYWORDS = {
    "violence",
    "harassment",
    "abuse",
    "threat",
    "danger",
    "chronic pain",
    "інсульт",
    "онколог",
    "насильство",
}


@dataclass
class RiskResult:
    level: str
    flags: Dict[str, bool]
    reason: str


def _indicator_score(indicators: RiskIndicators | None) -> Tuple[int, Dict[str, bool]]:
    score = 0
    flags: Dict[str, bool] = {}
    if not indicators:
        return score, flags

    if indicators.suicidalThoughts:
        score += 3
        flags["suicidal_thoughts"] = True
    if indicators.selfInjuriousBehaviour:
        score += 3
        flags["self_injurious_behaviour"] = True
    if indicators.psychiatricDisorders:
        score += 1
        flags["psychiatric_disorders"] = True
    if indicators.substanceUse:
        score += 1
        flags["substance_use"] = True
    if indicators.socialIsolation:
        score += 1
        flags["social_isolation"] = True
    if indicators.sadness:
        score += 1
        flags["persistent_sadness"] = True
    if indicators.humiliation:
        score += 1
        flags["humiliation"] = True
    if indicators.anger:
        score += 1
        flags["anger"] = True
    if indicators.sleepProblem:
        score += 1
        flags["sleep_problem"] = True

    return score, flags


def assess_risk(payload: IntakePayload) -> RiskResult:
    score = 0
    reason_parts = []
    indicators_score, flags = _indicator_score(payload.riskIndicators)
    score += indicators_score

    summary = (payload.summary or "").lower()
    if any(keyword in summary for keyword in HIGH_KEYWORDS):
        score += 3
        flags["high_risk_keywords"] = True
        reason_parts.append("high-risk keywords in summary")
    elif any(keyword in summary for keyword in MEDIUM_KEYWORDS):
        score += 1
        flags["medium_risk_keywords"] = True
        reason_parts.append("moderate-risk keywords in summary")

    if payload.urgency == "high":
        score += 2
        flags["declared_high_urgency"] = True
    elif payload.urgency == "medium":
        score += 1
        flags["declared_medium_urgency"] = True

    if payload.caseType == "health" and "pain" in summary:
        score += 1
        flags["chronic_health"] = True

    if payload.caseType == "legal" and "protection" in summary:
        score += 1
        flags["legal_protection"] = True

    if score >= 5:
        level = "high"
    elif score >= 2:
        level = "medium"
    else:
        level = "low"

    if not reason_parts:
        if level == "high":
            reason_parts.append("multiple critical indicators")
        elif level == "medium":
            reason_parts.append("elevated indicators present")
        else:
            reason_parts.append("no elevated indicators")

    return RiskResult(level=level, flags=flags, reason="; ".join(reason_parts))
