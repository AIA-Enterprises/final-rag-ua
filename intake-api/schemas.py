from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, EmailStr, Field, ConfigDict


class RiskIndicators(BaseModel):
    model_config = ConfigDict(extra="ignore")

    suicidalThoughts: bool = Field(False, alias="suicidalThoughts")
    selfInjuriousBehaviour: bool = Field(False, alias="selfInjuriousBehaviour")
    psychiatricDisorders: bool = Field(False, alias="psychiatricDisorders")
    substanceUse: bool = Field(False, alias="substanceUse")
    anger: bool = Field(False, alias="anger")
    sleepProblem: bool = Field(False, alias="sleepProblem")
    socialIsolation: bool = Field(False, alias="socialIsolation")
    sadness: bool = Field(False, alias="sadness")
    humiliation: bool = Field(False, alias="humiliation")


class IntakePayload(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    clientName: Optional[str] = Field(default=None, description="Client full name")
    phone: Optional[str] = Field(default=None, description="Phone number (E.164 if possible)")
    email: Optional[EmailStr] = Field(default=None, description="Email address")
    preferredLanguage: Literal["uk", "en"] = Field(default="uk")
    caseType: Literal["benefits", "housing", "legal", "health", "other"]
    summary: Optional[str] = Field(default=None, description="Short description of the request", max_length=600)
    consent: bool = Field(description="User provided explicit consent to store the record")
    urgency: Literal["low", "medium", "high"] = Field(default="low")
    riskIndicators: Optional[RiskIndicators] = Field(default=None, description="Structured risk flags from screening")


class IntakeResponse(BaseModel):
    caseId: str
    detail: str
    riskLevel: Literal["low", "medium", "high"]
    createdAt: datetime


class CaseSummary(BaseModel):
    caseId: str
    caseType: str
    urgency: str
    riskLevel: str
    createdAt: datetime


class CaseDetail(BaseModel):
    caseId: str
    clientName: Optional[str] = None
    phone: Optional[str] = None
    email: Optional[str] = None
    preferredLanguage: str
    caseType: str
    summary: Optional[str] = None
    consent: bool
    urgency: str
    riskLevel: str
    riskFlags: dict | None = None
    createdAt: datetime
    updatedAt: datetime


class CaseListResponse(BaseModel):
    items: list[CaseSummary]
    total: int


class DeleteRequest(BaseModel):
    clientId: str = Field(description="Unique client identifier to purge")
    reason: Optional[str] = Field(default=None, description="Optional justification for deletion")
    actor: Optional[str] = Field(default=None, description="Operator initiating the deletion")


class DeleteResponse(BaseModel):
    detail: str
    caseId: str
    deletedAt: datetime


class MetricsResponse(BaseModel):
    totalCases: int
    activeCases: int
    deletedCases: int
    riskBreakdown: dict[str, int]
    urgencyBreakdown: dict[str, int]


class ServiceContact(BaseModel):
    hotline: Optional[str] = None
    email: Optional[str] = None
    url: Optional[str] = None


class ServiceRecord(BaseModel):
    name: str
    region: str
    category: str
    description: str
    tags: list[str]
    contact: ServiceContact


class ServiceListResponse(BaseModel):
    items: list[ServiceRecord]


class RouteRequest(BaseModel):
    text: str = Field(min_length=1, description="Most recent user turn")
    history: list[str] | None = Field(
        default=None, description="Previous user messages for context"
    )
    metadata: dict[str, Any] | None = Field(
        default=None, description="Optional channel metadata"
    )


class RouteResponse(BaseModel):
    action: Literal["ESCALATE", "INTAKE", "UA_ASSISTANT", "UA_REASONER", "UA_TRANSLATOR"]
    reason: str
    confidence: float
    detectedLanguage: str
    metadata: dict[str, Any] | None = None


class TranslationRequest(BaseModel):
    text: str = Field(min_length=1, description="Source text to translate")
    targetLanguage: Literal["uk", "en"] = Field(default="uk")


class TranslationResponse(BaseModel):
    translatedText: str
    detectedLanguage: str
    provider: str
