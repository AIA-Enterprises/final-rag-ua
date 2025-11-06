import logging
import os
from datetime import datetime, timezone
from typing import Optional
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.responses import JSONResponse
from sqlalchemy import func
from sqlalchemy.orm import Session

try:
    from agentic import route_message, translate_text
    from db import Base, engine, get_session
    from models import CaseRecord, DeletionLog
    from risk import assess_risk
    from schemas import (
        CaseDetail,
        CaseListResponse,
        CaseSummary,
        DeleteRequest,
        DeleteResponse,
        IntakePayload,
        IntakeResponse,
        MetricsResponse,
        RouteRequest,
        RouteResponse,
        ServiceListResponse,
        TranslationRequest,
        TranslationResponse,
    )
    from utils import compute_digest, normalize_phone
    from services_catalog import search_services
except ImportError:  # pragma: no cover
    from .agentic import route_message, translate_text
    from .db import Base, engine, get_session
    from .models import CaseRecord, DeletionLog
    from .risk import assess_risk
    from .schemas import (
        CaseDetail,
        CaseListResponse,
        CaseSummary,
        DeleteRequest,
        DeleteResponse,
        IntakePayload,
        IntakeResponse,
        MetricsResponse,
        RouteRequest,
        RouteResponse,
        ServiceListResponse,
        TranslationRequest,
        TranslationResponse,
    )
    from .utils import compute_digest, normalize_phone
    from .services_catalog import search_services

logger = logging.getLogger("intake-api")
log_level = os.getenv("INTAKE_LOG_LEVEL", "INFO").upper()
logging.basicConfig(level=log_level)

DATABASE_URL = os.getenv("INTAKE_DB_URL", "sqlite:////app/data/intake.db")
logger.info("Configured intake database URL: %s", DATABASE_URL)

app = FastAPI(
    title="Agentic RAG Intake API",
    description=(
        "Structured intake service for humanitarian case management. "
        "Persists consented records, performs risk triage, and exposes redacted retrieval endpoints."
    ),
    version="1.0.0",
)


@app.on_event("startup")
def on_startup() -> None:
    logger.info("Creating database schema if absent")
    Base.metadata.create_all(bind=engine)


@app.get("/healthz", status_code=status.HTTP_200_OK)
async def healthcheck() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/intake", response_model=IntakeResponse, status_code=status.HTTP_201_CREATED)
async def create_intake(
    payload: IntakePayload, session: Session = Depends(get_session)
) -> IntakeResponse:
    if not payload.consent:
        logger.warning("Rejected intake without consent")
        raise HTTPException(status_code=400, detail="Explicit consent is required")

    if not payload.phone and not payload.email:
        raise HTTPException(
            status_code=400,
            detail="At least one contact method (phone or email) must be provided",
        )

    summary = payload.summary.strip() if payload.summary else None

    normalized_phone = normalize_phone(payload.phone)
    normalized_email = payload.email.lower() if payload.email else None

    client_digest = compute_digest(payload.clientName, normalized_phone, normalized_email)
    if client_digest:
        existing = (
            session.query(CaseRecord)
            .filter(CaseRecord.client_digest == client_digest, CaseRecord.deleted_at.is_(None))
            .order_by(CaseRecord.created_at.desc())
            .first()
        )
        if existing:
            logger.info("Duplicate intake detected for client digest %s", client_digest)
            payload = IntakeResponse(
                caseId=existing.id,
                detail="Duplicate intake detected; existing case referenced",
                riskLevel=existing.risk_level,
                createdAt=existing.created_at,
            )
            return JSONResponse(status_code=status.HTTP_200_OK, content=payload.model_dump(mode="json"))

    risk = assess_risk(payload)

    record = CaseRecord(
        id=str(uuid4()),
        client_name=payload.clientName.strip() if payload.clientName else None,
        client_digest=client_digest,
        phone=normalized_phone,
        email=normalized_email,
        preferred_language=payload.preferredLanguage,
        case_type=payload.caseType,
        summary=summary,
        consent=payload.consent,
        urgency=payload.urgency,
        risk_level=risk.level,
        risk_reason=risk.reason,
        risk_flags=risk.flags or None,
        created_at=datetime.now(timezone.utc),
    )

    session.add(record)
    session.commit()
    session.refresh(record)

    logger.info(
        "Stored intake %s (caseType=%s, risk=%s, urgency=%s)",
        record.id,
        record.case_type,
        record.risk_level,
        record.urgency,
    )

    if record.risk_level == "high":
        logger.warning(
            "High-risk intake captured: id=%s reason=%s flags=%s",
            record.id,
            record.risk_reason,
            record.risk_flags,
        )
    elif record.risk_level == "medium":
        logger.info(
            "Medium-risk intake captured: id=%s reason=%s",
            record.id,
            record.risk_reason,
        )

    return IntakeResponse(
        caseId=record.id,
        detail="Intake recorded",
        riskLevel=record.risk_level,
        createdAt=record.created_at,
    )


@app.get("/intake", response_model=CaseListResponse)
async def list_intakes(
    session: Session = Depends(get_session),
    riskLevel: Optional[str] = Query(default=None, pattern="^(low|medium|high)$"),
    urgency: Optional[str] = Query(default=None, pattern="^(low|medium|high)$"),
    caseType: Optional[str] = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> CaseListResponse:
    query = session.query(CaseRecord).filter(CaseRecord.deleted_at.is_(None))

    if riskLevel:
        query = query.filter(CaseRecord.risk_level == riskLevel)
    if urgency:
        query = query.filter(CaseRecord.urgency == urgency)
    if caseType:
        query = query.filter(CaseRecord.case_type == caseType)

    total = query.count()
    rows = (
        query.order_by(CaseRecord.created_at.desc()).offset(offset).limit(limit).all()
    )

    items = [
        CaseSummary(
            caseId=row.id,
            caseType=row.case_type,
            urgency=row.urgency,
            riskLevel=row.risk_level,
            createdAt=row.created_at,
        )
        for row in rows
    ]
    return CaseListResponse(items=items, total=total)


@app.get("/intake/{case_id}", response_model=CaseDetail)
async def get_case(case_id: str, session: Session = Depends(get_session)) -> CaseDetail:
    record = session.get(CaseRecord, case_id)
    if not record or record.deleted_at is not None:
        raise HTTPException(status_code=404, detail="Case not found")

    return CaseDetail(
        caseId=record.id,
        clientName=record.client_name,
        phone=record.phone,
        email=record.email,
        preferredLanguage=record.preferred_language,
        caseType=record.case_type,
        summary=record.summary,
        consent=record.consent,
        urgency=record.urgency,
        riskLevel=record.risk_level,
        riskFlags=record.risk_flags or None,
        createdAt=record.created_at,
        updatedAt=record.updated_at,
    )


@app.post("/delete", response_model=DeleteResponse)
async def delete_case(
    request: DeleteRequest, session: Session = Depends(get_session)
) -> DeleteResponse:
    record = session.get(CaseRecord, request.clientId)
    if not record or record.deleted_at is not None:
        raise HTTPException(status_code=404, detail="Case not found")

    record.deleted_at = datetime.now(timezone.utc)
    deletion_log = DeletionLog(
        case_id=record.id,
        reason=request.reason,
        actor=request.actor,
        created_at=datetime.now(timezone.utc),
    )
    session.add(deletion_log)
    session.commit()
    session.refresh(record)

    logger.info("Soft deleted case %s", record.id)

    return DeleteResponse(
        detail="Case deleted",
        caseId=record.id,
        deletedAt=record.deleted_at,
    )


@app.get("/metrics", response_model=MetricsResponse)
async def metrics(session: Session = Depends(get_session)) -> MetricsResponse:
    total_cases = session.query(func.count(CaseRecord.id)).scalar() or 0
    deleted_cases = (
        session.query(func.count(CaseRecord.id))
        .filter(CaseRecord.deleted_at.is_not(None))
        .scalar()
        or 0
    )
    active_cases = total_cases - deleted_cases

    risk_breakdown = {
        level: session.query(func.count(CaseRecord.id))
        .filter(CaseRecord.deleted_at.is_(None), CaseRecord.risk_level == level)
        .scalar()
        or 0
        for level in ("low", "medium", "high")
    }

    urgency_breakdown = {
        level: session.query(func.count(CaseRecord.id))
        .filter(CaseRecord.deleted_at.is_(None), CaseRecord.urgency == level)
        .scalar()
        or 0
        for level in ("low", "medium", "high")
    }

    return MetricsResponse(
        totalCases=total_cases,
        activeCases=active_cases,
        deletedCases=deleted_cases,
        riskBreakdown=risk_breakdown,
        urgencyBreakdown=urgency_breakdown,
    )


@app.get("/services", response_model=ServiceListResponse)
async def list_services(q: Optional[str] = Query(default=None, min_length=0)) -> ServiceListResponse:
    results = search_services(q)
    items = [
        {
            "name": service.name,
            "region": service.region,
            "category": service.category,
            "description": service.description,
            "tags": list(service.tags),
            "contact": {
                "hotline": service.hotline,
                "email": service.email,
                "url": service.url,
            },
        }
        for service in results
    ]
    return ServiceListResponse(items=items)


@app.post("/agent/route", response_model=RouteResponse)
async def route_turn(payload: RouteRequest) -> RouteResponse:
    decision = route_message(payload.text, payload.history)
    safety_meta = (decision.metadata or {}).get("safety") if decision.metadata else None
    if decision.action == "ESCALATE" and safety_meta:
        logger.warning(
            "Safety escalation: categories=%s triggers=%s",
            ",".join(safety_meta.get("categories", [])),
            safety_meta.get("triggers", {}),
        )
    elif safety_meta and safety_meta.get("pii"):
        logger.info(
            "PII detected in router turn: %s",
            {key: len(values) for key, values in safety_meta["pii"].items()},
        )
    return RouteResponse(
        action=decision.action,
        reason=decision.reason,
        confidence=decision.confidence,
        detectedLanguage=decision.detected_language,
        metadata=decision.metadata,
    )


@app.post("/agent/translate", response_model=TranslationResponse)
async def translate_payload(payload: TranslationRequest) -> TranslationResponse:
    translated, detected, provider = translate_text(payload.text, payload.targetLanguage)
    return TranslationResponse(
        translatedText=translated,
        detectedLanguage=detected,
        provider=provider,
    )
