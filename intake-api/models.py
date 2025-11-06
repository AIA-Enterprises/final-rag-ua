from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import Boolean, Column, DateTime, Integer, String, Text
from sqlalchemy.dialects.sqlite import JSON as SqliteJSON
from sqlalchemy.types import JSON

try:
    from db import Base
except ImportError:  # pragma: no cover
    from .db import Base


JSONType = SqliteJSON().with_variant(JSON(none_as_null=True), "postgresql")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class CaseRecord(Base):
    __tablename__ = "cases"

    id = Column(String(36), primary_key=True)
    client_name = Column(String(255), nullable=True)
    client_digest = Column(String(64), nullable=True, index=True)
    phone = Column(String(32), nullable=True)
    email = Column(String(320), nullable=True)
    preferred_language = Column(String(2), nullable=False, default="uk")
    case_type = Column(String(16), nullable=False)
    summary = Column(Text, nullable=True)
    consent = Column(Boolean, nullable=False, default=True)
    urgency = Column(String(8), nullable=False, default="low")
    risk_level = Column(String(8), nullable=False, default="low")
    risk_reason = Column(Text, nullable=True)
    risk_flags = Column(JSONType, nullable=True)
    created_at = Column(DateTime, nullable=False, default=utc_now)
    updated_at = Column(DateTime, nullable=False, default=utc_now, onupdate=utc_now)
    deleted_at = Column(DateTime, nullable=True)


class DeletionLog(Base):
    __tablename__ = "deletion_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    case_id = Column(String(36), nullable=False, index=True)
    reason = Column(Text, nullable=True)
    created_at = Column(DateTime, nullable=False, default=utc_now)
    actor = Column(String(128), nullable=True)
