"""Database models (SQLAlchemy 2.0). SQLite by default, PostgreSQL through ``IVAI_DATABASE_URL``.

An inspection stores two distinct things, never mixed:
* the **model prediction** (class, confidence, probabilities, model identity), written once;
* the **conformity status**, which is ``pending_review`` until a quality operator sets it to
  ``compliant`` or ``non_compliant`` and confirms (or corrects) the defect class.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

STATUSES = ("pending_review", "compliant", "non_compliant")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Inspection(Base):
    __tablename__ = "inspections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    # image
    original_filename: Mapped[str] = mapped_column(String(255))
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    stored_name: Mapped[str] = mapped_column(String(80))
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    resized: Mapped[bool] = mapped_column(default=False)
    # model prediction (immutable)
    model_experiment: Mapped[str] = mapped_column(String(80))
    model_run: Mapped[str] = mapped_column(String(80))
    model_architecture: Mapped[str] = mapped_column(String(40))
    predicted_class: Mapped[str] = mapped_column(String(40), index=True)
    confidence: Mapped[float] = mapped_column(Float)
    probabilities: Mapped[dict] = mapped_column(JSON)
    warnings: Mapped[list] = mapped_column(JSON, default=list)
    # operator review (conformity decision)
    status: Mapped[str] = mapped_column(String(20), default="pending_review", index=True)
    reviewed_class: Mapped[str | None] = mapped_column(String(40), nullable=True)
    reviewer: Mapped[str | None] = mapped_column(String(80), nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    review_comment: Mapped[str | None] = mapped_column(Text, nullable=True)


def make_session_factory(database_url: str):
    kwargs = {"connect_args": {"check_same_thread": False}} if database_url.startswith("sqlite") else {}
    if database_url.startswith("sqlite:///"):
        from pathlib import Path
        Path(database_url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(database_url, **kwargs)
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)
