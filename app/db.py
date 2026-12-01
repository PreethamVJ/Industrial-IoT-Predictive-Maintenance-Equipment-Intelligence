"""Database layer: SQLAlchemy models, engine, session, seeding.

Works with SQLite out of the box. Point DATABASE_URL at PostgreSQL to use
Grafana-backed dashboards against the same tables.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from .config import settings


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Machine(Base):
    __tablename__ = "machines"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    machine_id: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    machine_type: Mapped[str] = mapped_column(String(64))
    production_line: Mapped[str] = mapped_column(String(64), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class TelemetryReading(Base):
    __tablename__ = "telemetry_readings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    machine_id: Mapped[str] = mapped_column(String(32), index=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    temperature: Mapped[float] = mapped_column(Float)
    vibration: Mapped[float] = mapped_column(Float)
    rpm: Mapped[float] = mapped_column(Float)
    pressure: Mapped[float] = mapped_column(Float)
    current: Mapped[float] = mapped_column(Float)
    acoustic: Mapped[float] = mapped_column(Float)
    raw: Mapped[dict] = mapped_column(JSON, default=dict)


Index("ix_telemetry_machine_ts", TelemetryReading.machine_id, TelemetryReading.ts)

class HealthScore(Base):
    __tablename__ = "health_scores"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    machine_id: Mapped[str] = mapped_column(String(32), index=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    score: Mapped[float] = mapped_column(Float)  # 0..100
    band: Mapped[str] = mapped_column(String(16))  # HEALTHY / WATCH / DEGRADED / CRITICAL
    anomaly_score: Mapped[float] = mapped_column(Float, default=0.0)
    failure_probability: Mapped[float] = mapped_column(Float, default=0.0)
    detail: Mapped[dict] = mapped_column(JSON, default=dict)


class FailurePrediction(Base):
    __tablename__ = "failure_predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    machine_id: Mapped[str] = mapped_column(String(32), index=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    failure_probability: Mapped[float] = mapped_column(Float)
    risk_band: Mapped[str] = mapped_column(String(16))  # LOW / MEDIUM / HIGH / CRITICAL
    horizon_ticks: Mapped[int] = mapped_column(Integer, default=15)
    top_factors: Mapped[list] = mapped_column(JSON, default=list)  # SHAP explanations
    model_version: Mapped[str] = mapped_column(String(64), default="")


class Alert(Base):
    __tablename__ = "alerts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    machine_id: Mapped[str] = mapped_column(String(32), index=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    rule: Mapped[str] = mapped_column(String(64), index=True)
    severity: Mapped[str] = mapped_column(String(16))  # INFO / WARNING / CRITICAL
    message: Mapped[str] = mapped_column(Text)
    detail: Mapped[dict] = mapped_column(JSON, default=dict)
    acknowledged: Mapped[bool] = mapped_column(Boolean, default=False)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class DowntimeEvent(Base):
    __tablename__ = "downtime_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    machine_id: Mapped[str] = mapped_column(String(32), index=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    cause: Mapped[str] = mapped_column(String(128), default="")
    lost_minutes: Mapped[float] = mapped_column(Float, default=0.0)
    predicted_before_failure: Mapped[bool] = mapped_column(Boolean, default=False)


class MaintenanceLog(Base):
    __tablename__ = "maintenance_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    machine_id: Mapped[str] = mapped_column(String(32), index=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    action: Mapped[str] = mapped_column(String(128))
    triggered_by: Mapped[str] = mapped_column(String(64), default="")
    notes: Mapped[str] = mapped_column(Text, default="")


# --------------------------------------------------------------------------- #
# engine / session / init                                                     #
# --------------------------------------------------------------------------- #


def _connect_args(url: str) -> dict:
    if url.startswith("sqlite"):
        return {"check_same_thread": False}
    return {}


def get_engine(url: str | None = None):
    db_url = url or os.getenv("DATABASE_URL", settings.database_url)
    return create_engine(db_url, connect_args=_connect_args(db_url), pool_pre_ping=True)


def get_session(url: str | None = None) -> sessionmaker:
    return sessionmaker(bind=get_engine(url), expire_on_commit=False)


def init_db(url: str | None = None) -> None:
    Base.metadata.create_all(get_engine(url))


DEFAULT_FLEET = [
    ("CNC-01", "cnc_mill", "Line A"),
    ("CNV-01", "conveyor", "Line A"),
    ("HYD-01", "hydraulic_press", "Line B"),
    ("CMP-01", "compressor", "Utilities"),
    ("RBT-01", "robotic_arm", "Line B"),
]


def seed_machines(session) -> None:
    """Insert the default simulated fleet if the machine table is empty."""
    if session.query(Machine).count() > 0:
        return
    for machine_id, machine_type, line in DEFAULT_FLEET:
        session.add(Machine(machine_id=machine_id, machine_type=machine_type, production_line=line))
    session.commit()