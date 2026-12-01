"""Maintenance intelligence REST API (FastAPI).

Serves machine health scoring, failure-risk predictions with SHAP
explanations, downtime analytics and the live alert feed to Grafana /
any dashboard client.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi import Depends, FastAPI, HTTPException, Query
from sqlalchemy.orm import Session, sessionmaker

from .config import settings
from .db import (
    Base,
    Alert,
    DowntimeEvent,
    FailurePrediction,
    HealthScore,
    Machine,
    TelemetryReading,
    get_engine,
    init_db,
)

app = FastAPI(
    title="Industrial IoT Predictive Maintenance API",
    description="Equipment intelligence: health scores, explainable failure risk, downtime analytics.",
    version="1.0.0",
)

_session_factory: sessionmaker | None = None


def get_db() -> Session:
    db = _session_factory()  # type: ignore[union-attr]
    try:
        yield db
    finally:
        db.close()


def configure_app(database_url: str | None = None) -> sessionmaker:
    """Bind the app to a database (used by tests and startup)."""
    global _session_factory
    engine = get_engine(database_url)
    Base.metadata.create_all(engine)
    _session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    return _session_factory


@app.on_event("startup")
def startup() -> None:
    configure_app()


# --- helpers -------------------------------------------------------------


def _machine_or_404(db: Session, machine_id: str) -> Machine:
    machine = db.query(Machine).filter_by(machine_id=machine_id).first()
    if machine is None:
        raise HTTPException(404, f"Unknown machine '{machine_id}'")
    return machine


def _latest_health(db: Session, machine_id: str) -> HealthScore | None:
    return (
        db.query(HealthScore)
        .filter_by(machine_id=machine_id)
        .order_by(HealthScore.ts.desc(), HealthScore.id.desc())
        .first()
    )


def _health_out(hs: HealthScore | None) -> dict:
    if hs is None:
        return {"score": None, "band": "UNKNOWN"}
    return {
        "score": hs.score,
        "band": hs.band,
        "anomaly_score": hs.anomaly_score,
        "failure_probability": hs.failure_probability,
        "detail": hs.detail,
        "ts": hs.ts,
    }


def _prediction_out(p: FailurePrediction | None) -> dict | None:
    if p is None:
        return None
    return {
        "failure_probability": p.failure_probability,
        "risk_band": p.risk_band,
        "horizon_ticks": p.horizon_ticks,
        "top_factors": p.top_factors,
        "model_version": p.model_version,
        "ts": p.ts,
    }


def _telemetry_out(r: TelemetryReading | None) -> dict | None:
    if r is None:
        return None
    return {
        "ts": r.ts,
        "temperature": r.temperature,
        "vibration": r.vibration,
        "rpm": r.rpm,
        "pressure": r.pressure,
        "current": r.current,
        "acoustic": r.acoustic,
    }


def _alert_out(a: Alert) -> dict:
    return {
        "id": a.id,
        "rule": a.rule,
        "severity": a.severity,
        "message": a.message,
        "detail": a.detail,
        "ts": a.ts,
        "acknowledged": a.acknowledged,
    }


def _downtime_out(d: DowntimeEvent) -> dict:
    return {
        "id": d.id,
        "started_at": d.started_at,
        "ended_at": d.ended_at,
        "cause": d.cause,
        "lost_minutes": d.lost_minutes,
        "predicted_before_failure": d.predicted_before_failure,
    }


# --- fleet & machines ----------------------------------------------------


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "time": datetime.now(timezone.utc).isoformat()}


@app.get("/api/machines")
def list_machines(db: Session = Depends(get_db)) -> dict:
    machines = db.query(Machine).all()
    out = []
    for m in machines:
        hs = _latest_health(db, m.machine_id)
        out.append(
            {
                "machine_id": m.machine_id,
                "machine_type": m.machine_type,
                "production_line": m.production_line,
                "health": _health_out(hs),
            }
        )
    return {"count": len(out), "machines": out}


@app.get("/api/machines/{machine_id}")
def machine_detail(machine_id: str, db: Session = Depends(get_db)) -> dict:
    m = _machine_or_404(db, machine_id)
    hs = _latest_health(db, machine_id)
    latest_pred = (
        db.query(FailurePrediction)
        .filter_by(machine_id=machine_id)
        .order_by(FailurePrediction.ts.desc(), FailurePrediction.id.desc())
        .first()
    )
    latest_telemetry = (
        db.query(TelemetryReading)
        .filter_by(machine_id=machine_id)
        .order_by(TelemetryReading.ts.desc(), TelemetryReading.id.desc())
        .first()
    )
    return {
        "machine_id": m.machine_id,
        "machine_type": m.machine_type,
        "production_line": m.production_line,
        "health": _health_out(hs),
        "latest_prediction": _prediction_out(latest_pred),
        "latest_telemetry": _telemetry_out(latest_telemetry),
    }


@app.get("/api/machines/{machine_id}/telemetry/latest")
def latest_telemetry(machine_id: str, db: Session = Depends(get_db)) -> dict:
    _machine_or_404(db, machine_id)
    reading = (
        db.query(TelemetryReading)
        .filter_by(machine_id=machine_id)
        .order_by(TelemetryReading.ts.desc(), TelemetryReading.id.desc())
        .first()
    )
    if reading is None:
        raise HTTPException(404, "No telemetry recorded yet")
    return _telemetry_out(reading)


@app.get("/api/machines/{machine_id}/health")
def machine_health(
    machine_id: str,
    history: int = Query(50, ge=1, le=1000),
    db: Session = Depends(get_db),
) -> dict:
    _machine_or_404(db, machine_id)
    rows = (
        db.query(HealthScore)
        .filter_by(machine_id=machine_id)
        .order_by(HealthScore.ts.desc(), HealthScore.id.desc())
        .limit(history)
        .all()
    )
    rows.reverse()
    return {
        "machine_id": machine_id,
        "current": _health_out(_latest_health(db, machine_id)),
        "history": [
            {"ts": r.ts, "score": r.score, "band": r.band, "anomaly_score": r.anomaly_score}
            for r in rows
        ],
    }


@app.get("/api/machines/{machine_id}/risk")
def machine_risk(machine_id: str, db: Session = Depends(get_db)) -> dict:
    """Latest failure-risk prediction with SHAP-based explanation."""
    _machine_or_404(db, machine_id)
    pred = (
        db.query(FailurePrediction)
        .filter_by(machine_id=machine_id)
        .order_by(FailurePrediction.ts.desc(), FailurePrediction.id.desc())
        .first()
    )
    if pred is None:
        raise HTTPException(404, "No predictions recorded yet")
    return {"machine_id": machine_id, **_prediction_out(pred)}


@app.get("/api/machines/{machine_id}/history")
def machine_history(
    machine_id: str,
    hours: float = Query(24, gt=0, le=720),
    metric: str = Query(
        "temperature",
        pattern="^(temperature|vibration|rpm|pressure|current|acoustic)$",
    ),
    db: Session = Depends(get_db),
) -> dict:
    _machine_or_404(db, machine_id)
    since = datetime.now(timezone.utc) - timedelta(hours=hours)
    rows = (
        db.query(TelemetryReading.ts, getattr(TelemetryReading, metric))
        .filter(TelemetryReading.machine_id == machine_id, TelemetryReading.ts >= since)
        .order_by(TelemetryReading.ts)
        .all()
    )
    return {
        "machine_id": machine_id,
        "metric": metric,
        "points": [{"ts": ts, metric: value} for ts, value in rows],
    }


@app.get("/api/machines/{machine_id}/alerts")
def machine_alerts(machine_id: str, db: Session = Depends(get_db)) -> dict:
    _machine_or_404(db, machine_id)
    rows = (
        db.query(Alert)
        .filter_by(machine_id=machine_id)
        .order_by(Alert.ts.desc())
        .limit(100)
        .all()
    )
    return {"machine_id": machine_id, "alerts": [_alert_out(a) for a in rows]}


@app.get("/api/machines/{machine_id}/downtime")
def machine_downtime(machine_id: str, db: Session = Depends(get_db)) -> dict:
    _machine_or_404(db, machine_id)
    rows = (
        db.query(DowntimeEvent)
        .filter_by(machine_id=machine_id)
        .order_by(DowntimeEvent.started_at.desc())
        .all()
    )
    return {"machine_id": machine_id, "downtime": [_downtime_out(d) for d in rows]}