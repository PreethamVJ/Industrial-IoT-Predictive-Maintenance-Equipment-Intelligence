"""Event-driven MQTT ingestion pipeline.

Subscribes to ``factory/+/telemetry``, validates payloads, persists raw
readings, maintains rolling windows, and per tick runs:

    anomaly detection -> failure prediction -> health scoring -> alerting

Loopback mode (no broker) feeds payloads straight into the pipeline so the
full flow runs on a laptop for the interview demo.
"""
from __future__ import annotations

import json
import logging

import paho.mqtt.client as mqtt
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.orm import Session

from .analytics import SensorWindow, build_feature_vector, health_score, risk_band
from .alerts import AlertEngine
from .config import settings
from .db import DowntimeEvent, FailurePrediction, HealthScore, Machine, TelemetryReading, utcnow

logger = logging.getLogger(__name__)


class TelemetryPayload(BaseModel):
    """Validated MQTT telemetry contract."""

    machine_id: str = Field(min_length=1, max_length=32)
    temperature: float = Field(ge=-20, le=250)
    vibration: float = Field(ge=0, le=100)
    rpm: float = Field(ge=0, le=50000)
    pressure: float = Field(ge=0, le=1000)
    current: float = Field(ge=0, le=1000)
    acoustic: float = Field(ge=0, le=200)


class TelemetryIngestor:
    """Consumes one telemetry message end-to-end; doubles as MQTT callback."""

    def __init__(
        self,
        session_factory,
        model,
        explainer,
        detector,
        baselines: dict[str, dict[str, float]],
        alert_publisher=None,
        horizon: int = 15,
        window_size: int = 60,
        min_window: int = 15,
    ):
        self.session_factory = session_factory
        self.model = model
        self.explainer = explainer
        self.detector = detector
        self.baselines = baselines
        self.alert_publisher = alert_publisher
        self.horizon = horizon
        self.window_size = window_size
        self.min_window = min_window
        self.windows: dict[str, SensorWindow] = {}
        self.tick_counter: dict[str, int] = {}
        self.alert_engine = AlertEngine(
            sink=self._persist_alert,
            cooldown_ticks=settings.alert_cooldown_ticks,
            risk_threshold=settings.risk_alert_threshold,
        )
        self.stats = {"processed": 0, "invalid": 0, "alerts": 0, "predictions": 0}

    # -- alert sink -------------------------------------------------------
    def _persist_alert(self, alert) -> None:
        with self.session_factory() as session:
            session.add(alert)
            session.commit()
        self.stats["alerts"] += 1
        if self.alert_publisher is not None:
            self.alert_publisher.publish_alert(alert)

    # -- MQTT wiring ------------------------------------------------------
    def make_mqtt_client(self) -> mqtt.Client:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        client.on_connect = self._on_connect
        client.on_message = self._on_message
        return client

    def _on_connect(self, client, userdata, flags, reason_code, properties=None):
        client.subscribe(settings.telemetry_topic, qos=1)
        logger.info("Subscribed to %s (rc=%s)", settings.telemetry_topic, reason_code)

    def _on_message(self, client, userdata, msg):
        self.handle_message(msg.topic, msg.payload)

    # -- core -------------------------------------------------------------
    def handle_message(self, topic: str, payload: bytes) -> dict | None:
        """Process a single raw MQTT message through the full pipeline."""
        try:
            data = json.loads(payload)
            valid = TelemetryPayload.model_validate(data)
        except (json.JSONDecodeError, ValidationError) as exc:
            self.stats["invalid"] += 1
            logger.debug("Rejected telemetry on %s: %s", topic, exc)
            return None

        machine_id = valid.machine_id
        payload_dict = valid.model_dump()
        payload_dict.pop("machine_id", None)  # avoid clash with explicit kwarg below
        self.windows.setdefault(machine_id, SensorWindow(max_len=self.window_size))
        self.tick_counter.setdefault(machine_id, 0)
        tick = self.tick_counter[machine_id]
        self.tick_counter[machine_id] = tick + 1
        self.stats["processed"] += 1

        from .db import init_db, seed_machines

        with self.session_factory() as session:
            self._ensure_machine(session, machine_id, data)
            session.add(TelemetryReading(machine_id=machine_id, **payload_dict, raw={"topic": topic}))
            window = self.windows[machine_id]
            window.push(payload_dict)
            result: dict | None = None
            if len(window) >= self.min_window:
                result = self._analyse(session, machine_id, tick, payload_dict, window)
            session.commit()
            return result

    def _ensure_machine(self, session: Session, machine_id: str, data: dict) -> None:
        if not session.query(Machine).filter_by(machine_id=machine_id).first():
            session.add(Machine(machine_id=machine_id, machine_type=data.get("machine_type", "unknown")))
            session.flush()

    def _analyse(self, session: Session, machine_id: str, tick: int, payload: dict, window: SensorWindow) -> dict:
        mtype = payload.get("machine_type", "")
        baseline = self.baselines.get(mtype, {})
        matrix = window.matrix()

        # 1) anomaly detection
        anomaly = self.detector.detect(matrix)

        # 2) failure probability + SHAP explanation
        fv = build_feature_vector(window, baseline)
        failure_probability = 0.0
        top_factors: list = []
        if self.model is not None:
            failure_probability = self.model.predict_proba(fv)
            self.stats["predictions"] += 1
            if self.explainer is not None:
                top_factors = self.explainer.explain(fv, top_k=5)["top_factors"]

        # 3) composite health score
        score, band, breakdown = health_score(matrix, baseline, anomaly.anomaly_score, failure_probability)

        session.add(
            HealthScore(
                machine_id=machine_id,
                score=score,
                band=band,
                anomaly_score=anomaly.anomaly_score,
                failure_probability=round(failure_probability, 4),
                detail={**breakdown, "zscores": anomaly.zscores},
            )
        )
        if self.model is not None:
            session.add(
                FailurePrediction(
                    machine_id=machine_id,
                    failure_probability=round(failure_probability, 4),
                    risk_band=risk_band(failure_probability),
                    horizon_ticks=self.horizon,
                    top_factors=top_factors,
                    model_version=self.model.version,
                )
            )

        # 4) downtime bookkeeping on simulated breakdown
        if payload.get("health") is not None and payload["health"] <= 0.10:
            self._open_or_extend_downtime(session, machine_id, failure_probability)

        # 5) alert rules
        alerts = self.alert_engine.evaluate(
            machine_id, tick, payload, baseline, anomaly, score, failure_probability
        )

        return {
            "machine_id": machine_id,
            "tick": tick,
            "anomaly": anomaly.is_anomaly,
            "anomaly_score": anomaly.anomaly_score,
            "failure_probability": round(failure_probability, 4),
            "health_score": score,
            "health_band": band,
            "alerts": [a.rule for a in alerts],
            "top_factors": top_factors,
        }

    def _open_or_extend_downtime(self, session: Session, machine_id: str, failure_probability: float) -> None:
        open_event = (
            session.query(DowntimeEvent)
            .filter_by(machine_id=machine_id, ended_at=None)
            .order_by(DowntimeEvent.started_at.desc())
            .first()
        )
        if open_event is None:
            session.add(
                DowntimeEvent(
                    machine_id=machine_id,
                    started_at=utcnow(),
                    cause="unplanned_failure",
                    predicted_before_failure=failure_probability >= settings.risk_alert_threshold,
                )
            )