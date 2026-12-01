"""Maintenance alert rule engine with severity mapping and cooldown dedup.

Evaluates rules per machine tick and writes alerts through a sink callable
(used by the ingestion pipeline to persist alerts to the database).
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable

from .db import Alert

AlertSink = Callable[[Alert], None]

# Hard sensor limits (typical thermal / ISO 10816 vibration zones)
SENSOR_LIMITS = {
    "temperature": 85.0,  # deg C
    "vibration": 7.1,  # mm/s RMS
    "pressure_dev_pct": 40.0,  # % deviation from baseline
}


class AlertEngine:
    """Evaluates rules per machine tick, writing alerts via a sink callable.

    A per-(machine, rule) cooldown window prevents alert storms while still
    escalating if a condition persists.
    """

    def __init__(
        self,
        sink: AlertSink,
        cooldown_ticks: int = 10,
        risk_threshold: float = 0.70,
    ):
        self.sink = sink
        self.cooldown_ticks = cooldown_ticks
        self.risk_threshold = risk_threshold
        self._last_fired: dict[tuple[str, str], int] = {}
        self._anomaly_streaks: dict[str, deque] = {}

    # -- helpers ----------------------------------------------------------
    def _cooldown_ok(self, machine_id: str, rule: str, tick: int) -> bool:
        key = (machine_id, rule)
        last = self._last_fired.get(key, -10**9)
        if tick - last >= self.cooldown_ticks:
            self._last_fired[key] = tick
            return True
        return False

    def _fire(self, machine_id: str, rule: str, severity: str, message: str, detail: dict) -> Alert:
        alert = Alert(
            machine_id=machine_id,
            rule=rule,
            severity=severity,
            message=message,
            detail=detail,
        )
        self.sink(alert)
        return alert

    # -- rules ------------------------------------------------------------
    def evaluate(
        self,
        machine_id: str,
        tick: int,
        payload: dict,
        baseline: dict[str, float],
        anomaly_result,
        health: float,
        failure_probability: float,
    ) -> list[Alert]:
        fired: list[Alert] = []

        # Rule 1: hard sensor threshold breach
        for sensor, limit in SENSOR_LIMITS.items():
            if sensor == "pressure_dev_pct" or sensor not in payload:
                continue
            if payload[sensor] > limit:
                if self._cooldown_ok(machine_id, f"sensor_{sensor}", tick):
                    fired.append(
                        self._fire(
                            machine_id,
                            f"sensor_{sensor}",
                            "CRITICAL" if payload[sensor] > limit * 1.15 else "WARNING",
                            f"{sensor} at {payload[sensor]} exceeds limit {limit}",
                            {"sensor": sensor, "value": payload[sensor], "limit": limit},
                        )
                    )

        # Rule 2: persistent anomaly (>= 3 consecutive anomalous ticks)
        streak = self._anomaly_streaks.setdefault(machine_id, deque(maxlen=5))
        streak.append(bool(anomaly_result.is_anomaly))
        if len(streak) >= 3 and all(list(streak)[-3:]):
            if self._cooldown_ok(machine_id, "persistent_anomaly", tick):
                fired.append(
                    self._fire(
                        machine_id,
                        "persistent_anomaly",
                        "WARNING",
                        "Anomalous telemetry for 3 consecutive ticks",
                        {"top_offenders": anomaly_result.top_offenders},
                    )
                )

        # Rule 3: ML failure risk above threshold
        if failure_probability >= self.risk_threshold:
            if self._cooldown_ok(machine_id, "high_failure_risk", tick):
                fired.append(
                    self._fire(
                        machine_id,
                        "high_failure_risk",
                        "CRITICAL",
                        f"Failure probability {failure_probability:.0%} exceeds threshold",
                        {"failure_probability": round(failure_probability, 4)},
                    )
                )

        # Rule 4: composite health in CRITICAL band
        if health < 40.0:
            if self._cooldown_ok(machine_id, "health_critical", tick):
                fired.append(
                    self._fire(
                        machine_id,
                        "health_critical",
                        "CRITICAL",
                        f"Machine health score critically low ({health:.0f}/100)",
                        {"health_score": health},
                    )
                )

        return fired