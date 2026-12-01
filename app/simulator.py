"""Simulated factory machines (digital twin) + MQTT telemetry publisher.

Each machine drifts from a healthy baseline as internal "health" decays.
Fault modes inject characteristic multi-sensor signatures so downstream
anomaly detection and the failure model have realistic structure:

- bearing_wear        : vibration RMS and acoustic emission creep upward
- overheating         : temperature and current draw rise, RPM sags
- rotor_imbalance     : spiky vibration with RPM fluctuation
- pressure_leak       : pressure decays while pump current compensates
- lubrication_starvation : friction heat + vibration, slow combined rise

Loopback mode lets the publisher feed the ingestion pipeline directly
without a broker (ideal for the interview demo / CI). Point MQTT_HOST at
a real Mosquitto/EMQX broker for production.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import paho.mqtt.client as mqtt

from .config import settings

SENSORS = ("temperature", "vibration", "rpm", "pressure", "current", "acoustic")

FAULT_MODES = (
    "bearing_wear",
    "overheating",
    "rotor_imbalance",
    "pressure_leak",
    "lubrication_starvation",
)


@dataclass(frozen=True)
class MachineSpec:
    """Healthy baseline operating point for a machine type."""

    machine_type: str
    temperature: float  # deg C
    vibration: float  # mm/s RMS (ISO 10816)
    rpm: float
    pressure: float  # bar
    current: float  # A
    acoustic: float  # dB


SPECS: dict[str, MachineSpec] = {
    "cnc_mill": MachineSpec("cnc_mill", 62.0, 2.4, 2400.0, 6.5, 18.0, 72.0),
    "conveyor": MachineSpec("conveyor", 48.0, 1.6, 1450.0, 0.0, 7.5, 66.0),
    "hydraulic_press": MachineSpec("hydraulic_press", 55.0, 3.1, 980.0, 210.0, 42.0, 78.0),
    "compressor": MachineSpec("compressor", 70.0, 2.8, 2950.0, 8.2, 30.0, 84.0),
    "robotic_arm": MachineSpec("robotic_arm", 45.0, 1.9, 1800.0, 5.5, 12.0, 62.0),
}


@dataclass
class SimulatedMachine:
    """One simulated machine generating a telemetry dict per tick."""

    machine_id: str
    machine_type: str
    rng: np.random.Generator
    health: float = 1.0  # 1.0 = healthy, 0.0 = failed
    degradation_rate: float = 0.004  # health loss per tick once faulting
    fault_mode: str | None = None
    ticks_in_fault: int = 0
    degraded: bool = False
    failed: bool = False
    _wobble_phase: float = field(default_factory=lambda: float(np.random.uniform(0, 2 * math.pi)))

    def start_fault(self, fault_mode: str, degradation_rate: float) -> None:
        self.fault_mode = fault_mode
        self.degradation_rate = degradation_rate
        self.degraded = True

    def tick(self) -> dict:
        """Advance one simulation step and return a telemetry payload dict."""
        spec = SPECS[self.machine_type]

        if self.degraded and not self.failed:
            self.health = max(0.0, self.health - self.degradation_rate)
            self.ticks_in_fault += 1
            if self.health <= 0.10:
                self.failed = True

        severity = 1.0 - self.health  # 0 = healthy .. ~0.9 = near failure
        t = self._wobble_phase
        self._wobble_phase += 0.35
        noise = lambda scale: float(self.rng.normal(0.0, scale))  # noqa: E731

        temperature = spec.temperature + 18.0 * severity * severity + noise(0.8)
        vibration = spec.vibration + 5.5 * severity + 1.8 * severity * math.sin(t * 3.1) + noise(0.12)
        rpm = spec.rpm * (1.0 - 0.06 * severity) + noise(spec.rpm * 0.004)
        pressure = spec.pressure * (1.0 - 0.35 * severity) + noise(spec.pressure * 0.01)
        current = spec.current * (1.0 + 0.28 * severity) + noise(spec.current * 0.015)
        acoustic = spec.acoustic + 10.0 * severity + noise(0.6)

        # Fault-mode specific signatures layered on generic degradation
        if self.fault_mode == "bearing_wear":
            vibration += 3.0 * severity + 0.8 * severity * math.sin(t * 9.0)
            acoustic += 6.0 * severity
        elif self.fault_mode == "overheating":
            temperature += 12.0 * severity
            current += spec.current * 0.15 * severity
            rpm -= spec.rpm * 0.04 * severity
        elif self.fault_mode == "rotor_imbalance":
            vibration += 2.5 * severity * (1.0 + math.sin(t * 5.0))
            rpm += spec.rpm * 0.02 * severity * math.sin(t * 4.0)
        elif self.fault_mode == "pressure_leak":
            pressure -= spec.pressure * 0.2 * severity
            current += spec.current * 0.2 * severity  # pump compensating
        elif self.fault_mode == "lubrication_starvation":
            temperature += 8.0 * severity
            vibration += 1.5 * severity
            acoustic += 4.0 * severity

        return {
            "machine_id": self.machine_id,
            "machine_type": self.machine_type,
            "temperature": round(float(temperature), 3),
            "vibration": round(float(vibration), 3),
            "rpm": round(float(rpm), 3),
            "pressure": round(float(pressure), 3),
            "current": round(float(current), 3),
            "acoustic": round(float(acoustic), 3),
        }


def create_default_fleet(rng: np.random.Generator | None = None) -> dict[str, SimulatedMachine]:
    """Create the default simulated fleet used in demos and training."""
    rng = rng or np.random.default_rng()
    machines: dict[str, SimulatedMachine] = {}
    for idx, machine_type in enumerate(SPECS, start=1):
        machine_id = f"{machine_type.split('_')[0].upper()[:3]}-{idx:02d}"
        machines[machine_id] = SimulatedMachine(
            machine_id=machine_id, machine_type=machine_type, rng=rng
        )
    return machines


def assign_fault_modes(
    machines: dict[str, SimulatedMachine],
    rng: np.random.Generator,
) -> None:
    """Start a random fault on every machine with a random degradation speed."""
    for machine in machines.values():
        fault = FAULT_MODES[int(rng.integers(len(FAULT_MODES)))]
        rate = float(rng.uniform(0.002, 0.012))
        machine.start_fault(fault, rate)
        head_start = int(rng.integers(0, 120))
        for _ in range(head_start):
            machine.tick()
    vibration: float  # mm/s RMS (ISO 10816)
    rpm: float
    pressure: float  # bar
    current: float  # A
    acoustic: float  # dB


SPECS: dict[str, MachineSpec] = {
    "cnc_mill": MachineSpec("cnc_mill", 62.0, 2.4, 2400.0, 6.5, 18.0, 72.0),
    "conveyor": MachineSpec("conveyor", 48.0, 1.6, 1450.0, 0.0, 7.5, 66.0),
    "hydraulic_press": MachineSpec("hydraulic_press", 55.0, 3.1, 980.0, 210.0, 42.0, 78.0),
    "compressor": MachineSpec("compressor", 70.0, 2.8, 2950.0, 8.2, 30.0, 84.0),
    "robotic_arm": MachineSpec("robotic_arm", 45.0, 1.9, 1800.0, 5.5, 12.0, 62.0),
}


# --------------------------------------------------------------------------- #
# MQTT publisher                                                              #
# --------------------------------------------------------------------------- #


class TelemetryPublisher:
    """Publishes JSON telemetry to ``{prefix}/{machine_id}/telemetry``.

    ``loopback=True`` bypasses the network: every published message is handed
    to the registered handler synchronously. Production uses a real MQTT
    broker via MQTT_HOST/MQTT_PORT.
    """

    def __init__(self, loopback: bool = False, client: mqtt.Client | None = None):
        self.loopback = loopback
        self._loopback_handler = None
        self._client: mqtt.Client | None = None
        self._lock = None
        import threading

        self._lock = threading.Lock()
        if not loopback:
            self._client = client or mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
            self._client.on_connect = self._on_connect
            self._client.on_disconnect = self._on_disconnect

    # -- loopback ---------------------------------------------------------
    def register_loopback_handler(self, handler) -> None:
        self._loopback_handler = handler

    # -- MQTT -------------------------------------------------------------
    def _on_connect(self, client, userdata, flags, reason_code, properties=None):
        import logging

        logging.getLogger(__name__).info("MQTT publisher connected (rc=%s)", reason_code)

    def _on_disconnect(self, client, userdata, flags, reason_code, properties=None):
        import logging

        logging.getLogger(__name__).warning("MQTT publisher disconnected (rc=%s)", reason_code)

    def connect(self) -> None:
        if self.loopback:
            return
        self._client.connect(settings.mqtt_host, settings.mqtt_port, keepalive=settings.mqtt_keepalive)
        self._client.loop_start()

    def disconnect(self) -> None:
        if self._client is not None:
            self._client.loop_stop()
            self._client.disconnect()

    # -- publish ----------------------------------------------------------
    def publish(self, machine_id: str, payload: dict) -> None:
        from datetime import datetime, timezone

        import json

        payload = {**payload, "ts": datetime.now(timezone.utc).isoformat()}
        data = json.dumps(payload).encode()
        if self.loopback:
            if self._loopback_handler is not None:
                self._loopback_handler(f"{settings.mqtt_topic_prefix}/{machine_id}/telemetry", data)
            return
        with self._lock:
            self._client.publish(
                f"{settings.mqtt_topic_prefix}/{machine_id}/telemetry", data, qos=1
            )


def publish_tick_loopback(publisher: TelemetryPublisher, payload: dict) -> None:
    """Convenience for single-message loopback publishing."""
    publisher.publish(payload["machine_id"], payload)