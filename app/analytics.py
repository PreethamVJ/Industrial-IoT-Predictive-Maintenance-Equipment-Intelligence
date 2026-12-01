"""Analytics: rolling windows, feature engineering, anomaly detection, health scoring.

Combines per-sensor statistical checks with a multivariate IsolationForest for
anomaly detection, and a composite 0..100 health score used by the API.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import IsolationForest

from .simulator import SENSORS

STATS = ("mean", "std", "min", "max", "range", "slope", "last_dev")

FEATURE_NAMES: tuple[str, ...] = tuple(f"{s}_{st}" for s in SENSORS for st in STATS)

HEALTH_BANDS = ((80.0, "HEALTHY"), (60.0, "WATCH"), (40.0, "DEGRADED"), (0.0, "CRITICAL"))

# Sensors have different criticality for machine health
WEIGHTS = {
    "temperature": 1.2,
    "vibration": 1.4,
    "rpm": 0.8,
    "pressure": 1.1,
    "current": 1.0,
    "acoustic": 0.9,
}


@dataclass
class SensorWindow:
    """Bounded rolling buffer of raw telemetry rows for one machine."""

    max_len: int = 60
    buffers: dict[str, deque] = field(default_factory=lambda: {s: deque(maxlen=60) for s in SENSORS})

    def push(self, payload: dict) -> None:
        for s in SENSORS:
            self.buffers[s].append(float(payload[s]))

    def __len__(self) -> int:
        return len(self.buffers[SENSORS[0]])

    def matrix(self) -> np.ndarray:
        """Return shape (n_ticks, n_sensors) oldest-first."""
        return np.column_stack([np.asarray(self.buffers[s], dtype=float) for s in SENSORS])


def _slope(values: np.ndarray) -> float:
    """Normalised per-tick slope from an OLS fit over the window."""
    n = values.size
    if n < 3:
        return 0.0
    x = np.arange(n, dtype=float)
    denom = n * np.sum(x * x) - x.sum() ** 2
    if denom == 0:
        return 0.0
    slope = (n * np.sum(x * values) - x.sum() * values.sum()) / denom
    scale = max(float(np.mean(np.abs(values))), 1e-6)
    return float(slope / scale)


def build_feature_vector(window: SensorWindow, baseline: dict[str, float]) -> np.ndarray:
    """Compute the full feature vector for the current window.

    ``baseline`` maps sensor name -> healthy reference value; ``last_dev``
    captures how far the most recent reading sits from that reference.
    """
    mat = window.matrix()
    feats: list[float] = []
    for col, sensor in zip(mat.T, SENSORS):
        if col.size == 0:
            feats.extend([0.0] * len(STATS))
            continue
        base = max(abs(baseline.get(sensor, col.mean())), 1e-6)
        feats.extend(
            [
                float(col.mean()),
                float(col.std()) if col.size > 1 else 0.0,
                float(col.min()),
                float(col.max()),
                float(col.max() - col.min()),
                _slope(col),
                float((col[-1] - base) / base),
            ]
        )
    return np.asarray(feats, dtype=float)


def build_window_frame(window: SensorWindow) -> dict:
    """Compact JSON-friendly summary of the window for API responses."""
    mat = window.matrix()
    out: dict = {"ticks": int(mat.shape[0])}
    for j, sensor in enumerate(SENSORS):
        col = mat[:, j]
        out[sensor] = {
            "mean": round(float(col.mean()), 3),
            "std": round(float(col.std()), 3) if col.size > 1 else 0.0,
            "min": round(float(col.min()), 3),
            "max": round(float(col.max()), 3),
        }
    return out


@dataclass
class SensorBaseline:
    """Healthy reference statistics per sensor (mean/std)."""

    means: dict[str, float] = field(default_factory=dict)
    stds: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_samples(cls, rows: list[dict]) -> "SensorBaseline":
        arr = np.asarray([[float(r[s]) for s in SENSORS] for r in rows], dtype=float)
        return cls(
            means={s: float(arr[:, i].mean()) for i, s in enumerate(SENSORS)},
            stds={s: max(float(arr[:, i].std()), 1e-6) for i, s in enumerate(SENSORS)},
        )


@dataclass
class AnomalyResult:
    is_anomaly: bool
    anomaly_score: float  # 0..1, higher = more anomalous
    zscores: dict[str, float]  # per-sensor signed z-scores
    top_offenders: list[tuple[str, float]]  # (sensor, |z|) sorted desc


class StatisticalAnomalyDetector:
    """Two-layer detector.

    Layer 1 — per-sensor z-scores against the healthy baseline; the max
    absolute z drives a simple threshold rule that is easy to explain.

    Layer 2 — IsolationForest trained on healthy operating data captures
    multi-sensor combinations that are individually plausible but jointly
    abnormal.
    """

    def __init__(
        self,
        baseline: SensorBaseline,
        z_threshold: float = 3.0,
        contamination: float = 0.02,
        random_state: int = 42,
        iso_forest: IsolationForest | None = None,
    ):
        self.baseline = baseline
        self.z_threshold = z_threshold
        self.iso = iso_forest or IsolationForest(
            n_estimators=100,
            contamination=contamination,
            random_state=random_state,
        )

    def fit_healthy(self, rows: list[dict]) -> None:
        """Fit the IsolationForest on known-healthy telemetry rows."""
        if len(rows) >= 20:
            x = np.asarray([[float(r[s]) for s in SENSORS] for r in rows], dtype=float)
            self.iso.fit(x)

    def detect(self, window_matrix: np.ndarray) -> AnomalyResult:
        """Score the most recent tick given its recent window (oldest-first)."""
        latest = window_matrix[-1]
        zscores: dict[str, float] = {}
        for i, sensor in enumerate(SENSORS):
            mu = self.baseline.means.get(sensor, latest[i])
            sd = self.baseline.stds.get(sensor, 1e-6)
            zscores[sensor] = round(float((latest[i] - mu) / max(sd, 1e-6)), 3)

        max_abs_z = max(abs(z) for z in zscores.values())
        x = latest.reshape(1, -1)
        decision = float(self.iso.decision_function(x)[0])
        iso_score = float(np.clip(0.5 - decision, 0.0, 1.0))
        z_score = float(np.clip(max_abs_z / 6.0, 0.0, 1.0))
        anomaly_score = round(max(z_score, iso_score), 4)

        offenders = sorted(zscores.items(), key=lambda kv: abs(kv[1]), reverse=True)[:3]
        return AnomalyResult(
            is_anomaly=bool(max_abs_z >= self.z_threshold or iso_score > 0.75),
            anomaly_score=anomaly_score,
            zscores=zscores,
            top_offenders=offenders,
        )

    def to_dict(self) -> dict:
        return {
            "means": self.baseline.means,
            "stds": self.baseline.stds,
            "z_threshold": self.z_threshold,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "StatisticalAnomalyDetector":
        baseline = SensorBaseline(means=d["means"], stds=d["stds"])
        return cls(baseline=baseline, z_threshold=d.get("z_threshold", 3.0))


def risk_band(probability: float) -> str:
    if probability >= 0.85:
        return "CRITICAL"
    if probability >= 0.60:
        return "HIGH"
    if probability >= 0.30:
        return "MEDIUM"
    return "LOW"


def band_for_score(score: float) -> str:
    for threshold, name in HEALTH_BANDS:
        if score >= threshold:
            return name
    return "CRITICAL"


def health_score(
    window_matrix: np.ndarray,
    baseline: dict[str, float],
    anomaly_score: float,
    failure_probability: float,
) -> tuple[float, str, dict]:
    """Composite 0..100 machine health score.

    - 40 pts: normalised sensor deviation from healthy baseline
    - 30 pts: anomaly score penalty (statistical + isolation forest)
    - 30 pts: ML failure probability penalty

    Returns (score, band, breakdown).
    """
    latest = window_matrix[-1]
    dev_penalties = []
    detail_dev = {}
    for i, sensor in enumerate(SENSORS):
        base = max(abs(baseline.get(sensor, latest[i])), 1e-6)
        rel_dev = abs(latest[i] - base) / base
        penalty = min(rel_dev / 0.5, 1.0) * WEIGHTS[sensor]
        dev_penalties.append(penalty)
        detail_dev[sensor] = round(rel_dev, 4)

    total_weight = sum(WEIGHTS.values())
    deviation_component = sum(dev_penalties) / total_weight  # 0..1

    breakdown = {
        "deviation_penalty": round(deviation_component * 40, 2),
        "anomaly_penalty": round(anomaly_score * 30, 2),
        "risk_penalty": round(failure_probability * 30, 2),
        "relative_deviations": detail_dev,
    }
    score = max(0.0, 100.0 - deviation_component * 40 - anomaly_score * 30 - failure_probability * 30)
    score = round(float(score), 1)
    return score, band_for_score(score), breakdown