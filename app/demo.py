"""End-to-end interview demo.

One command trains the failure-risk model, seeds the simulated fleet, streams
telemetry through the MQTT ingestion pipeline (loopback = no broker needed),
and starts the FastAPI API so you can curl the endpoints.

Run:
    python -m app.demo

Then open http://localhost:8000/docs  or curl:
    curl http://localhost:8000/healthz
    curl http://localhost:8000/api/machines
    curl http://localhost:8000/api/machines/CNC-01/risk
"""
from __future__ import annotations

import json
import os
import time
import threading
from pathlib import Path

import joblib
import numpy as np
import uvicorn

from .analytics import SensorBaseline, StatisticalAnomalyDetector
from .config import settings
from .db import get_session, init_db, seed_machines
from .ml import FailureExplainer, FailureRiskModel, make_dataset, train_model
from .pipeline import TelemetryIngestor
from .simulator import (
    SENSORS,
    SPECS,
    TelemetryPublisher,
    assign_fault_modes,
    create_default_fleet,
    publish_tick_loopback,
)


def _train_or_load_model():
    """Train (or load) a failure-risk model plus a SHAP explainer."""
    model_path = Path(settings.model_path)
    meta_path = Path(settings.feature_path)

    if model_path.exists() and meta_path.exists():
        clf = joblib.load(model_path)
        meta = json.loads(meta_path.read_text())
        model = FailureRiskModel(clf, meta["feature_names"])
        samples = meta.get("healthy_baseline_samples", [])
        background = (
            np.asarray([[r[s] for s in SENSORS] for r in samples], dtype=float)
            if samples
            else None
        )
        explainer = (
            FailureExplainer(clf, meta["feature_names"], background)
            if background is not None and len(background)
            else None
        )
        return model, explainer, meta

    model, metrics = train_model()
    _, _, healthy_rows = make_dataset()
    background = np.asarray([[r[s] for s in SENSORS] for r in healthy_rows], dtype=float)
    explainer = FailureExplainer(model.clf, model.feature_names, background)
    print(f"[demo] trained model: {metrics}")
    meta = {"healthy_baseline_samples": healthy_rows}
    return model, explainer, meta


def _build_detector(healthy_rows):
    baseline = SensorBaseline.from_samples(healthy_rows)
    detector = StatisticalAnomalyDetector(baseline=baseline)
    if len(healthy_rows) >= 20:
        detector.fit_healthy(healthy_rows)
    return detector


def _run_simulation(ingestor: TelemetryIngestor, publisher: TelemetryPublisher, n_ticks: int = 150):
    """Push n_ticks of simulated telemetry per machine through the pipeline."""
    rng = np.random.default_rng(11)
    fleet = create_default_fleet(rng)
    assign_fault_modes(fleet, rng)

    print(f"[demo] streaming {n_ticks} ticks across {len(fleet)} machines ...")
    for tick in range(n_ticks):
        for machine in fleet.values():
            payload = machine.tick()
            publish_tick_loopback(publisher, payload)
            ingestor.handle_message(
                f"{settings.mqtt_topic_prefix}/{machine.machine_id}/telemetry",
                json.dumps(payload).encode(),
            )
        if tick % 30 == 0:
            print(
                f"[demo] tick {tick}/{n_ticks}  "
                f"processed={ingestor.stats['processed']} "
                f"alerts={ingestor.stats['alerts']} "
                f"predictions={ingestor.stats['predictions']}"
            )
        time.sleep(0.02)
    print("[demo] simulation complete")


def main():
    # 0) prepare database
    Path("data").mkdir(parents=True, exist_ok=True)
    init_db()
    session_factory = get_session()
    session = session_factory()
    seed_machines(session)
    session.close()

    # 1) train / load model + explainer
    model, explainer, meta = _train_or_load_model()

    # 2) healthy rows for anomaly detector + per-machine-type baselines
    healthy_rows = meta.get("healthy_baseline_samples", [])
    detector = _build_detector(healthy_rows)
    baselines = {
        mtype: {s: getattr(spec, s) for s in SENSORS} for mtype, spec in SPECS.items()
    }

    # 3) wire up ingestion pipeline (loopback MQTT, no broker needed)
    ingestor = TelemetryIngestor(
        session_factory=session_factory,
        model=model,
        explainer=explainer,
        detector=detector,
        baselines=baselines,
        horizon=settings.failure_horizon_ticks,
        window_size=settings.window_size,
        min_window=settings.min_window,
    )
    publisher = TelemetryPublisher(loopback=True)
    publisher.register_loopback_handler(ingestor.handle_message)

    # 4) run simulation in a background thread
    sim_thread = threading.Thread(target=_run_simulation, args=(ingestor, publisher), daemon=True)
    sim_thread.start()

    # 5) start the API (blocks main thread)
    print(f"[demo] starting API on http://{settings.api_host}:{settings.api_port}")
    print("[demo] endpoints: GET /healthz | /api/machines | /api/machines/{id}/risk | /api/machines/{id}/health")
    uvicorn.run(app="app.api:app", host=settings.api_host, port=settings.api_port, log_level="warning")


if __name__ == "__main__":
    main()