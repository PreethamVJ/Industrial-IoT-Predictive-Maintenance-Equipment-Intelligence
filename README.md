# Industrial IoT Predictive Maintenance & Equipment Intelligence

> Event-driven monitoring pipeline for real-time sensor telemetry, with explainable
> failure-risk prediction, machine health scoring, maintenance alerts and downtime
> analytics. Built for quick, navigable interview demos.

## What it does (maps to the project brief)

| Brief point | How this repo covers it |
|-------------|-------------------------|
| **MQTT ingestion of real-time sensor telemetry** | `app/simulator.py` publishes JSON telemetry per machine; `app/pipeline.py` consumes `factory/+/telemetry` (loopback by default, real broker via `MQTT_HOST`). |
| **Predictive failure detection + explainable risk** | `app/ml.py` trains a GradientBoosting failure-risk model; `FailureExplainer` returns SHAP (or zero-imputation fallback) top factors per prediction. |
| **Machine health scoring** | `app/analytics.py` `health_score()` -> 0..100 score + band (HEALTHY/WATCH/DEGRADED/CRITICAL). |
| **Downtime analytics** | `DowntimeEvent` model records unplanned failures + whether they were predicted before failure. |
| **Automated maintenance alerts** | `app/alerts.py` rule engine (sensor breach, persistent anomaly, high failure risk, critical health) with cooldown dedup. |
| **Historical performance tracking** | PostgreSQL-backed tables (`telemetry_readings`, `health_scores`, `alerts`, `downtime_events`) queryable by Grafana. |
| **FastAPI + PostgreSQL + Grafana** | `app/api.py` REST API; `docker-compose.yml` spins up Postgres + Grafana + Mosquitto. |

## Stack

Python · FastAPI · MQTT (paho-mqtt) · PostgreSQL · SQLAlchemy · scikit-learn · SHAP · Grafana

## Repo layout (flat & navigable)

```
app/
  __init__.py      - package marker
  config.py        - settings (SQLite default; Postgres via DATABASE_URL)
  db.py            - SQLAlchemy models, engine, session, fleet seeding
  simulator.py     - simulated factory machines (digital twin) + MQTT publisher
  analytics.py     - rolling windows, features, anomaly detection, health score
  ml.py            - failure-risk model training + SHAP explainer
  alerts.py        - maintenance alert rule engine
  pipeline.py      - MQTT ingestion: anomaly -> prediction -> health -> alert
  api.py           - FastAPI REST API
  demo.py          - one-command end-to-end demo
docker-compose.yml - Postgres + Grafana + Mosquitto
.env.example       - environment configuration
requirements.txt   - Python dependencies
README.md          - this file
```

## Quick start (interview demo — no Docker needed)

```bash
# 1. create & activate a venv
python -m venv .venv
.\.venv\Scripts\activate        # Windows PowerShell
# source .venv/bin/activate     # Mac/Linux

# 2. install dependencies
pip install -r requirements.txt

# 3. copy env (SQLite default = runs instantly)
copy .env.example .env          # Windows
# cp .env.example .env          # Mac/Linux

# 4. run the end-to-end demo (trains model, simulates machines, starts API)
python -m app.demo
```

The demo trains the model, streams 150 ticks of simulated telemetry across 5 machines
through the MQTT pipeline, and starts the API on `http://localhost:8000`.

Open the interactive docs: **http://localhost:8000/docs**

### Example curls (in another terminal)

```bash
curl http://localhost:8000/healthz
curl http://localhost:8000/api/machines
curl http://localhost:8000/api/machines/CNC-01/risk
curl http://localhost:8000/api/machines/CNC-01/health
curl http://localhost:8000/api/machines/CNC-01/alerts
curl http://localhost:8000/api/machines/CNC-01/downtime
```

### Sample `GET /api/machines/CNC-01/risk` response

```json
{
  "machine_id": "CNC-01",
  "failure_probability": 0.83,
  "risk_band": "HIGH",
  "horizon_ticks": 15,
  "top_factors": [
    {"feature": "vibration_mean", "impact": 0.21, "direction": "increases_risk"},
    {"feature": "temperature_last_dev", "impact": 0.14, "direction": "increases_risk"},
    {"feature": "acoustic_max", "impact": 0.09, "direction": "increases_risk"}
  ],
  "model_version": "gb-failure-risk-1.0.0"
}
```

### Sample `GET /api/machines/CNC-01/health` response

```json
{
  "machine_id": "CNC-01",
  "current": {"score": 42.0, "band": "DEGRADED", "anomaly_score": 0.61, ...},
  "history": [{"ts": "...", "score": 55.0, "band": "WATCH", "anomaly_score": 0.31}, ...]
}
```

## Run with PostgreSQL + Grafana (production mode)

```bash
# 1. point DATABASE_URL at Postgres (uncomment the Postgres line in .env)
# DATABASE_URL=postgresql+psycopg2://iiot:iiot@localhost:5432/iiotpm

# 2. start the infra stack
docker compose up -d

# 3. run the demo (it will write to Postgres)
python -m app.demo

# 4. open Grafana: http://localhost:3000  (admin / admin)
#    Add Postgres as a data source and build dashboards over:
#    telemetry_readings, health_scores, alerts, downtime_events
```

## Testing

```bash
pytest
```

## Key design choices (interview talking points)

- **Zero-infra demo**: defaults to SQLite + loopback MQTT so it runs with a single
  `python -m app.demo` command — no Docker, broker, or database server required.
- **Production-ready**: switch `DATABASE_URL` to PostgreSQL and `MQTT_HOST` to a real
  broker (Mosquitto/EMQX) for production; same code path.
- **Graceful degradation**: SHAP explains predictions when available; a zero-imputation
  fallback is used if SHAP can't load, so the platform never breaks.
- **Explainable by design**: every failure-risk prediction returns `top_factors`
  (feature, impact, direction) so a maintenance engineer can act on it.
- **Alert cooldown**: per-(machine, rule) cooldown prevents alert storms while still
  escalating persistent conditions.
