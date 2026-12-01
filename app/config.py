"""Configuration via pydantic-settings.

Default to SQLite + localhost so the interview demo runs with zero infra.
Override DATABASE_URL=postgresql+psycopg2://... to use PostgreSQL + Grafana.
Set MQTT_HOST to a real broker (e.g. Mosquitto) for production MQTT.
"""
from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- MQTT ---
    mqtt_host: str = "localhost"
    mqtt_port: int = 1883
    mqtt_topic_prefix: str = "factory"
    mqtt_keepalive: int = 60

    # --- Database (SQLite fallback for local/dev; Postgres via env) ---
    database_url: str = "sqlite:///./data/iiot.db"

    # --- API ---
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # --- ML ---
    model_path: str = "models/failure_model.joblib"
    feature_path: str = "models/feature_meta.json"
    failure_horizon_ticks: int = 15

    # --- Windowing / Alerting ---
    window_size: int = 60
    min_window: int = 15
    alert_cooldown_ticks: int = 10
    risk_alert_threshold: float = 0.70

    @property
    def telemetry_topic(self) -> str:
        return f"{self.mqtt_topic_prefix}/+/telemetry"

    @property
    def alert_topic(self) -> str:
        return f"{self.mqtt_topic_prefix}/alerts"


settings = Settings()