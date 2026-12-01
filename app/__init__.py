"""Industrial IoT Predictive Maintenance & Equipment Intelligence.

Flat, interview-friendly package. Each module has a single responsibility:

config      - settings (SQLite default, overridable to PostgreSQL via env)
db          - SQLAlchemy models, session, seeding
simulator   - simulated factory machines (digital twin) + MQTT publisher
analytics   - rolling windows, feature engineering, anomaly detection
ml          - failure-risk model training, health scoring, SHAP explanations
alerts      - maintenance alert rule engine
pipeline    - MQTT ingestion pipeline (anomaly -> prediction -> health -> alert)
api         - FastAPI REST API
demo        - one-command end-to-end demo (train -> simulate -> serve)
"""

__version__ = "1.0.0"