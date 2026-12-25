"""SETTINGS: folders, params.yaml, the MLflow address and the Postgres connection. Every file uses this one."""
import logging
import os
from functools import lru_cache
from pathlib import Path

import psycopg
import yaml
from pgvector.psycopg import register_vector

ROOT = Path(__file__).resolve().parent.parent          # project folder
DATA = Path(os.getenv("DEFECT_DATA", ROOT / "data"))    # CSV, monthly results, exam reports
CSV = DATA / "complaints.csv"

# MLflow reads its settings from environment variables. setdefault: values given from outside win
for name, value in {
    "MLFLOW_TRACKING_URI": "http://localhost:5001",      # the server started by docker compose
    "MLFLOW_EXPERIMENT_NAME": "defect-llm",              # traces of the LLM calls go to this experiment
    "MLFLOW_HTTP_REQUEST_MAX_RETRIES": "2",              # do not wait long when the server is down
    "MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR": "false",
    "MLFLOW_DISABLE_TELEMETRY": "true",                  # no usage reports to the makers of MLflow
}.items():
    os.environ.setdefault(name, value)
logging.getLogger("mlflow").setLevel(logging.ERROR)      # only our own messages and real errors on the screen

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS complaints (
    id BIGINT PRIMARY KEY, received DATE NOT NULL, make TEXT, model TEXT, year INT, state TEXT,
    crash BOOLEAN, fire BOOLEAN, injured INT, teams TEXT[], text TEXT NOT NULL,
    embedding vector,                      -- for search by meaning, filled by rag.py
    words tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED      -- for search by words
);
CREATE INDEX IF NOT EXISTS complaints_words ON complaints USING gin (words);
CREATE TABLE IF NOT EXISTS predictions (   -- every answer of the API, to be checked later
    at TIMESTAMPTZ NOT NULL DEFAULT now(), text TEXT, team TEXT, confidence REAL, model TEXT
);
CREATE TABLE IF NOT EXISTS months (        -- monthly checks, Grafana draws this table
    month DATE PRIMARY KEY, n INT, accuracy REAL, psi REAL, model TEXT, reasons TEXT, action TEXT, new_words TEXT
);
"""


@lru_cache
def params() -> dict:
    """Reads params.yaml once and remembers it."""
    return yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))


def connect() -> psycopg.Connection:
    """Connects to Postgres. Creates the tables if they do not exist yet."""
    dsn = os.getenv("PG_DSN", "postgresql://defect:defect@localhost:5433/defect")
    conn = psycopg.connect(dsn, autocommit=True, connect_timeout=3)
    conn.execute(SCHEMA)
    register_vector(conn)
    return conn
