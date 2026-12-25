"""SOZLAMALAR: papkalar, params.yaml, MLflow manzili va Postgres'ga ulanish. Hamma fayl shu yerdan foydalanadi."""
import logging
import os
from functools import lru_cache
from pathlib import Path

import psycopg
import yaml
from pgvector.psycopg import register_vector

ROOT = Path(__file__).resolve().parent.parent          # loyiha papkasi
DATA = Path(os.getenv("DEFECT_DATA", ROOT / "data"))    # CSV, MLflow bazasi va hisobotlar
CSV = DATA / "complaints.csv"

# MLflow o'z sozlamalarini muhit o'zgaruvchilaridan oladi. setdefault: tashqarida berilgan bo'lsa, unga tegmaymiz
for name, value in {
    "MLFLOW_TRACKING_URI": "http://localhost:5001",      # docker compose ko'targan server
    "MLFLOW_EXPERIMENT_NAME": "defect-llm",              # LLM bilan suhbat izlari shu bo'limga tushadi
    "MLFLOW_HTTP_REQUEST_MAX_RETRIES": "2",              # server o'chiq bo'lsa, uzoq kutib o'tirmaymiz
    "MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR": "false",
    "MLFLOW_DISABLE_TELEMETRY": "true",                  # MLflow ishlab chiqaruvchisiga hisobot yubormasin
}.items():
    os.environ.setdefault(name, value)
logging.getLogger("mlflow").setLevel(logging.ERROR)      # ekranda faqat bizning xabarlar va xatolar qolsin

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS complaints (
    id BIGINT PRIMARY KEY, received DATE NOT NULL, make TEXT, model TEXT, year INT, state TEXT,
    crash BOOLEAN, fire BOOLEAN, injured INT, teams TEXT[], text TEXT NOT NULL,
    embedding vector,                      -- ma'no bo'yicha qidirish uchun, uni rag.py to'ldiradi
    words tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED      -- so'z bo'yicha qidirish uchun
);
CREATE INDEX IF NOT EXISTS complaints_words ON complaints USING gin (words);
CREATE TABLE IF NOT EXISTS predictions (   -- API bergan har bir javob: keyin tekshirish uchun
    at TIMESTAMPTZ NOT NULL DEFAULT now(), text TEXT, team TEXT, confidence REAL, model TEXT
);
CREATE TABLE IF NOT EXISTS months (        -- oylik nazorat natijalari: Grafana shu jadvalni chizadi
    month DATE PRIMARY KEY, n INT, accuracy REAL, psi REAL, model TEXT, reasons TEXT, action TEXT, new_words TEXT
);
"""


@lru_cache
def params() -> dict:
    """params.yaml ni bir marta o'qiydi va eslab qoladi."""
    return yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))


def connect() -> psycopg.Connection:
    """Postgres'ga ulanadi. Jadvallar yo'q bo'lsa, o'zi yaratadi."""
    dsn = os.getenv("PG_DSN", "postgresql://defect:defect@localhost:5433/defect")
    conn = psycopg.connect(dsn, autocommit=True, connect_timeout=3)
    conn.execute(SCHEMA)
    register_vector(conn)
    return conn
