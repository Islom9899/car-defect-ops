"""Testlar uchun kichkina dunyo: vaqtinchalik papka, 9 jamoaning sun'iy shikoyatlari va soxta LLM server."""
import json
import os
import re
import tempfile
import zlib

TMP = tempfile.mkdtemp(prefix="defect-test-")                           # haqiqiy data/ papkaga tegmaymiz
os.environ["DEFECT_DATA"] = TMP
os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{TMP}/mlflow.db"        # server o'rnida bitta fayl
os.environ["PG_DSN"] = os.getenv("TEST_PG_DSN", "postgresql://defect:defect@localhost:5433/defect_test")
os.environ["DEFECT_OPEN"] = "1"

import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import psycopg  # noqa: E402
import pytest  # noqa: E402
from mlflow import MlflowClient  # noqa: E402
from mlflow.exceptions import MlflowException  # noqa: E402

from defect import llm, registry, train  # noqa: E402
from defect.config import CSV, connect  # noqa: E402
from defect.data import TEAMS, to_postgres  # noqa: E402

SAYS = {
    "engine": "the engine knocked, burned oil and then seized",
    "fuel": "there was a strong gasoline smell from the tank",
    "electrical": "the instrument cluster went black and the battery died",
    "powertrain": "the transmission slipped and jerked in gear",
    "brakes": "the brake pedal went to the floor",
    "chassis": "the steering wheel locked and the suspension made noise",
    "restraint": "the airbag light came on and the seat belt unlatched",
    "body": "the sunroof exploded and the paint peeled",
    "adas": "the emergency collision warning activated without a reason",
}


def world() -> pd.DataFrame:
    """Har oyda har jamoaga 12 tadan shikoyat. 2023-02 dan boshlab yangi nuqson chiqadi: ICCU."""
    rows, number = [], 1000
    for month in pd.period_range("2022-08", "2023-03", freq="M").astype(str):
        for team in TEAMS:
            for i in range(12):
                number += 1
                make, model = ("KIA", "SOUL") if i % 2 else ("HYUNDAI", "KONA")
                text = (f"While driving at {30 + i} MPH {SAYS[team]}. The failure mileage was {number}. "
                        f"Case {i} of {month}")
                rows.append([number, f"{month}-{i + 1:02d}", make, model, 2020, "TX", "phone", i == 0, i == 1, 0,
                             number, 30 + i, team, text])
        if month >= "2023-02":
            for i in range(60):
                number += 1
                text = f"The ICCU failed with a loud pop and the car lost power, case number {i} in my town"
                rows.append([number, f"{month}-15", "HYUNDAI", "IONIQ 5", 2022, "CA", "web", False, False, 0,
                             0, 0, "electrical", text])
    return pd.DataFrame(rows, columns=["id", "received", "make", "model", "year", "state", "source", "crash",
                                       "fire", "injured", "miles", "speed", "teams", "text"])


@pytest.fixture(scope="session", autouse=True)
def fresh_world() -> bool:
    """Har ishga tushirishda toza boshlaymiz. Qaytaradi: Postgres yoqilganmi?"""
    world().to_csv(CSV, index=False)
    for name in ("defect-train", "defect-llm", "defect-llm-exams"):
        mlflow.create_experiment(name, artifact_location=f"file://{TMP}/mlruns")
    try:
        with connect() as conn:
            conn.execute("DROP TABLE complaints, predictions, months")
        return True
    except psycopg.OperationalError:
        if os.getenv("CI"):
            raise                                                       # CI'da baza bo'lishi shart
        return False


@pytest.fixture(scope="module")
def champion():
    """Har test fayli toza javon va bitta birinchi model bilan boshlanadi. Qaytaradi: uning versiya raqami."""
    try:
        MlflowClient().delete_registered_model(registry.NAME)
    except MlflowException:
        pass                                                            # javon hali yo'q edi
    version, accuracy = train.train("2022-12")
    registry.gate(version, accuracy, None, "birinchi model")
    return version


class FakeServer:
    """LLM server o'rnida: so'rovlarni eslab qoladi, tayyor javoblarni navbati bilan qaytaradi."""

    def __init__(self):
        self.asked, self.answers = [], []

    def post(self, url: str, body: dict) -> dict:
        if url.endswith("/embeddings"):                                 # so'zlardan yasalgan oddiy vektor
            vectors = np.zeros((len(body["input"]), 256))
            for i, text in enumerate(body["input"]):
                for word in re.findall(r"[a-z]{3,}", text.lower()):
                    vectors[i, zlib.crc32(word.encode()) % 256] += 1
            return {"data": [{"index": i, "embedding": v.tolist()} for i, v in enumerate(vectors)]}
        self.asked.append(body)
        answer = self.answers.pop(0)
        answer = answer(body) if callable(answer) else answer
        message = answer if isinstance(answer, dict) and "tool_calls" in answer else {
            "content": answer if isinstance(answer, str) else json.dumps(answer)}
        return {"choices": [{"message": message}], "usage": {"prompt_tokens": 100, "completion_tokens": 20}}


@pytest.fixture
def server(monkeypatch):
    fake = FakeServer()
    monkeypatch.setattr(llm, "post", fake.post)
    return fake


@pytest.fixture(scope="session")
def database(fresh_world):
    """Haqiqiy Postgres (test bazasi). Yoqilmagan bo'lsa, bazali testlar o'tkazib yuboriladi."""
    if not fresh_world:
        pytest.skip("Postgres yoqilmagan: make up")
    to_postgres()


@pytest.fixture
def db(database):
    with connect() as conn:
        yield conn
