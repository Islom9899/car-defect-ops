"""API: kalit, limit, bashorat va nosozlikda o'zini tutishi."""
import mlflow
import pytest
from fastapi.testclient import TestClient
from mlflow import MlflowClient

from defect import llm, registry, serve, train


@pytest.fixture(scope="module")
def api(champion):
    with TestClient(serve.app) as client:
        yield client


@pytest.fixture(autouse=True)
def fresh_limits():
    serve.visits.clear()


TEXT = {"text": "The brake pedal went to the floor at 45 MPH"}


def test_predict_returns_team_and_version(api):
    got = api.post("/predict", json=TEXT).json()
    assert got["team"] == "brakes" and got["model"].startswith("v") and len(got["top3"]) == 3


def test_health_and_metrics(api):
    assert api.get("/health").json()["status"] == "ok"
    api.post("/predict", json=TEXT)
    page = api.get("/metrics").text
    assert 'defect_requests_total{path="/predict",status="200"}' in page and "defect_model_version" in page


def test_server_without_a_model_is_not_ready(api, monkeypatch):
    monkeypatch.setitem(serve.serving, "model", None)
    assert api.get("/health").status_code == 503                        # Kubernetes unga so'rov yubormaydi
    assert api.post("/predict", json=TEXT).status_code == 503


def test_key_is_required_unless_laptop_mode(api, monkeypatch):
    monkeypatch.setenv("DEFECT_API_KEYS", "maxfiy-kalit")
    assert api.post("/predict", json=TEXT).status_code == 401
    assert api.post("/predict", json=TEXT, headers={"X-API-Key": "maxfiy-kalit"}).status_code == 200
    monkeypatch.delenv("DEFECT_API_KEYS")
    monkeypatch.delenv("DEFECT_OPEN")
    assert api.post("/predict", json=TEXT).status_code == 401           # kalit sozlanmagan server ochiq qolmaydi


def test_llm_requests_are_limited(api, monkeypatch, server):
    monkeypatch.setitem(serve.params()["api"]["per_minute"], "llm", 2)
    server.answers = [{"team": "brakes", "crash": False, "fire": False, "speed_mph": 45, "mileage": None}] * 2
    assert [api.post("/extract", json=TEXT).status_code for _ in range(3)] == [200, 200, 429]


def test_private_data_in_a_question_never_reaches_the_llm(api, server, database):
    server.answers = ["I do not know.", "I do not know.", {"claims": []}]       # agent sanalmagan javobni qaytaradi
    question = {"question": "My phone is 555-123-4567. How many complaints about the ICCU are there?"}
    api.post("/agent", json=question)
    api.post("/ask", json=question)
    assert len(server.asked) == 3 and "4567" not in str(server.asked) and "[PHONE]" in str(server.asked)


def test_dead_llm_gives_clear_answer(api, monkeypatch):
    def dead(url, body):
        raise llm.LLMError("server o'chiq")
    monkeypatch.setattr(llm, "post", dead)
    got = api.post("/extract", json=TEXT)
    assert got.status_code == 503 and got.headers["Retry-After"] == "10"
    assert api.post("/predict", json=TEXT).status_code == 200           # LLM o'chiq bo'lsa ham model ishlaydi


def test_llm_request_does_not_wait_for_mlflow(api, monkeypatch, server):
    """Iz qaysi bo'limga yozilishini har so'rovda MLflow'dan so'rasak, MLflow o'chganda mijoz ham kutib qoladi."""
    section, asked = mlflow.get_experiment_by_name("defect-llm").experiment_id, []
    monkeypatch.setattr(MlflowClient, "get_experiment_by_name", lambda *a: asked.append(a))
    server.answers = [{"team": "brakes", "crash": False, "fire": False, "speed_mph": 45, "mileage": None}]
    assert api.post("/extract", json=TEXT).status_code == 200
    mlflow.flush_trace_async_logging()
    assert mlflow.get_trace(mlflow.get_last_active_trace_id()).info.experiment_id == section and not asked


def test_bad_input_is_refused(api):
    assert api.post("/predict", json={"text": "short"}).status_code == 422
    for month in ("yesterday", "2026-13"):
        assert api.post("/ask", json={"question": "ICCU?", "since": month}).status_code == 422


def test_new_champion_is_loaded_without_restart(api):
    version, _ = train.train("2022-12")
    registry.promote(version, "test")
    serve.refresh()
    assert api.get("/health").json()["model"] == version
