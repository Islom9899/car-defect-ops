"""API: the front desk of the system. Other programs reach the model and the LLM here.

    uvicorn defect.serve:app --port 8000       # then in the browser: http://localhost:8000/docs

    /predict   text -> team (our own model: milliseconds, free)
    /extract   text -> completed form (LLM: seconds)
    /ask       question -> answer with quotes (LLM + search)
    /agent     "how many" question -> answer counted in the database (LLM + tools)
"""
import asyncio
import hashlib
import hmac
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

import mlflow
import psycopg
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from defect import agent, extract, llm, rag, registry
from defect.config import connect, params
from defect.guard import redact

REQUESTS = Counter("defect_requests_total", "Requests by response code", ["path", "status"])
SECONDS = Histogram("defect_request_seconds", "Time to answer a request", ["path"])
PREDICTED = Counter("defect_predicted_total", "Complaints sent to each team", ["team"])
MODEL = Gauge("defect_model_version", "Version of the model in use")

serving: dict = {"model": None, "version": None}
visits: dict[tuple, deque] = defaultdict(deque)


def refresh() -> None:
    """Takes over a new champion from MLflow without stopping the server."""
    try:
        # The trace experiment is looked up in advance. Otherwise every LLM answer waits for MLflow when it is down
        mlflow.set_experiment(os.environ["MLFLOW_EXPERIMENT_NAME"])
        version = registry.version_of("champion")
        if version and version != serving["version"]:
            serving.update(model=registry.load(version), version=version)
            MODEL.set(int(version))
            print(f"[api] model in use: v{version}")
    except Exception as e:                       # MLflow down or file broken: the old model keeps working
        print(f"[api] could not get a new model, the old one stays: {e!r}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    async def keep_fresh():
        while True:
            await asyncio.sleep(int(os.getenv("DEFECT_RELOAD_S", "60")))
            await asyncio.to_thread(refresh)
    refresh()
    task = asyncio.create_task(keep_fresh())
    yield
    task.cancel()


app = FastAPI(title="Car Defect Ops", version="1.0.0", lifespan=lifespan)


def client(x_api_key: str = Header(default="")) -> str:
    """KEY: who is asking? Keys are not in the code but in the environment variable DEFECT_API_KEYS."""
    keys = [k for k in os.getenv("DEFECT_API_KEYS", "").split(",") if k]
    if not keys and os.getenv("DEFECT_OPEN") == "1":
        return "laptop"                         # only on your own laptop: no key
    if not any(hmac.compare_digest(x_api_key.encode(), k.encode()) for k in keys):
        raise HTTPException(401, "X-API-Key header is missing or wrong")
    return hashlib.sha256(x_api_key.encode()).hexdigest()[:8]        # the log gets a fingerprint, not the key


def limit(kind: str):
    """LIMIT: requests per minute for one client. The LLM is expensive, so its limit is stricter."""
    def check(who: str = Depends(client)) -> str:
        now, times = time.monotonic(), visits[(who, kind)]
        while times and now - times[0] > 60:
            times.popleft()
        if len(times) >= params()["api"]["per_minute"][kind]:
            raise HTTPException(429, "Too many requests, try again in a minute", {"Retry-After": "60"})
        times.append(now)
        return who
    return check


@app.middleware("http")
async def watch(request: Request, call_next):
    """Counts the time and the response code of every request: Grafana draws these numbers."""
    start, status = time.perf_counter(), 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        path = route.path if route else "other"
        REQUESTS.labels(path, status).inc()
        SECONDS.labels(path).observe(time.perf_counter() - start)


@app.exception_handler(psycopg.OperationalError)
@app.exception_handler(llm.LLMError)
async def not_ready(request: Request, error: Exception):
    """Database or LLM down: the client gets a clear answer and the server does not crash."""
    print(f"[api] {type(error).__name__}: {error}")
    return JSONResponse({"detail": f"Temporarily unavailable: {type(error).__name__}"}, 503, {"Retry-After": "10"})


class Complaint(BaseModel):
    text: str = Field(min_length=10, max_length=5000, examples=["The brake pedal went to the floor at 45 MPH"])


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=500, examples=["What do owners say about the ICCU?"])
    make: str | None = Field(None, examples=["HYUNDAI"])
    model: str | None = Field(None, examples=["IONIQ 5"])
    year: int | None = None
    team: str | None = None
    since: str | None = Field(None, pattern=r"^\d{4}-\d{2}$", examples=["2026-01"])
    until: str | None = Field(None, pattern=r"^\d{4}-\d{2}$")


def remember(text: str, team: str, confidence: float, version: str) -> None:
    """Stores the prediction, to be checked later. The API works even when the database is down."""
    try:
        with connect() as conn:
            conn.execute("INSERT INTO predictions (text, team, confidence, model) VALUES (%s, %s, %s, %s)",
                         (redact(text), team, confidence, f"v{version}"))
    except psycopg.Error as e:
        print(f"[api] prediction not stored: {type(e).__name__}")


@app.get("/health")
def health(response: Response) -> dict:
    """Ready? Without a loaded model the code is 503: Kubernetes sends no requests to such a copy."""
    if serving["model"] is None:
        response.status_code = 503
    return {"status": "ok" if serving["model"] else "no model", "model": serving["version"]}


@app.post("/predict", dependencies=[Depends(limit("predict"))])
def predict(body: Complaint, later: BackgroundTasks) -> dict:
    model = serving["model"]
    if model is None:
        raise HTTPException(503, "No trained model yet: python -m defect.train")
    chance = dict(zip(model.classes_, model.predict_proba([body.text])[0].tolist(), strict=True))
    top = sorted(chance, key=chance.get, reverse=True)[:3]
    PREDICTED.labels(top[0]).inc()
    later.add_task(remember, body.text, top[0], chance[top[0]], serving["version"])     # client does not wait
    return {"team": top[0], "confidence": round(chance[top[0]], 3),
            "top3": {t: round(chance[t], 3) for t in top}, "model": f"v{serving['version']}"}


@app.post("/extract", dependencies=[Depends(limit("llm"))])
def extract_facts(body: Complaint) -> extract.Facts:
    return extract.extract(body.text)[0]


@app.post("/ask", dependencies=[Depends(limit("llm"))])
def ask(body: Ask) -> dict:
    with connect() as conn:
        return rag.ask(conn, **body.model_dump() | {"question": redact(body.question)})    # hides phone, VIN


@app.post("/agent", dependencies=[Depends(limit("llm"))])
def ask_agent(body: Ask) -> dict:
    with connect() as conn:
        return agent.run(conn, redact(body.question))


@app.get("/metrics")
def metrics() -> Response:
    """Prometheus reads this page every 15 seconds."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
