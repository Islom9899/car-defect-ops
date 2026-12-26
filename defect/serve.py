"""API: tizimning "peshtaxtasi". Boshqa dasturlar modelga va LLM'ga shu yerdan murojaat qiladi.

    uvicorn defect.serve:app --port 8000      # keyin brauzerda: http://localhost:8000/docs

    /predict   matn -> jamoa (bizning model: millisoniyalar, bepul)
    /extract   matn -> to'ldirilgan forma (LLM: soniyalar)
    /ask       savol -> iqtibosli javob (LLM + qidiruv)
    /agent     sonli savol -> bazadan sanalgan javob (LLM + asboblar)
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

REQUESTS = Counter("defect_requests_total", "Nechta so'rov, qaysi javob kodi bilan", ["path", "status"])
SECONDS = Histogram("defect_request_seconds", "So'rovga javob vaqti", ["path"])
PREDICTED = Counter("defect_predicted_total", "Model qaysi jamoaga necha marta yubordi", ["team"])
MODEL = Gauge("defect_model_version", "Hozir ishlayotgan model versiyasi")

serving: dict = {"model": None, "version": None}
visits: dict[tuple, deque] = defaultdict(deque)


def refresh() -> None:
    """MLflow'da yangi champion paydo bo'lgan bo'lsa, serverni to'xtatmasdan uni olamiz."""
    try:
        # Izlar bo'limi oldindan topib qo'yiladi. Bo'lmasa, MLflow o'chganda har bir LLM javobi uni kutib qoladi
        mlflow.set_experiment(os.environ["MLFLOW_EXPERIMENT_NAME"])
        version = registry.version_of("champion")
        if version and version != serving["version"]:
            serving.update(model=registry.load(version), version=version)
            MODEL.set(int(version))
            print(f"[api] ishlayotgan model: v{version}")
    except Exception as e:                       # MLflow o'chiq yoki fayl buzuq bo'lsa, eski model ishlayveradi
        print(f"[api] yangi model olinmadi, eskisi qoladi: {e!r}")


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
    """KALIT: kim so'rayapti? Kalitlar kodda emas, DEFECT_API_KEYS muhit o'zgaruvchisida turadi."""
    keys = [k for k in os.getenv("DEFECT_API_KEYS", "").split(",") if k]
    if not keys and os.getenv("DEFECT_OPEN") == "1":
        return "noutbuk"                         # faqat o'z noutbukingizda: kalitsiz
    if not any(hmac.compare_digest(x_api_key.encode(), k.encode()) for k in keys):
        raise HTTPException(401, "X-API-Key sarlavhasi yo'q yoki noto'g'ri")
    return hashlib.sha256(x_api_key.encode()).hexdigest()[:8]        # jurnalga kalitning o'zi emas, izi tushadi


def limit(kind: str):
    """LIMIT: bitta mijoz daqiqasiga cheklangan so'rov yuboradi. LLM qimmat, shuning uchun unga chek qattiqroq."""
    def check(who: str = Depends(client)) -> str:
        now, times = time.monotonic(), visits[(who, kind)]
        while times and now - times[0] > 60:
            times.popleft()
        if len(times) >= params()["api"]["per_minute"][kind]:
            raise HTTPException(429, "So'rov juda ko'p, bir daqiqadan keyin urinib ko'ring", {"Retry-After": "60"})
        times.append(now)
        return who
    return check


@app.middleware("http")
async def watch(request: Request, call_next):
    """Har so'rovning vaqti va javob kodini sanaymiz: Grafana shu raqamlarni chizadi."""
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
    """Baza yoki LLM o'chiq: mijoz tushunarli javob oladi, server esa yiqilmaydi."""
    print(f"[api] {type(error).__name__}: {error}")
    return JSONResponse({"detail": f"Vaqtincha ishlamayapti: {type(error).__name__}"}, 503, {"Retry-After": "10"})


class Complaint(BaseModel):
    text: str = Field(min_length=10, max_length=5000, examples=["The brake pedal went to the floor at 45 MPH"])


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=500, examples=["What do owners say about the ICCU?"])
    make: str | None = Field(None, examples=["HYUNDAI"])
    model: str | None = Field(None, examples=["IONIQ 5"])
    model_year: int | None = None
    team: str | None = None
    since: str | None = Field(None, pattern=r"^\d{4}-\d{2}$", examples=["2026-01"])
    until: str | None = Field(None, pattern=r"^\d{4}-\d{2}$")


def remember(text: str, team: str, confidence: float, version: str) -> None:
    """Bashoratni bazaga yozadi: keyin to'g'ri chiqdimi, tekshiramiz. Baza o'chiq bo'lsa, API baribir ishlaydi."""
    try:
        with connect() as conn:
            conn.execute("INSERT INTO predictions (text, team, confidence, model) VALUES (%s, %s, %s, %s)",
                         (redact(text), team, confidence, f"v{version}"))
    except psycopg.Error as e:
        print(f"[api] bashorat yozilmadi: {type(e).__name__}")


@app.get("/health")
def health(response: Response) -> dict:
    """Tayyormi? Model hali yuklanmagan bo'lsa, kod 503: Kubernetes bunday nusxaga so'rov yubormaydi."""
    if serving["model"] is None:
        response.status_code = 503
    return {"status": "ok" if serving["model"] else "model yo'q", "model": serving["version"]}


@app.post("/predict", dependencies=[Depends(limit("predict"))])
def predict(body: Complaint, later: BackgroundTasks) -> dict:
    model = serving["model"]
    if model is None:
        raise HTTPException(503, "Model hali o'rgatilmagan: python -m defect.train")
    chance = dict(zip(model.classes_, model.predict_proba([body.text])[0].tolist(), strict=True))
    top = sorted(chance, key=chance.get, reverse=True)[:3]
    PREDICTED.labels(top[0]).inc()
    later.add_task(remember, body.text, top[0], chance[top[0]], serving["version"])     # javobni kuttirmaymiz
    return {"team": top[0], "confidence": round(chance[top[0]], 3),
            "top3": {t: round(chance[t], 3) for t in top}, "model": f"v{serving['version']}"}


@app.post("/extract", dependencies=[Depends(limit("llm"))])
def extract_facts(body: Complaint) -> extract.Facts:
    return extract.extract(body.text)[0]


@app.post("/ask", dependencies=[Depends(limit("llm"))])
def ask(body: Ask) -> dict:
    with connect() as conn:
        return rag.ask(conn, **body.model_dump() | {"question": redact(body.question)})    # telefon, VIN yashirin


@app.post("/agent", dependencies=[Depends(limit("llm"))])
def ask_agent(body: Ask) -> dict:
    with connect() as conn:
        return agent.run(conn, redact(body.question))


@app.get("/metrics")
def metrics() -> Response:
    """Prometheus shu sahifani har 15 soniyada o'qib turadi."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
