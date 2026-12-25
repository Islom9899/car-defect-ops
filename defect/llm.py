"""LLM BILAN GAPLASHISH. Butun loyiha LLM'ga faqat shu fayl orqali murojaat qiladi.

Hamma server bir xil "til"da gaplashadi (OpenAI so'rov shakli). Shuning uchun kod bitta, faqat manzil o'zgaradi:
    noutbuk         Ollama          http://localhost:11434/v1
    o'z modelimiz   mlx_lm.server   http://localhost:8081/v1
    GPU server      vLLM            http://gpu-server:8000/v1
    AWS             Bedrock         https://bedrock-runtime.<region>.amazonaws.com/openai/v1
"""
import os
import re
import time
from dataclasses import dataclass, field

import mlflow
import numpy as np
import requests
from prometheus_client import Counter, Histogram
from pydantic import BaseModel, ValidationError

from defect.config import params

SECONDS = Histogram("defect_llm_seconds", "LLM javob berish vaqti", ["task"], buckets=(0.5, 1, 2, 4, 8, 16, 32, 64))
TOKENS = Counter("defect_llm_tokens_total", "LLM o'qigan va yozgan tokenlar", ["task", "kind"])
ERRORS = Counter("defect_llm_errors_total", "Javobsiz yoki buzuq javobli so'rovlar", ["task"])


class LLMError(RuntimeError):
    """LLM javob bermadi yoki javobi formaga to'g'ri kelmadi."""


@dataclass
class Reply:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    tool_calls: list[dict] = field(default_factory=list)


def settings() -> dict:
    """params.yaml dagi sozlamalar. Muhit o'zgaruvchisi (masalan, LLM_BASE_URL) berilgan bo'lsa, u ustun turadi."""
    return {name: os.getenv(f"LLM_{name.upper()}", value) for name, value in params()["llm"].items()}


def api_key(url: str) -> str | None:
    """LLM serverining kaliti. Bedrock'niki hech qayerda saqlanmaydi: har so'rovda AWS rolimizdan yasaladi."""
    key = os.getenv("LLM_API_KEY")
    if key or ".amazonaws.com" not in url:
        return key
    from aws_bedrock_token_generator import provide_token
    return provide_token(region=url.split(".")[1])                   # kalit faqat o'z mintaqasida ishlaydi


def post(url: str, body: dict) -> dict:
    """Bitta HTTP so'rov. Server javob bermasa yoki xato qaytarsa: LLMError."""
    try:
        key = api_key(url)
        r = requests.post(url, json=body, timeout=(3, float(settings()["timeout_s"])),
                          headers={"Authorization": f"Bearer {key}"} if key else {})
        r.raise_for_status()
        return r.json()
    except (requests.RequestException, RuntimeError) as e:           # RuntimeError: AWS roli topilmadi
        raise LLMError(f"LLM server javob bermadi: {e}") from e


@mlflow.trace(span_type="LLM")                       # iz: nima so'raldi va nima javob keldi, MLflow'da ko'rinadi
def chat(messages: list[dict], task: str, schema: dict | None = None, tools: list[dict] | None = None) -> Reply:
    """LLM'ga xabar yuboradi.

    task    ish nomi (extract, ask, agent...): kuzatuvda har ishning vaqti va tokeni alohida sanaladi
    schema  berilsa, server javobni aynan shu shakldagi JSON qilib yozadi
    tools   berilsa, LLM javob o'rniga "shu asbobni ishlatib ber" deb so'rashi mumkin
    """
    cfg = settings()
    body = {"model": cfg["chat_model"], "messages": messages, "max_tokens": int(cfg["max_tokens"]),
            "temperature": 0}                                        # 0: tasodif yo'q, eng ehtimoli yuqori so'z
    if schema:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": task, "schema": schema}}
    if tools:
        body["tools"] = tools
    start = time.perf_counter()
    try:
        out = post(cfg["base_url"].rstrip("/") + "/chat/completions", body)
    except LLMError:
        ERRORS.labels(task).inc()
        raise
    message, usage = out["choices"][0]["message"], out.get("usage") or {}
    reply = Reply(message.get("content") or "", usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0),
                  time.perf_counter() - start, message.get("tool_calls") or [])
    SECONDS.labels(task).observe(reply.seconds)
    TOKENS.labels(task, "input").inc(reply.input_tokens)
    TOKENS.labels(task, "output").inc(reply.output_tokens)
    return reply


def strict(schema):
    """Formani eng talabchan server (Bedrock) ham qabul qiladigan qiladi: ortiqcha maydonni taqiqlaydi, son
    chegaralarini olib tashlaydi. Chegaraga sig'maydigan sonni javob kelgach Pydantic baribir ushlaydi."""
    if isinstance(schema, list):
        return [strict(part) for part in schema]
    if not isinstance(schema, dict):
        return schema
    parts = {name: strict(part) for name, part in schema.items() if name not in ("minimum", "maximum")}
    return parts | {"additionalProperties": False} if "properties" in schema else parts


def fill(messages: list[dict], task: str, form: type[BaseModel]) -> tuple[BaseModel, Reply]:
    """LLM'ga forma to'ldirtiradi. Forma buzuq chiqsa, xatosini ko'rsatib, yana bir marta so'raydi."""
    for last_try in (False, True):
        reply = chat(messages, task, schema=strict(form.model_json_schema()))
        found = re.search(r"\{.*\}", reply.text, re.DOTALL)          # ba'zi modellar JSON atrofiga gap qo'shadi
        try:
            return form.model_validate_json(found[0] if found else reply.text), reply
        except ValidationError as e:
            if last_try:
                ERRORS.labels(task).inc()
                raise LLMError(f"Forma buzuq: {reply.text[:200]!r}") from e
            wrong = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
            messages = [*messages, {"role": "assistant", "content": reply.text},
                        {"role": "user", "content": f"Not valid: {wrong}. Return only the corrected JSON."}]


def embed(texts: list[str]) -> np.ndarray:
    """Matnlarni vektorga (sonlar qatoriga) aylantiradi: ma'nosi yaqin matnlarning vektorlari ham yaqin bo'ladi."""
    cfg = settings()
    if cfg["embed_model"].startswith("amazon."):                     # Bedrock'da vektor boshqa manzildan so'raladi
        url = cfg["base_url"].replace("/openai/v1", f"/model/{cfg['embed_model']}/invoke")
        rows = [post(url, {"inputText": text})["embedding"] for text in texts]
    else:
        out = post(cfg["embed_base_url"].rstrip("/") + "/embeddings", {"model": cfg["embed_model"], "input": texts})
        rows = [d["embedding"] for d in sorted(out["data"], key=lambda d: d["index"])]
    return np.array(rows, dtype=np.float32)
