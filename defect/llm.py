"""TALKING TO THE LLM. The whole project reaches the LLM only through this file.

Every server speaks the same language (the OpenAI request format), so the code is one and only the address changes:
    laptop          Ollama          http://localhost:11434/v1
    our own model   mlx_lm.server   http://localhost:8081/v1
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

SECONDS = Histogram("defect_llm_seconds", "LLM answer time", ["task"], buckets=(0.5, 1, 2, 4, 8, 16, 32, 64))
TOKENS = Counter("defect_llm_tokens_total", "Tokens read and written by the LLM", ["task", "kind"])
ERRORS = Counter("defect_llm_errors_total", "Requests without an answer or with a broken one", ["task"])


class LLMError(RuntimeError):
    """The LLM did not answer, or its answer does not fit the form."""


@dataclass
class Reply:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    tool_calls: list[dict] = field(default_factory=list)


def settings() -> dict:
    """Settings from params.yaml. An environment variable (LLM_BASE_URL, for example) wins over them."""
    return {name: os.getenv(f"LLM_{name.upper()}", value) for name, value in params()["llm"].items()}


def api_key(url: str) -> str | None:
    """Key for the LLM server. The Bedrock key is never stored: each request makes one from our AWS role."""
    key = os.getenv("LLM_API_KEY")
    if key or ".amazonaws.com" not in url:
        return key
    from aws_bedrock_token_generator import provide_token
    return provide_token(region=url.split(".")[1])                   # the key works only in its own region


def post(url: str, body: dict) -> dict:
    """One HTTP request. No answer or an error from the server: LLMError."""
    try:
        key = api_key(url)
        r = requests.post(url, json=body, timeout=(3, float(settings()["timeout_s"])),
                          headers={"Authorization": f"Bearer {key}"} if key else {})
        r.raise_for_status()
        return r.json()
    except (requests.RequestException, RuntimeError) as e:           # RuntimeError: no AWS role found
        raise LLMError(f"LLM server did not answer: {e}") from e


@mlflow.trace(span_type="LLM")                       # trace: question and answer are visible in MLflow
def chat(messages: list[dict], task: str, schema: dict | None = None, tools: list[dict] | None = None) -> Reply:
    """Sends messages to the LLM.

    task    name of the job (extract, ask, agent...): time and tokens are counted per job
    schema  if given, the server writes the answer as JSON of exactly this shape
    tools   if given, the LLM may ask us to run one of these tools instead of answering
    """
    cfg = settings()
    body = {"model": cfg["chat_model"], "messages": messages, "max_tokens": int(cfg["max_tokens"]),
            "temperature": 0}                                        # 0: no randomness, always the most likely word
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
    """Makes the form acceptable for the strictest server (Bedrock): forbids extra fields and removes number
    limits. Pydantic still catches numbers outside the limits when the answer arrives."""
    if isinstance(schema, list):
        return [strict(part) for part in schema]
    if not isinstance(schema, dict):
        return schema
    parts = {name: strict(part) for name, part in schema.items() if name not in ("minimum", "maximum")}
    return parts | {"additionalProperties": False} if "properties" in schema else parts


def fill(messages: list[dict], task: str, form: type[BaseModel]) -> tuple[BaseModel, Reply]:
    """Makes the LLM fill in a form. If the form is broken, shows the mistake and asks once more."""
    for last_try in (False, True):
        reply = chat(messages, task, schema=strict(form.model_json_schema()))
        found = re.search(r"\{.*\}", reply.text, re.DOTALL)          # some models add words around the JSON
        try:
            return form.model_validate_json(found[0] if found else reply.text), reply
        except ValidationError as e:
            if last_try:
                ERRORS.labels(task).inc()
                raise LLMError(f"Broken form: {reply.text[:200]!r}") from e
            wrong = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
            messages = [*messages, {"role": "assistant", "content": reply.text},
                        {"role": "user", "content": f"Not valid: {wrong}. Return only the corrected JSON."}]


def embed(texts: list[str]) -> np.ndarray:
    """Turns texts into vectors (rows of numbers): texts with a similar meaning get similar vectors."""
    cfg = settings()
    if cfg["embed_model"].startswith("amazon."):                     # Bedrock serves embeddings at another address
        url = cfg["base_url"].replace("/openai/v1", f"/model/{cfg['embed_model']}/invoke")
        rows = [post(url, {"inputText": text})["embedding"] for text in texts]
    else:
        out = post(cfg["embed_base_url"].rstrip("/") + "/embeddings", {"model": cfg["embed_model"], "input": texts})
        rows = [d["embedding"] for d in sorted(out["data"], key=lambda d: d["index"])]
    return np.array(rows, dtype=np.float32)
