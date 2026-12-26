"""LLM, 3-ISH: agent. LLM sanashni bilmaydi va sonni to'qib yuborishi mumkin. Shuning uchun sonli savolda u
o'zi javob bermaydi: asbob (tool) chaqiradi, asbob bazadan sanaydi, LLM natijani gapga aylantiradi.

    python -m defect.agent "How many brake complaints did the Kia Telluride get in 2024?"
    python -m defect.agent mcp      # shu asboblarni boshqa agentlarga (Cursor, VS Code...) MCP orqali ochadi
"""
import json
import re
import sys
from typing import Literal

import mlflow
from pydantic import BaseModel, Field, ValidationError

from defect import llm, rag
from defect.config import connect, params
from defect.data import TEAMS
from defect.extract import prompt


class Filter(BaseModel, extra="forbid"):      # asbobning "tugmalari". Tavsiflari inglizcha: ularni LLM o'qiydi
    make: Literal[tuple(params()["data"]["makes"])] | None = Field(None, description="only if the question says it")
    model: str | None = Field(None, description="car model, for example TELLURIDE, SONATA, IONIQ 5")
    model_year: int | None = Field(None, description="only for 'the 2022 Sonata' or 'model year 2022'")
    team: Literal[tuple(TEAMS)] | None = Field(None, description="part of the car the complaint is about")
    word: str | None = Field(None, description="count only complaints that contain this word, for example ICCU")
    since: str | None = Field(None, pattern=r"^\d{4}-\d{2}$", description="first month when they came in, YYYY-MM")
    until: str | None = Field(None, pattern=r"^\d{4}-\d{2}$", description="last month when they came in, YYYY-MM")


class Question(Filter):
    question: str = Field(description="what to look for in the texts of the complaints")


def count(conn, **filters) -> dict:
    """Number of complaints that match the filters."""
    sql = f"SELECT count(*) FROM complaints WHERE {rag.FILTERS}"
    return {"complaints": conn.execute(sql, rag.values(filters)).fetchone()[0]}


def by_month(conn, **filters) -> dict:
    """Number of matching complaints in each month, and the month with the most. Use it for trends and peaks."""
    sql = f"""SELECT to_char(received, 'YYYY-MM') AS month, count(*) FROM complaints
              WHERE {rag.FILTERS} GROUP BY month ORDER BY month"""
    months = dict(conn.execute(sql, rag.values(filters)).fetchall())
    top = max(months, key=months.get, default=None)                    # eng katta oyni LLM emas, kod topadi
    return {"highest_month": top, "complaints_in_it": months.get(top, 0), "months": months}


def owners_say(conn, question: str, **filters) -> list[dict]:
    """What owners write about a problem, with quotes. Use it for questions about causes, symptoms and repairs."""
    return [{k: c[k] for k in ("complaint", "quote", "says")} for c in rag.ask(conn, question, **filters)["claims"]]


TOOLS = {f.__name__: (f, form) for f, form in ((count, Filter), (by_month, Filter), (owners_say, Question))}
MENU = [{"type": "function",
         "function": {"name": name, "description": f.__doc__, "parameters": form.model_json_schema()}}
        for name, (f, form) in TOOLS.items()]


@mlflow.trace(span_type="TOOL")
def use(conn, name: str, arguments: str) -> dict | list:
    """LLM so'ragan asbobni ishlatadi. Xato so'rasa, yiqilmaymiz: xatosini aytamiz, u o'zini tuzatadi."""
    try:
        function, form = TOOLS[name]
        return function(conn, **form.model_validate_json(arguments or "{}").model_dump())
    except (KeyError, ValidationError) as e:
        return {"error": f"wrong call: {e}"[:400]}


def numbers(text: str) -> set[int]:
    return {int(n.replace(",", "")) for n in re.findall(r"\d[\d,]*", text)}


@mlflow.trace(span_type="AGENT")
def run(conn, question: str, max_steps: int = 5) -> dict:
    """Agent halqasi: LLM -> asbob -> LLM -> ... -> javob. Qadamlar soni cheklangan: cheksiz aylanib qolmaydi."""
    messages = [{"role": "system", "content": prompt("agent")}, {"role": "user", "content": question}]
    used, seen = [], question
    for _ in range(max_steps):
        reply = llm.chat(messages, "agent", tools=MENU)
        if not reply.tool_calls:
            proven = numbers(reply.text) <= numbers(seen)      # har son asbob natijasidan yoki savoldan olinganmi?
            return {"answer": reply.text.strip(), "numbers_proven": proven, "tools": used}
        messages.append({"role": "assistant", "content": reply.text, "tool_calls": reply.tool_calls})
        for call in reply.tool_calls:
            name, arguments = call["function"]["name"], call["function"]["arguments"]
            result = json.dumps(use(conn, name, arguments))
            used.append({"tool": name, "arguments": arguments, "result": result[:300]})
            seen += arguments + result
            messages.append({"role": "tool", "tool_call_id": call.get("id", name), "content": result})
    raise llm.LLMError(f"Agent {max_steps} qadamda javob topa olmadi")


def serve_mcp() -> None:
    """MCP: asboblarni boshqa dasturlarga ochadigan standart "rozetka". Asboblar faqat o'qiydi, o'chira olmaydi."""
    from mcp.server import MCPServer
    server = MCPServer("car-defect-ops")

    def publish(function, form):
        def tool(arguments: form) -> dict | list:
            with connect() as conn:
                return function(conn, **arguments.model_dump())
        server.tool(name=function.__name__, description=function.__doc__)(tool)

    for function, form in TOOLS.values():
        publish(function, form)
    server.run()


if __name__ == "__main__":
    if sys.argv[1:] == ["mcp"]:
        serve_mcp()
    else:
        with connect() as db:
            print(json.dumps(run(db, sys.argv[1]), indent=2, ensure_ascii=False))
