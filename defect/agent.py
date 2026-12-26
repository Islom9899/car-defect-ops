"""LLM JOB 3: agent. An LLM cannot count and may invent a number. So for "how many" questions it does not answer
by itself: it calls a tool, the tool counts in the database, and the LLM puts the result into words.

    python -m defect.agent "How many brake complaints did the Kia Telluride get in 2024?"
    python -m defect.agent mcp      # opens the same tools to other agents (Cursor, VS Code...) through MCP
"""
import calendar
import json
import re
import sys
from typing import Literal

import mlflow
from pydantic import BaseModel, Field

from defect import llm, rag
from defect.config import connect, params
from defect.data import TEAMS
from defect.extract import prompt


class Filter(BaseModel, extra="forbid"):      # the "buttons" of a tool, described for the LLM
    make: Literal[tuple(params()["data"]["makes"])] | None = Field(None, description="only if the question says it")
    model: str | None = Field(None, description="car model, for example TELLURIDE, SONATA, IONIQ 5")
    model_year: int | None = Field(None, description="only for 'the 2022 Sonata' or 'model year 2022'")
    team: Literal[tuple(TEAMS)] | None = Field(None, description="part of the car the complaint is about")
    word: str | None = Field(None, description="count only complaints that contain this word, for example ICCU")
    since: str | None = Field(None, pattern=rag.MONTH, description="first month when they came in, YYYY-MM")
    until: str | None = Field(None, pattern=rag.MONTH, description="last month when they came in, YYYY-MM")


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
    top = max(months, key=months.get, default=None)                    # code finds the highest month, not the LLM
    return {"highest_month": top, "complaints_in_it": months.get(top, 0), "months": months}


def owners_say(conn, question: str, **filters) -> list[dict]:
    """What owners write about a problem, with quotes. Use it for questions about causes, symptoms and repairs."""
    return [{k: c[k] for k in ("complaint", "quote", "says")} for c in rag.ask(conn, question, **filters)["claims"]]


TOOLS = {f.__name__: (f, form) for f, form in ((count, Filter), (by_month, Filter), (owners_say, Question))}
MENU = [{"type": "function",
         "function": {"name": name, "description": f.__doc__, "parameters": form.model_json_schema()}}
        for name, (f, form) in TOOLS.items()]


# If a question asks in general ("which brand", "this year", "in March"), the LLM may choose this filter itself
MONTHS = "|".join(calendar.month_name[1:])
GENERAL = {"make": re.compile(r"\b(brand|maker?)s?\b|브랜드|제조사", re.I),
           "time": re.compile(rf"\b({MONTHS}|year|last|this|past|recent)s?\b|올해|작년|지난|최근|매년|\d월", re.I)}


def named(conn, question: str) -> dict[str, list[str]]:
    """Brands, cars and years that the question names. Code finds them, not the LLM: the database has all names."""
    makes, text = params()["data"]["makes"], question
    for korean, english in params()["agent"]["korean_names"].items():
        text = text.replace(korean, english)
    text = text.upper()
    said = {"make": [make for make in makes if make in text], "model": [],
            "year": re.findall(r"\b(?:19|20)\d\d(?!\d)", text, re.ASCII)}
    cars = conn.execute("""SELECT model FROM complaints WHERE model <> ALL(%s)
                           GROUP BY model ORDER BY length(model) DESC""", ([*makes, "ALL MODELS"],)).fetchall()
    for (car,) in cars:                              # long names first: no SONATA inside "SONATA HYBRID"
        shape = "[ -]?".join(re.findall(r"[A-Z]+|\d+", car))         # "Ioniq5" and "ioniq-5" are IONIQ 5 too
        text, times = re.subn(rf"\b{shape}S?\b", " ", text, flags=re.ASCII)
        said["model"] += [car] * (times > 0)
    return said


def around(year: str) -> tuple[str, ...]:
    """How 2023 in a question looks in a filter: "2023-05", "before 2023": "2022-12", "after 2023": "2024-01"."""
    return year, f"{int(year) - 1}-12", f"{int(year) + 1}-01"


def checked(filters: dict, question: str, said: dict) -> dict:
    """The LLM proposes, code checks: a brand or time that nobody named is removed, the car's name comes from us."""
    cars, kept = said["model"], {}
    marks = tuple(mark for year in said["year"] for mark in around(year))
    for name, value in filters.items():
        good = True
        if name == "model" and value.upper() not in cars:
            if len(cars) != 1:
                known = ", ".join(cars) or "none"
                raise ValueError(f"Cars named in the question: {known}. Any other word goes to the filter word")
            value = cars[0]                          # "SELTO" or "SONATA": only one car is named, so this one
        elif name == "make":                         # with a car no brand is needed: every car has one brand
            good = "model" not in filters and (value in said["make"] or GENERAL["make"].search(question))
        elif name == "word":                         # "HYBRID" is a part of the car's name, not a word
            good = f" {value.upper()} " not in f" {kept.get('model', '')} "     # whole words: "AC" is not ACCENT
        elif name in ("since", "until", "model_year"):
            good = str(value).startswith(marks) or (not marks and GENERAL["time"].search(question))
        if good:
            kept[name] = value.upper() if name == "model" else value
    return kept


def period(conn) -> tuple[str, str]:
    """First and last month in the database."""
    return conn.execute("""SELECT to_char(min(received), 'YYYY-MM'), to_char(max(received), 'YYYY-MM')
                           FROM complaints""").fetchone()


@mlflow.trace(span_type="TOOL")
def use(conn, name: str, arguments: str, question: str) -> tuple[str, dict | list]:
    """Runs the tool that the LLM asked for. Returns the filters that were really used, and the result.
    A wrong call does not crash us: we tell the LLM what is wrong and it corrects itself."""
    first, last = period(conn)
    if not first:
        return arguments, {"error": "The database is empty"}
    try:
        function, form = TOOLS[name]
        filters = form.model_validate_json(arguments or "{}").model_dump(exclude_none=True)
        filters = checked(filters, question, named(conn, question))
    except (KeyError, ValueError) as e:
        return arguments, {"error": f"wrong call: {e}"[:400]}
    if filters.get("since", first) > last or filters.get("until", last) < first:
        return arguments, {"error": f"The database has complaints from {first} to {last} only"}   # not a silent 0
    return json.dumps(filters, ensure_ascii=False), function(conn, **filters)


def numbers(text: str) -> set[int]:
    return {int(n.replace(",", "")) for n in re.findall(r"\d[\d,]*", text)}


def forgotten(said: dict, used: list[dict]) -> list[str]:
    """Cars, brands and years that the question names but no count has used. A refused call is not a count."""
    done = [call["arguments"] for call in used if not call["result"].startswith('{"error"')]
    asked = " ".join(done)
    left = [name for name in said["model"] or said["make"] if name not in asked]
    for year in said["year"]:                        # if 2025 is named too, "2025-01" is no trace of 2024
        marks = [mark for mark in around(year) if mark == year or mark[:4] not in said["year"]]
        left += [year] * (not any(mark in asked for mark in marks))
    return left or ["anything"] * (not done)


@mlflow.trace(span_type="AGENT")
def run(conn, question: str, max_steps: int = 5) -> dict:
    """The agent loop: LLM -> tool -> LLM -> ... -> answer. The number of steps is limited: no endless loops."""
    first, last = period(conn)
    messages = [{"role": "system", "content": prompt("agent").format(first=first, last=last)},
                {"role": "user", "content": question}]
    used, seen, said, sent_back = [], question, named(conn, question), False
    for _ in range(max_steps):
        reply = llm.chat(messages, "agent", tools=MENU)
        if not reply.tool_calls:
            left = forgotten(said, used)
            if sent_back or not left:
                proven = numbers(reply.text) <= numbers(seen)  # is every number from a tool or from the question?
                return {"answer": reply.text.strip(), "numbers_proven": proven, "tools": used}
            sent_back = True                                   # it answered without counting or forgot a condition
            again = f"Call a tool for the whole question first. Do not leave out: {', '.join(left)}"
            messages += [{"role": "assistant", "content": reply.text}, {"role": "user", "content": again}]
            continue
        messages.append({"role": "assistant", "content": reply.text, "tool_calls": reply.tool_calls})
        for call in reply.tool_calls:
            wanted = call["function"]
            wanted["arguments"], result = use(conn, wanted["name"], wanted["arguments"], question)
            result = json.dumps(result)
            used.append({"tool": wanted["name"], "arguments": wanted["arguments"], "result": result[:300]})
            seen += wanted["arguments"] + result
            messages.append({"role": "tool", "tool_call_id": call.get("id", wanted["name"]), "content": result})
    raise llm.LLMError(f"The agent found no answer in {max_steps} steps")


def mcp_server():
    """MCP: a standard socket that opens the tools to other programs. The tools can only read, never delete."""
    from mcp.server import MCPServer
    server = MCPServer("car-defect-ops")

    def publish(function, form):
        def tool(arguments: form) -> dict[str, dict | list]:
            asked = arguments.model_dump_json(exclude_none=True)
            with connect() as conn:
                filters, result = use(conn, function.__name__, asked, asked)
            return {"filters": json.loads(filters), "result": result}      # show which filters were really used
        server.tool(name=function.__name__, description=function.__doc__)(tool)

    for function, form in TOOLS.values():
        publish(function, form)
    return server


if __name__ == "__main__":
    if sys.argv[1:] == ["mcp"]:
        mcp_server().run()
    else:
        with connect() as db:
            print(json.dumps(run(db, sys.argv[1]), indent=2, ensure_ascii=False))
