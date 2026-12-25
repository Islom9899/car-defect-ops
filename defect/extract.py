"""LLM, 1-ISH: erkin yozilgan shikoyatdan aniq ma'lumot ajratish.

    "While driving 45 MPH the brakes failed and I hit a pole. Mileage 97,501."
      -> team=brakes, crash=True, fire=False, speed_mph=45, mileage=97501

    python -m defect.extract "matn"
"""
import os
import sys
from typing import Literal

from pydantic import BaseModel, Field

from defect import llm
from defect.config import ROOT
from defect.data import TEAMS
from defect.guard import redact


class Facts(BaseModel):          # forma: LLM faqat shu maydonlarni, faqat shu turda to'ldira oladi
    team: Literal[tuple(TEAMS)]
    crash: bool
    fire: bool
    speed_mph: int | None = Field(ge=0, le=200)
    mileage: int | None = Field(ge=0, le=999_999)


def prompt(name: str) -> str:
    """Prompt alohida faylda turadi: uni kod kabi versiyalaymiz va imtihondan o'tkazamiz."""
    return (ROOT / "prompts" / f"{name}.txt").read_text(encoding="utf-8")


def question(text: str, name: str | None = None) -> list[dict]:
    """LLM'ga yuboriladigan xabar. O'zimiz o'rgatgan modelga qisqa prompt yetadi (LLM_EXTRACT_PROMPT)."""
    name = name or os.getenv("LLM_EXTRACT_PROMPT", "extract")
    return [{"role": "user", "content": prompt(name).replace("{text}", redact(text))}]


def extract(text: str) -> tuple[Facts, llm.Reply]:
    return llm.fill(question(text), "extract", Facts)


if __name__ == "__main__":
    facts, reply = extract(" ".join(sys.argv[1:]))
    print(facts.model_dump_json(indent=2))
    print(f"{reply.seconds:.1f} soniya, {reply.input_tokens} token o'qidi, {reply.output_tokens} token yozdi")
