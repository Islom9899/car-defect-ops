"""IMTIHON: LLM ishlarining sifatini raqam bilan o'lchaymiz. Prompt, model yoki qidiruv o'zgarsa, avval imtihon.

    python -m defect.evaluate extract    # formani to'g'ri to'ldiradimi?        (javob: egasining o'z formasi)
    python -m defect.evaluate search     # kerakli shikoyatlarni topadimi?      (javob: formadagi jamoa yoki so'z)
    python -m defect.evaluate judge      # hakam LLM'ning o'ziga ishonsa bo'ladimi?
    python -m defect.evaluate ask        # iqtibosli javoblar to'g'rimi?        (hakam tekshiradi)
    python -m defect.evaluate agent      # sonlar bazadagi bilan bir xilmi?     (javob: SQL)
    python -m defect.evaluate all        # beshalasi ketma-ket

To'g'ri javoblar boshqa LLM'dan emas, ma'lumotning o'zidan olinadi. Xatolar data/exams/ ga yoziladi: ularni o'qing.
"""
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import mlflow
import numpy as np
import pandas as pd
from pydantic import BaseModel

from defect import agent, extract, llm, rag
from defect.config import DATA, ROOT, connect, params
from defect.data import load
from defect.train import build_model, hits


class Verdict(BaseModel):
    reason: str
    supported: bool


def questions(name: str) -> list[dict]:
    lines = (ROOT / "exams" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def truth(row) -> dict:
    """Shikoyat egasining formasidan to'g'ri javoblar. Son matnda ko'rinmasa, uni so'ramaymiz: matnda yo'q narsani
    LLM bila olmaydi. Formada ham, matnda ham bo'lmasa, to'g'ri javob: null."""
    low, out = row.text.lower(), {"crash": row.crash, "fire": row.fire}
    seen = agent.numbers(low) | {int(n) * 1000 for n in re.findall(r"(\d+) ?k\b", low)}          # "114K" ham son
    low = re.sub(r"mileage was (unknown|unavailable|not available)", "", low)                 # masofa aytilmagan
    for name, value, hint in (("speed_mph", row.speed, r"mph|miles per hour"),
                              ("mileage", row.miles, r"mile|odometer")):
        if value and value in seen:
            out[name] = value
        elif not value and not re.search(hint, low):
            out[name] = None
    return out


def exam_rows(n: int, seed: int = 7) -> pd.DataFrame:
    """Imtihon shikoyatlari: 2025-yildan keyingilar (LLM'ni o'rgatishda ishlatilmagan). Avariya va yong'in kam
    uchraydi, sonlar esa asosan telefon orqali kelganlarda bor: shuning uchun ularni ataylab ko'proq olamiz.
    seed=7 imtihonning o'zi. Boshqa son mashq to'plamini beradi: promptni o'shanda tuzatamiz."""
    df = load()
    df = df[(df.month >= params()["tune"]["until"]) & (df.teams.str.len() > 0)]
    if seed != 7:
        df = df[~df.id.isin(exam_rows(n).id)]                        # imtihon savollari mashqqa tushmasin
    parts = [df[df.crash], df[df.fire], df[(df.source == "phone") & (df.miles > 0)], df]
    picked = pd.concat([part.sample(n // 4, random_state=seed) for part in parts])
    return picked.drop_duplicates("id")


def classic_model(rows: pd.DataFrame) -> float:
    """Raqib: MLOps qismidagi oddiy model ham xuddi shu shikoyatlarda jamoani topadi. U ham imtihon oylarini
    ko'rmagan bo'lishi kerak, shuning uchun uni shu yerda, faqat eski shikoyatlardan qaytadan o'rgatamiz."""
    df = load()
    past = df[(df.month < params()["tune"]["until"]) & (df.teams.str.len() == 1)]
    return float(hits(build_model(params()["train"]).fit(past.text, past.teams.str[0]), rows).mean())


def extract_exam(n: int = 200, seed: int = 7) -> tuple[dict, list]:
    table = exam_rows(n, seed)
    rows = list(table.itertuples())

    def one(row):
        try:
            facts, reply = extract.extract(row.text)
            return facts.model_dump(), reply
        except llm.LLMError as e:
            return {"error": str(e)}, llm.Reply("")

    with ThreadPoolExecutor(4) as pool:
        answers = list(pool.map(one, rows))
    marks: dict[str, list[bool]] = {}
    mistakes = []
    for row, (facts, _) in zip(rows, answers, strict=True):
        good = {name: facts.get(name, "yo'q") == value for name, value in truth(row).items()}
        good["team"] = facts.get("team") in row.teams
        for name, ok in good.items():
            marks.setdefault(name, []).append(ok)
        if not all(good.values()):
            mistakes.append({"id": row.id, "wrong": [k for k, ok in good.items() if not ok], "llm": facts,
                             "form": truth(row) | {"team": row.teams}, "text": row.text})
    seconds = [r.seconds for _, r in answers if r.seconds]
    return {name: float(np.mean(ok)) for name, ok in marks.items()} | {
        "team_classic": classic_model(table), "seconds": float(np.median(seconds)) if seconds else 0.0,
        "input_tokens": float(np.mean([r.input_tokens for _, r in answers]))}, mistakes


def search_exam() -> tuple[dict, list]:
    """Topilgan 8 ta shikoyatdan nechtasi haqiqatan shu mavzuda? Uch xil qidiruvni solishtiramiz."""
    scores, mistakes = {}, []
    with connect() as conn:
        for how in ("meaning", "words", "both"):
            marks = []
            for q in questions("search"):
                found = rag.search(conn, q["question"], how)
                good = [q["team"] in d["teams"] if "team" in q else bool(re.search(q["pattern"], d["text"].lower()))
                        for d in found]
                marks.append(np.mean(good) if good else 0.0)
                if marks[-1] < 0.5:
                    mistakes.append({"how": how, "question": q["question"], "precision": marks[-1]})
            scores[how] = float(np.mean(marks))
    return scores, mistakes


def judge(text: str, statement: str) -> bool:
    """Hakam: gap shikoyatda haqiqatan aytilganmi?"""
    words = extract.prompt("judge").replace("{text}", text).replace("{statement}", statement)
    return llm.fill([{"role": "user", "content": words}], "judge", Verdict)[0].supported


def judge_exam(n: int = 100) -> tuple[dict, list]:
    """Hakamni ham imtihon qilamiz: javobi bizga aniq ma'lum bo'lgan rost va yolg'on gaplar beramiz."""
    df = load()
    df = df[(df.source == "phone") & (df.miles > 0) & (df.month >= params()["tune"]["until"])]
    df = df[[row.miles in agent.numbers(row.text) for row in df.itertuples()]].sample(n // 2, random_state=7)
    other = df.sample(frac=1, random_state=8)                        # yolg'on gap uchun: boshqa shikoyatning raqami
    cases = []
    for row, wrong in zip(df.itertuples(), other.itertuples(), strict=True):
        miles = "The failure happened at about {0.miles:,} miles."
        car = "The owner complains about a {0.year} {0.make} {0.model}."
        cases += [(row, miles.format(row), True), (row, car.format(row), True)]
        if wrong.miles != row.miles:
            cases.append((row, miles.format(wrong), False))
        if wrong.model != row.model:
            cases.append((row, car.format(wrong), False))
    with ThreadPoolExecutor(4) as pool:
        said = list(pool.map(lambda c: judge(c[0].text, c[1]), cases))
    right = [s == c[2] for s, c in zip(said, cases, strict=True)]
    mistakes = [{"statement": c[1], "truth": c[2], "judge": s, "text": c[0].text}
                for s, c, ok in zip(said, cases, right, strict=True) if not ok]
    return {"accuracy": float(np.mean(right)),
            "lies_missed": float(np.mean([s for s, c in zip(said, cases, strict=True) if not c[2]])),
            "truths_refused": float(np.mean([not s for s, c in zip(said, cases, strict=True) if c[2]]))}, mistakes


def ask_exam() -> tuple[dict, list]:
    right, kept, dropped, supported, mistakes = [], 0, 0, [], []
    with connect() as conn:
        for q in questions("ask"):
            try:
                got = rag.ask(conn, q["question"], model=q.get("model"))
            except llm.LLMError as e:
                got = {"status": f"failed: {e}", "claims": [], "dropped": 0}
            right.append(got["status"] == q["expect"])
            kept, dropped = kept + len(got["claims"]), dropped + got["dropped"]
            for c in got["claims"]:
                text = conn.execute("SELECT text FROM complaints WHERE id = %s", (c["complaint"],)).fetchone()[0]
                supported.append(judge(text, c["says"]))
                if not supported[-1]:
                    mistakes.append({"question": q["question"], "says": c["says"], "quote": c["quote"],
                                     "text": text})
            if not right[-1]:
                mistakes.append({"question": q["question"], "expect": q["expect"], "got": got["status"]})
    return {"right_outcome": float(np.mean(right)), "quotes_real": kept / max(1, kept + dropped),
            "supported": float(np.mean(supported)) if supported else 0.0, "claims": float(kept)}, mistakes


def agent_exam() -> tuple[dict, list]:
    right, proven, mistakes = [], [], []
    with connect() as conn:
        for q in questions("agent"):
            fact = agent.TOOLS[q["tool"]][0](conn, **q["filters"])  # to'g'ri javob: asbobni o'zimiz ishlatamiz
            number = fact.get("complaints", fact.get("complaints_in_it"))    # count yoki by_month: eng katta oy
            try:
                got = agent.run(conn, q["question"])
            except llm.LLMError as e:
                got = {"answer": f"failed: {e}", "numbers_proven": False, "tools": []}
            right.append(number in agent.numbers(got["answer"]))
            proven.append(got["numbers_proven"])
            if not right[-1]:
                mistakes.append({"question": q["question"], "truth": number, **got})
    return {"right_number": float(np.mean(right)), "numbers_proven": float(np.mean(proven))}, mistakes


EXAMS = {"extract": extract_exam, "search": search_exam, "judge": judge_exam, "ask": ask_exam, "agent": agent_exam}


def main(name: str, *size: str) -> bool:
    """Bitta imtihon: ball, xatolar ro'yxati, MLflow'dagi yozuv va chegaradan o'tdimi?"""
    mlflow.set_experiment(os.environ["MLFLOW_EXPERIMENT_NAME"])     # izlar shu bo'limga, ballar boshqasiga
    scores, mistakes = EXAMS[name](*map(int, size))
    report = DATA / "exams" / f"{name}.jsonl"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(json.dumps(m, ensure_ascii=False, default=str) for m in mistakes), encoding="utf-8")
    used = os.getenv("LLM_EXTRACT_PROMPT", name) if name == "extract" else name      # qaysi prompt bilan?
    mlflow.set_experiment("defect-llm-exams")
    with mlflow.start_run(run_name=name):
        mlflow.log_params({"exam": name, "model": llm.settings()["chat_model"], "prompt": used})
        mlflow.log_metrics(scores)
        mlflow.log_artifact(str(report))
        if name != "search":                                         # qidiruvda prompt yo'q
            mlflow.log_text(extract.prompt(used), "prompt.txt")
    failed = [f"{k} {scores[k]:.2f} < {low}" for k, low in params()["exams"][name].items() if scores[k] < low]
    print(f"[exam] {name}: " + ", ".join(f"{k} {v:.2f}" for k, v in scores.items()))
    print(f"[exam] {len(mistakes)} ta xato -> {report}" + (f"  YIQILDI: {failed}" if failed else "  O'TDI"))
    return not failed


if __name__ == "__main__":
    chosen = list(EXAMS) if sys.argv[1] == "all" else [sys.argv[1]]
    results = [main(each, *sys.argv[2:]) for each in chosen]
    sys.exit(0 if all(results) else 1)
