"""LLM, 2-ISH: savolga shikoyatlardan iqtibos keltirib javob berish (RAG: avval qidir, keyin javob ber).

    python -m defect.rag index                   # shikoyatlarga vektor qo'yadi (bir marta, keyin faqat yangilariga)
    python -m defect.rag "What do owners say about the ICCU?" model="IONIQ 5" since=2026-01

Yo'li: savol -> qidiruv (ma'no + so'z) -> eng yaqin 8 ta shikoyat -> LLM -> har iqtibosni tekshirish -> javob
"""
import sys

import mlflow
from pydantic import BaseModel

from defect import llm
from defect.config import connect, params
from defect.extract import prompt
from defect.guard import has_quote, is_attack

# Filtrlar: berilmagani (NULL) hisobga olinmaydi. Qiymatlar SQL matniga yopishtirilmaydi, alohida yuboriladi:
# shuning uchun foydalanuvchi savol orqali bazaga buyruq bera olmaydi (SQL injection).
FILTERS = """(%(make)s::text IS NULL OR make = upper(%(make)s))
  AND (%(model)s::text IS NULL OR model = upper(%(model)s))
  AND (%(model_year)s::int IS NULL OR year = %(model_year)s)
  AND (%(team)s::text IS NULL OR %(team)s = ANY(teams))
  AND (%(since)s::text IS NULL OR received >= to_date(%(since)s, 'YYYY-MM'))
  AND (%(until)s::text IS NULL OR received < to_date(%(until)s, 'YYYY-MM') + interval '1 month')
  AND (%(word)s::text IS NULL OR words @@ plainto_tsquery('english', %(word)s))"""
NAMES = ("make", "model", "model_year", "team", "since", "until", "word")
MONTH = r"^\d{4}-(0[1-9]|1[0-2])$"              # since va until shu shaklda: "2026-13" bazagacha yetib bormasin

BY_MEANING = f"""SELECT id FROM complaints WHERE embedding IS NOT NULL AND {FILTERS}
ORDER BY embedding <=> %(vector)s LIMIT 50"""
# So'z qancha kam xatda uchrasa, bahosi shuncha katta: "P0017" kerakli xatni ajratadi, "car" esa yo'q. Ballar teng
# bo'lsa, qisqa xat oldinda turadi. Bu BM25 degan mashhur usulning soddasi.
BY_WORDS = f"""WITH hits AS (
  SELECT word, id, length(text) AS size
  FROM unnest(tsvector_to_array(to_tsvector('english', %(question)s))) AS word
  JOIN complaints ON words @@ plainto_tsquery('simple', word)
  WHERE embedding IS NOT NULL AND {FILTERS}),
prices AS (
  SELECT word, ln((SELECT count(DISTINCT id) FROM hits)::float / count(*)) AS price FROM hits GROUP BY word)
SELECT id FROM hits JOIN prices USING (word)
GROUP BY id, size ORDER BY sum(price) DESC, size, id LIMIT 50"""


def values(filters: dict) -> dict:
    """SQL uchun hamma filtr nomi kerak: berilmaganlari NULL bo'ladi."""
    return {name: filters.get(name) or None for name in NAMES}


class Claim(BaseModel):
    complaint: int      # shikoyat raqami
    quote: str          # shikoyatdan ko'chirilgan so'zlar
    says: str           # egasi nima deyapti, bitta gap


class Claims(BaseModel):
    claims: list[Claim]


def index(batch: int = 64) -> int:
    """Vektori yo'q shikoyatlarga vektor qo'yadi. Vaqt ketadigan ish, shuning uchun faqat so'nggi yillar olinadi."""
    cfg, done = params()["rag"], 0
    with connect() as conn:
        while rows := conn.execute(
                """SELECT id, text FROM complaints WHERE embedding IS NULL AND received >= to_date(%s, 'YYYY-MM')
                   ORDER BY id LIMIT %s""", (cfg["since"], batch)).fetchall():
            vectors = llm.embed([cfg["document_prefix"] + text for _, text in rows])
            with conn.transaction(), conn.cursor() as cur:
                cur.executemany("UPDATE complaints SET embedding = %s WHERE id = %s",
                                [(v, r[0]) for v, r in zip(vectors, rows, strict=True)])
            done += len(rows)
            if done % 1024 == 0:
                print(f"[rag] {done:,} ta shikoyat tayyor")
    print(f"[rag] jami {done:,} ta shikoyatga vektor qo'yildi")
    return done


@mlflow.trace(span_type="RETRIEVER")
def search(conn, question: str, how: str = "both", k: int | None = None, **filters) -> list[dict]:
    """Savolga eng yaqin shikoyatlar. how: "meaning" (vektor), "words" (so'z) yoki "both" (ikkalasi birga).
    Birlashtirish oddiy: har ro'yxatdagi o'rni qancha yuqori bo'lsa, shuncha ko'p ball (RRF usuli)."""
    cfg = params()["rag"]
    args = values(filters) | {"question": question}
    lists = []
    if how in ("meaning", "both"):
        vector = llm.embed([cfg["query_prefix"] + question])[0]
        lists.append(conn.execute(BY_MEANING, args | {"vector": vector}).fetchall())
    if how in ("words", "both"):
        lists.append(conn.execute(BY_WORDS, args).fetchall())
    points: dict[int, float] = {}
    for found in lists:
        for place, (complaint_id,) in enumerate(found):
            points[complaint_id] = points.get(complaint_id, 0) + 1 / (60 + place)
    best = sorted(points, key=points.get, reverse=True)[:k or cfg["top_k"]]
    rows = conn.execute("""SELECT id, received, make, model, year, teams, text FROM complaints
                           WHERE id = ANY(%s) ORDER BY array_position(%s, id)""", (best, best)).fetchall()
    keys = ("id", "received", "make", "model", "year", "teams", "text")
    return [dict(zip(keys, r, strict=True)) for r in rows]


@mlflow.trace(span_type="CHAIN")
def ask(conn, question: str, **filters) -> dict:
    """Javob: iqtibosi tekshirilgan gaplar. Iqtibos shikoyatda so'zma-so'z topilmasa, gap tashlab yuboriladi."""
    if is_attack(question):
        return {"status": "blocked", "claims": [], "dropped": 0}
    found = {d["id"]: d for d in search(conn, question, **filters)}
    safe = [d for d in found.values() if not is_attack(d["text"])]  # ichida "buyruq" bor shikoyat LLM'ga berilmaydi
    paper = '<complaint number="{id}">{year} {make} {model}. {text}</complaint>'
    papers = "\n".join(paper.format(**d) for d in safe)
    answer, reply = llm.fill([{"role": "system", "content": prompt("ask")},
                              {"role": "user", "content": f"{papers}\n\nQuestion: {question}"}], "ask", Claims)
    proven = [c for c in answer.claims if c.complaint in found and has_quote(c.quote, found[c.complaint]["text"])]
    return {
        "status": "answered" if proven else "unknown",
        "claims": [c.model_dump() | {k: str(found[c.complaint][k]) for k in ("received", "make", "model", "year")}
                   for c in proven],
        "dropped": len(answer.claims) - len(proven),                 # isbotsiz bo'lgani uchun ko'rsatilmagan gaplar
        "seconds": round(reply.seconds, 1), "tokens": reply.input_tokens + reply.output_tokens,
    }


if __name__ == "__main__":
    if sys.argv[1:] == ["index"]:
        index()
    else:
        with connect() as db:
            result = ask(db, sys.argv[1], **dict(a.split("=", 1) for a in sys.argv[2:]))
        for claim in result.pop("claims"):
            print('- {says}\n    "{quote}"  [{complaint}, {received}, {model}]'.format(**claim))
        print(result)
