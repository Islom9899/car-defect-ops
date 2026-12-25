"""MA'LUMOT: NHTSA shikoyatlarini yuklab oladi va bitta toza CSV fayl yasaydi.

    python -m defect.data             # zip fayllar (124 MB) -> data/complaints.csv
    python -m defect.data db          # CSV -> Postgres
    python -m defect.data 2026-12     # shu oy CSV'da bormi? Yo'q bo'lsa, yangi fayl yuklaydi (Airflow chaqiradi)
"""
import io
import sys
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import requests

from defect.config import CSV, DATA, connect, params
from defect.guard import redact

# Manbadagi 51 ta ustundan bizga kerakligi: nomi va o'rni (0 dan sanaladi). VIN, shahar va diler ustunlari
# shaxsiy ma'lumotga yaqin, shuning uchun ularni umuman olmaymiz.
FIELDS = {"id": 1, "make": 3, "model": 4, "year": 5, "crash": 6, "fire": 8, "injured": 9, "part": 11,
          "state": 13, "received": 16, "miles": 17, "text": 19, "source": 20, "speed": 31}

# Shikoyatda belgilangan qism -> shu qism uchun javob beradigan muhandislar jamoasi
TEAM_OF = {
    "ENGINE": "engine", "ENGINE AND ENGINE COOLING": "engine",
    "FUEL/PROPULSION SYSTEM": "fuel", "FUEL SYSTEM, GASOLINE": "fuel", "FUEL SYSTEM, DIESEL": "fuel",
    "FUEL SYSTEM, OTHER": "fuel", "HYBRID PROPULSION SYSTEM": "fuel",
    "ELECTRICAL SYSTEM": "electrical", "EXTERIOR LIGHTING": "electrical", "INTERIOR LIGHTING": "electrical",
    "COMMUNICATION": "electrical", "COMMUNICATIONS": "electrical",
    "POWER TRAIN": "powertrain", "VEHICLE SPEED CONTROL": "powertrain",
    "SERVICE BRAKES": "brakes", "SERVICE BRAKES, HYDRAULIC": "brakes", "SERVICE BRAKES, AIR": "brakes",
    "PARKING BRAKE": "brakes", "ELECTRONIC STABILITY CONTROL (ESC)": "brakes", "TRACTION CONTROL SYSTEM": "brakes",
    "STEERING": "chassis", "SUSPENSION": "chassis", "WHEELS": "chassis", "TIRES": "chassis",
    "TRAILER HITCHES": "chassis",
    "AIR BAGS": "restraint", "SEAT BELTS": "restraint", "SEATS": "restraint", "CHILD SEAT": "restraint",
    "STRUCTURE": "body", "VISIBILITY": "body", "VISIBILITY/WIPER": "body", "LATCHES/LOCKS/LINKAGES": "body",
    "FORWARD COLLISION AVOIDANCE": "adas", "LANE DEPARTURE": "adas", "BACK OVER PREVENTION": "adas",
}
TEAMS = list(dict.fromkeys(TEAM_OF.values()))      # 9 ta jamoa, takrorsiz


def download() -> list[Path]:
    """Zip fayllarni bir marta yuklaydi. Diskda bor bo'lsa, qayta yuklamaydi."""
    files = []
    for url in params()["data"]["urls"]:
        path = DATA / "raw" / url.rsplit("/", 1)[-1]
        files.append(path)
        if path.exists():
            continue
        print(f"[data] yuklanmoqda: {url}")
        path.parent.mkdir(parents=True, exist_ok=True)
        half = path.with_suffix(".part")           # yarim yuklangan fayl to'liq fayl bo'lib ko'rinmasin
        with requests.get(url, stream=True, timeout=60) as r, half.open("wb") as f:
            r.raise_for_status()
            for piece in r.iter_content(1 << 20):
                f.write(piece)
        half.rename(path)
    return files


def read_zip(path: Path, makes: set[str]) -> Iterator[dict]:
    """Zip ichidagi matn faylni qatorma-qator o'qiydi: ustunlar TAB bilan ajratilgan, sarlavha qatori yo'q."""
    with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as f:
        for line in io.TextIOWrapper(f, encoding="utf-8", errors="replace", newline="\n"):
            cells = line.rstrip("\r\n").split("\t")
            if cells[FIELDS["make"]] in makes:
                yield {name: cells[i] for name, i in FIELDS.items()}


def clean(rows: pd.DataFrame, until: str) -> pd.DataFrame:
    """Xom qatorlar -> bitta shikoyat bitta qatorda. Shikoyatda uchta qism belgilangan bo'lsa, manbada u uch
    qator bo'lib keladi: yig'masak, bitta matn ham o'rgatishga, ham sinovga tushib qoladi."""
    team = rows["part"].str.split(":").str[0].map(TEAM_OF)          # "STRUCTURE:BODY" -> "STRUCTURE" -> "body"
    teams = team.dropna().groupby(rows["id"]).agg(lambda t: "|".join(sorted(set(t))))
    df = rows.drop_duplicates("id").drop(columns="part").set_index("id")
    df["teams"] = teams.reindex(df.index).fillna("")                # bo'sh: egasi "UNKNOWN OR OTHER" ni belgilagan
    df["received"] = pd.to_datetime(df["received"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
    df["source"] = df["source"].map({"IVOQ": "web", "EVOQ": "phone"}).fillna("letter")
    for col in ("crash", "fire"):
        df[col] = df[col] == "Y"
    for col in ("injured", "miles", "speed", "year"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    df["year"] = df["year"].replace(9999, 0)                        # 9999 = "noma'lum"
    df["text"] = df["text"].str.split().str.join(" ").map(redact)   # ortiqcha bo'shliq va shaxsiy ma'lumotsiz
    enough = df["text"].str.split().str.len() >= params()["data"]["min_words"]
    keep = (df["received"].str[:7] < until) & enough                # until oyi hali tugamagan bo'lishi mumkin
    df = df[keep].drop_duplicates("text").reset_index()
    return df.sort_values(["received", "id"])[
        ["id", "received", "make", "model", "year", "state", "source", "crash", "fire", "injured",
         "miles", "speed", "teams", "text"]]


def build(until: str | None = None) -> pd.DataFrame:
    p = params()["data"]
    rows = pd.DataFrame(row for path in download() for row in read_zip(path, set(p["makes"])))
    df = clean(rows, until or p["until"])
    DATA.mkdir(exist_ok=True)
    df.to_csv(CSV, index=False)
    print(f"[data] {len(df):,} ta shikoyat, {df.received.min()} dan {df.received.max()} gacha -> {CSV}")
    return df


def load() -> pd.DataFrame:
    """CSV'ni o'qiydi. Ikki qulaylik qo'shadi: teams ro'yxat bo'ladi, month ustuni paydo bo'ladi ("2023-05")."""
    df = pd.read_csv(CSV, keep_default_na=False)
    df["teams"] = [t.split("|") if t else [] for t in df["teams"]]
    df["month"] = df["received"].str[:7]
    return df


def to_postgres(month: str | None = None) -> int:
    """CSV'ni (yoki uning bir oyini) bazaga ko'chiradi. Bazada bor shikoyat ikkinchi marta qo'shilmaydi."""
    cols = ["id", "received", "make", "model", "year", "state", "crash", "fire", "injured", "teams", "text"]
    df = load()
    df = (df[df["month"] == month] if month else df)[cols]
    with connect() as conn, conn.transaction(), conn.cursor() as cur:
        cur.execute(f"CREATE TEMP TABLE new ON COMMIT DROP AS SELECT {', '.join(cols)} FROM complaints LIMIT 0")
        with cur.copy(f"COPY new ({', '.join(cols)}) FROM STDIN") as copy:  # COPY: minglab qator uchun eng tez yo'l
            for row in df.itertuples(index=False):
                copy.write_row(row)
        added = cur.execute(f"""INSERT INTO complaints ({', '.join(cols)}) SELECT * FROM new
                                ON CONFLICT (id) DO NOTHING""").rowcount
    print(f"[data] Postgres'ga {added:,} ta yangi shikoyat qo'shildi")
    return added


def add_month(month: str) -> None:
    """Oylik ish: o'tgan oyning shikoyatlari bormi? Yo'q bo'lsa, zip'larni yangidan yuklab, CSV'ni qayta yasaydi."""
    if not CSV.exists() or month not in set(load()["month"]):         # yangi serverda CSV hali yo'q
        for url in params()["data"]["urls"]:
            (DATA / "raw" / url.rsplit("/", 1)[-1]).unlink(missing_ok=True)      # eskirgan zip
        df = build(until=str(pd.Period(month) + 1))
        if month not in set(df["received"].str[:7]):
            raise SystemExit(f"Manbada {month} hali yo'q, keyinroq urinib ko'ramiz.")
    to_postgres(month)


if __name__ == "__main__":
    asked = sys.argv[1] if len(sys.argv) > 1 else None
    if asked == "db":
        to_postgres()
    elif asked:
        add_month(asked)
    else:
        build()
