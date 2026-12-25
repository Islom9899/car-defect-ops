"""DATA: downloads the NHTSA complaints and builds one clean CSV file.

    python -m defect.data             # zip files (124 MB) -> data/complaints.csv
    python -m defect.data db          # CSV -> Postgres
    python -m defect.data 2026-12     # is this month in the CSV? If not, download again (called by Airflow)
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

# What we need from the 51 source columns: name and position (from 0). VIN, city and dealer columns are close
# to personal data, so we never read them.
FIELDS = {"id": 1, "make": 3, "model": 4, "year": 5, "crash": 6, "fire": 8, "injured": 9, "part": 11,
          "state": 13, "received": 16, "miles": 17, "text": 19, "source": 20, "speed": 31}

# Component marked in the complaint -> the engineering team that answers for it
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
TEAMS = list(dict.fromkeys(TEAM_OF.values()))      # 9 teams, no repeats


def download() -> list[Path]:
    """Downloads the zip files once. Files already on disk are not downloaded again."""
    files = []
    for url in params()["data"]["urls"]:
        path = DATA / "raw" / url.rsplit("/", 1)[-1]
        files.append(path)
        if path.exists():
            continue
        print(f"[data] downloading: {url}")
        path.parent.mkdir(parents=True, exist_ok=True)
        half = path.with_suffix(".part")           # a half-downloaded file must not look like a complete one
        with requests.get(url, stream=True, timeout=60) as r, half.open("wb") as f:
            r.raise_for_status()
            for piece in r.iter_content(1 << 20):
                f.write(piece)
        half.rename(path)
    return files


def read_zip(path: Path, makes: set[str]) -> Iterator[dict]:
    """Reads the text file inside the zip line by line: columns are split by TAB, there is no header line."""
    with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as f:
        for line in io.TextIOWrapper(f, encoding="utf-8", errors="replace", newline="\n"):
            cells = line.rstrip("\r\n").split("\t")
            if cells[FIELDS["make"]] in makes:
                yield {name: cells[i] for name, i in FIELDS.items()}


def clean(rows: pd.DataFrame, until: str) -> pd.DataFrame:
    """Raw lines -> one row per complaint. A complaint with three marked components comes as three lines:
    without merging them, the same text could land in both training and test data."""
    team = rows["part"].str.split(":").str[0].map(TEAM_OF)          # "STRUCTURE:BODY" -> "STRUCTURE" -> "body"
    teams = team.dropna().groupby(rows["id"]).agg(lambda t: "|".join(sorted(set(t))))
    df = rows.drop_duplicates("id").drop(columns="part").set_index("id")
    df["teams"] = teams.reindex(df.index).fillna("")                # empty: the owner chose "UNKNOWN OR OTHER"
    df["received"] = pd.to_datetime(df["received"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
    df["source"] = df["source"].map({"IVOQ": "web", "EVOQ": "phone"}).fillna("letter")
    for col in ("crash", "fire"):
        df[col] = df[col] == "Y"
    for col in ("injured", "miles", "speed", "year"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    df["year"] = df["year"].replace(9999, 0)                        # 9999 = unknown
    df["text"] = df["text"].str.split().str.join(" ").map(redact)   # no extra spaces, no personal data
    enough = df["text"].str.split().str.len() >= params()["data"]["min_words"]
    keep = (df["received"].str[:7] < until) & enough                # the month `until` may not be over yet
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
    print(f"[data] {len(df):,} complaints from {df.received.min()} to {df.received.max()} -> {CSV}")
    return df


def load() -> pd.DataFrame:
    """Reads the CSV. teams becomes a list and a month column is added ("2023-05")."""
    df = pd.read_csv(CSV, keep_default_na=False)
    df["teams"] = [t.split("|") if t else [] for t in df["teams"]]
    df["month"] = df["received"].str[:7]
    return df


def to_postgres(month: str | None = None) -> int:
    """Copies the CSV (or one month of it) into Postgres. Complaints already there are not added twice."""
    cols = ["id", "received", "make", "model", "year", "state", "crash", "fire", "injured", "teams", "text"]
    df = load()
    df = (df[df["month"] == month] if month else df)[cols]
    with connect() as conn, conn.transaction(), conn.cursor() as cur:
        cur.execute(f"CREATE TEMP TABLE new ON COMMIT DROP AS SELECT {', '.join(cols)} FROM complaints LIMIT 0")
        with cur.copy(f"COPY new ({', '.join(cols)}) FROM STDIN") as copy:  # COPY: fastest way for many rows
            for row in df.itertuples(index=False):
                copy.write_row(row)
        added = cur.execute(f"""INSERT INTO complaints ({', '.join(cols)}) SELECT * FROM new
                                ON CONFLICT (id) DO NOTHING""").rowcount
    print(f"[data] {added:,} new complaints added to Postgres")
    return added


def add_month(month: str) -> None:
    """Monthly job: is last month in the CSV? If not, download fresh zip files and rebuild it."""
    if not CSV.exists() or month not in set(load()["month"]):         # a new server has no CSV yet
        for url in params()["data"]["urls"]:
            (DATA / "raw" / url.rsplit("/", 1)[-1]).unlink(missing_ok=True)      # outdated zip
        df = build(until=str(pd.Period(month) + 1))
        if month not in set(df["received"].str[:7]):
            raise SystemExit(f"The source does not have {month} yet, try again later.")
    to_postgres(month)


if __name__ == "__main__":
    asked = sys.argv[1] if len(sys.argv) > 1 else None
    if asked == "db":
        to_postgres()
    elif asked:
        add_month(asked)
    else:
        build()
