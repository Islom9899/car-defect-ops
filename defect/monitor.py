"""OYLIK NAZORAT: yangi oyning shikoyatlari keldi. Model hali ham yaxshimi? Dunyoda nima o'zgardi?

    python -m defect.monitor 2023-01 2026-11      # oylar ketma-ket, xuddi vaqt o'tayotgandek
    python -m defect.monitor check 2026-12        # bitta oy, 1-qadam: tekshirish  (Airflow shu ikkisini chaqiradi)
    python -m defect.monitor retrain 2026-12      #           2-qadam: kerak bo'lsa, qayta o'rgatish

Har oyda uchta o'lchov: aniqlik, PSI (bashoratlar tarkibi o'zgardimi) va yangi so'zlar (yangi muammo chiqdimi).
"""
import sys

import numpy as np
import pandas as pd
import psycopg
from sklearn.feature_extraction.text import CountVectorizer

from defect import registry
from defect.config import DATA, connect, params
from defect.data import TEAMS, load
from defect.train import hits, shares, train

MONTHS_CSV = DATA / "months.csv"
CALENDAR = {"january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
            "november", "december"}


def psi(old: dict[str, float], new: dict[str, float]) -> float:
    """Ikki tarkib orasidagi farq (Population Stability Index). 0 = bir xil, 0.2 dan yuqori = jiddiy o'zgarish."""
    a = np.array([old.get(t, 0) for t in TEAMS]) + 0.001             # 0 ga bo'lib qo'ymaslik uchun
    b = np.array([new.get(t, 0) for t in TEAMS]) + 0.001
    return float(((b - a) * np.log(b / a)).sum())


def new_words(past: pd.DataFrame, now: pd.DataFrame, top: int = 5) -> list[str]:
    """Shu oyda o'tgan yildagidan keskin ko'p uchragan so'zlar: yangi nuqsonning birinchi belgisi."""
    counter = CountVectorizer(binary=True, min_df=5, stop_words="english",
                              token_pattern=r"\b[a-z][a-z0-9]{2,}\b")  # noqa: S106 (bu parol emas, so'z shakli)
    table = counter.fit_transform(pd.concat([past.text, now.text]))  # qator: shikoyat, ustun: so'z, katak: bor/yo'q
    before = np.asarray(table[:len(past)].sum(axis=0)).ravel()
    after = np.asarray(table[len(past):].sum(axis=0)).ravel()
    usual = (before + 1) * len(now) / len(past)                      # odatdagi oyda nechta bo'lardi
    ratio = after / usual
    loud = (ratio >= params()["monitor"]["word_ratio"]) & (after >= max(10, len(now) * 0.012))
    words = counter.get_feature_names_out()
    order = sorted(np.flatnonzero(loud), key=lambda i: -(after[i] - usual[i]))
    return [f"{words[i]} {after[i]} (x{ratio[i]:.0f})" for i in order if words[i] not in CALENDAR][:top]


def check(month: str) -> dict:
    """1-qadam: hozirgi modelni yangi oyda sinaydi. reasons bo'sh bo'lmasa, model eskirgan."""
    limits, df, version = params()["monitor"], load(), registry.version_of("champion")
    if version is None:
        raise SystemExit("Model hali yo'q. Avval: python -m defect.train")
    learned_until, usual = registry.passport(version)
    if learned_until > month:                                       # kelajakni ko'rgan model bilan sinov halol emas
        raise SystemExit(f"v{version} {learned_until} gacha o'rgangan, {month} oyini u oldindan ko'rgan.")
    now, year_ago = df[df.month == month], f"{int(month[:4]) - 1}{month[4:]}"
    if now.empty:
        raise SystemExit(f"{month} oyi uchun shikoyat yo'q. Avval: python -m defect.data {month}")
    model, known = registry.load(version), now[now.teams.str.len() > 0]        # aniqlik javobi borlarda o'lchanadi
    row = {"month": month, "n": len(now), "accuracy": round(float(hits(model, known).mean()), 3),
           "psi": round(psi(usual, shares(model, now)), 3), "model": f"v{version}"}
    low, moved = row["accuracy"] < limits["min_accuracy"], row["psi"] > limits["max_psi"]
    row["reasons"] = ", ".join(why for why, yes in (("aniqlik past", low), ("tarkib o'zgardi", moved)) if yes)
    row["action"] = "tekshirildi" if row["reasons"] else "o'zgarish yo'q"
    row["new_words"] = ", ".join(new_words(df[(df.month >= year_ago) & (df.month < month)], now))
    return save(row)


def retrain(month: str) -> dict | None:
    """2-qadam: sabab topilgan bo'lsa, yangi model o'rgatadi va hozirgisi bilan AYNAN BIR XIL oyda solishtiradi."""
    table = pd.read_csv(MONTHS_CSV, keep_default_na=False)
    row = table[table.month == month].iloc[0].to_dict()
    if not row["reasons"]:
        return None
    version, accuracy = train(month)
    better = registry.gate(version, round(accuracy, 3), row["accuracy"], f"{month}: {row['reasons']}")
    row["action"] = f"v{version} ishga tushdi" if better else f"v{version} rad etildi"
    return save(row)


def save(row: dict) -> dict:
    """Natijani data/months.csv ga, baza ishlab turgan bo'lsa Postgres'ga ham yozadi (Grafana shuni chizadi)."""
    old = pd.read_csv(MONTHS_CSV, keep_default_na=False) if MONTHS_CSV.exists() else pd.DataFrame(columns=list(row))
    table = pd.concat([old[old.month != row["month"]], pd.DataFrame([row])]) if len(old) else pd.DataFrame([row])
    table.sort_values("month").to_csv(MONTHS_CSV, index=False)
    try:
        with connect() as conn:
            conn.execute("DELETE FROM months WHERE month = to_date(%(month)s, 'YYYY-MM')", row)
            conn.execute("""INSERT INTO months (month, n, accuracy, psi, model, reasons, action, new_words)
                            VALUES (to_date(%(month)s, 'YYYY-MM'), %(n)s, %(accuracy)s, %(psi)s, %(model)s,
                                    %(reasons)s, %(action)s, %(new_words)s)""", row)
    except psycopg.OperationalError:
        pass                                                         # baza yoqilmagan: CSV yetarli
    print(f"{row['month']}  n={row['n']:<5} aniqlik {row['accuracy']:.3f}  psi {row['psi']:.3f}  {row['model']:<4}"
          f" {row['action']:<18} {row['new_words']}")
    return row


def run_month(month: str) -> dict:
    row = check(month)
    return retrain(month) or row


if __name__ == "__main__":
    first, last = sys.argv[1], sys.argv[-1]
    if first == "check":
        check(last)
    elif first != "retrain":
        for each in pd.period_range(first, last, freq="M"):
            run_month(str(each))
    elif retrain(last) is None:
        print(f"{last}: sabab yo'q, model almashmaydi")
        sys.exit(99)                                             # Airflow 99 ni "o'tkazib yuborildi" deb ko'rsatadi
