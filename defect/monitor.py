"""MONTHLY CHECK: a new month of complaints has arrived. Is the model still good? What changed in the world?

    python -m defect.monitor 2023-01 2026-11      # month after month, as if time were passing
    python -m defect.monitor check 2026-12        # one month, step 1: check  (Airflow calls these two)
    python -m defect.monitor retrain 2026-12      # step 2: retrain if there is a reason

Three measurements a month: accuracy, PSI (did the mix of predictions change), new words (is there a new problem).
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
    """Distance between two mixes (Population Stability Index). 0 = the same, above 0.2 = a serious change."""
    a = np.array([old.get(t, 0) for t in TEAMS]) + 0.001             # avoids division by zero
    b = np.array([new.get(t, 0) for t in TEAMS]) + 0.001
    return float(((b - a) * np.log(b / a)).sum())


def new_words(past: pd.DataFrame, now: pd.DataFrame, top: int = 5) -> list[str]:
    """Words used far more often this month than in the year before: the first sign of a new defect."""
    counter = CountVectorizer(binary=True, min_df=5, stop_words="english",
                              token_pattern=r"\b[a-z][a-z0-9]{2,}\b")  # noqa: S106 (not a password, a word pattern)
    table = counter.fit_transform(pd.concat([past.text, now.text]))  # row: complaint, column: word, cell: yes/no
    before = np.asarray(table[:len(past)].sum(axis=0)).ravel()
    after = np.asarray(table[len(past):].sum(axis=0)).ravel()
    usual = (before + 1) * len(now) / len(past)                      # how many a usual month would have
    ratio = after / usual
    loud = (ratio >= params()["monitor"]["word_ratio"]) & (after >= max(10, len(now) * 0.012))
    words = counter.get_feature_names_out()
    order = sorted(np.flatnonzero(loud), key=lambda i: -(after[i] - usual[i]))
    return [f"{words[i]} {after[i]} (x{ratio[i]:.0f})" for i in order if words[i] not in CALENDAR][:top]


def check(month: str) -> dict:
    """Step 1: tests the present model on the new month. If reasons is not empty, the model is out of date."""
    limits, df, version = params()["monitor"], load(), registry.version_of("champion")
    if version is None:
        raise SystemExit("No model yet. First run: python -m defect.train")
    learned_until, usual = registry.passport(version)
    if learned_until > month:                                       # a model must not be tested on data it has seen
        raise SystemExit(f"v{version} learned up to {learned_until}: it has already seen {month}.")
    now, year_ago = df[df.month == month], f"{int(month[:4]) - 1}{month[4:]}"
    if now.empty:
        raise SystemExit(f"No complaints for {month}. First run: python -m defect.data {month}")
    model, known = registry.load(version), now[now.teams.str.len() > 0]        # measured where the answer is known
    row = {"month": month, "n": len(now), "accuracy": round(float(hits(model, known).mean()), 3),
           "psi": round(psi(usual, shares(model, now)), 3), "model": f"v{version}"}
    low, moved = row["accuracy"] < limits["min_accuracy"], row["psi"] > limits["max_psi"]
    row["reasons"] = ", ".join(why for why, yes in (("accuracy low", low), ("mix changed", moved)) if yes)
    row["action"] = "checked" if row["reasons"] else "no change"
    row["new_words"] = ", ".join(new_words(df[(df.month >= year_ago) & (df.month < month)], now))
    return save(row)


def retrain(month: str) -> dict | None:
    """Step 2: if there is a reason, trains a new model and compares both on EXACTLY the same month."""
    table = pd.read_csv(MONTHS_CSV, keep_default_na=False)
    row = table[table.month == month].iloc[0].to_dict()
    if not row["reasons"]:
        return None
    version, accuracy = train(month)
    better = registry.gate(version, round(accuracy, 3), row["accuracy"], f"{month}: {row['reasons']}")
    row["action"] = f"v{version} went live" if better else f"v{version} refused"
    return save(row)


def save(row: dict) -> dict:
    """Writes the result to data/months.csv, and to Postgres if it is running (Grafana draws it)."""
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
        pass                                                         # database is off: the CSV is enough
    print(f"{row['month']}  n={row['n']:<5} accuracy {row['accuracy']:.3f}  psi {row['psi']:.3f}  {row['model']:<4}"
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
        print(f"{last}: no reason to retrain, the model stays")
        sys.exit(99)                                             # Airflow shows 99 as "skipped"
