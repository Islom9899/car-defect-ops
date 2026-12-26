"""MODEL: shikoyat matnini o'qib, uni qaysi jamoaga yuborish kerakligini aytadi.

    python -m defect.train             # birinchi model (qaysi oygacha: params.yaml da)
    python -m defect.train 2024-06     # 2024-06 gacha bo'lgan shikoyatlardan o'rganadi, 2024-06 da sinaladi

Sinov HAR DOIM keyingi oyda o'tadi. Aralashtirib bo'lsak, model "kelajak"dan ko'chirib olgan bo'lardi.
"""
import hashlib
import sys

import mlflow
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline, make_pipeline

from defect import registry
from defect.config import CSV, params
from defect.data import load


def build_model(p: dict) -> Pipeline:
    """Ikki qadam: matn -> so'zlar jadvali (TF-IDF) -> har jamoa uchun ehtimol (logistik regressiya).
    max_features ataylab yo'q: chegarada soni teng so'zlardan qaysi biri qolishi protsessorga bog'liq ekan."""
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=p["min_df"], sublinear_tf=True, strip_accents="unicode"),
        LogisticRegression(alpha=p["alpha"], class_weight="balanced", max_iter=1000))


def hits(model, df: pd.DataFrame) -> np.ndarray:
    """Har shikoyat uchun True/False: model aytgan jamoa egasi belgilagan jamoalar orasida bormi?"""
    return np.array([team in teams for team, teams in zip(model.predict(df.text), df.teams, strict=True)])


def measure(model, df: pd.DataFrame) -> dict[str, float]:
    ok, one = hits(model, df), df[df.teams.str.len() == 1]
    share = ok.mean()
    return {
        "accuracy": share,                                                    # nechtasi to'g'ri jamoaga ketdi
        "plus_minus": 1.96 * np.sqrt(share * (1 - share) / len(df)),  # shikoyat kam bo'lsa, raqam shuncha tebranadi
        "macro_f1": f1_score(one.teams.str[0], model.predict(one.text), average="macro"),  # hamma jamoa teng ovozda
        "baseline": df.teams.map(lambda t: "engine" in t).mean(),             # modelsiz: hammasini "engine" desak
    }


def shares(model, df: pd.DataFrame) -> dict[str, float]:
    """Model shikoyatlarni jamoalarga qanday ulushda taqsimlayapti?"""
    return pd.Series(model.predict(df.text)).value_counts(normalize=True).round(4).to_dict()


def train(month: str) -> tuple[str, float]:
    """Modelni o'rgatadi, sinaydi va MLflow'ga yozadi. Qaytaradi: versiya raqami va aniqligi."""
    p, df = params()["train"], load()
    df = df[df.teams.str.len() > 0]                                  # egasi qismni belgilagan shikoyatlar
    past, test = df[df.month < month], df[df.month == month]
    sure = past[past.teams.str.len() == 1]                           # bitta jamoasi aniq bo'lganlardan o'rganamiz
    mlflow.set_experiment("defect-train")
    with mlflow.start_run(run_name=f"train {month}"):
        model = build_model(p).fit(sure.text, sure.teams.str[0])
        words = model[0]                                             # so'z -> ustun raqami lug'ati (60-120 ming)
        words.vocabulary_ = {w: int(i) for w, i in words.vocabulary_.items()}    # oddiy son: tezroq saqlanadi
        scores = measure(model, test)
        data_id = hashlib.sha256(CSV.read_bytes()).hexdigest()[:12]              # qaysi CSV'dan o'rgandi?
        mlflow.log_params({**p, "month": month, "n_train": len(sure), "n_test": len(test), "data_id": data_id})
        mlflow.log_metrics(scores)
        mlflow.log_dict(shares(model, past.tail(8000)), "reference.json")     # oxirgi ~12 oy: drift etaloni
        info = mlflow.sklearn.log_model(model, name="model", registered_model_name=p["model_name"])
    print(f"[train] {month}: {len(sure):,} ta shikoyatdan o'rgandi, {len(test)} tasida sinaldi: "
          + ", ".join(f"{k} {v:.3f}" for k, v in scores.items()))
    return str(info.registered_model_version), scores["accuracy"]


if __name__ == "__main__":
    asked = sys.argv[1] if len(sys.argv) > 1 else params()["train"]["first_test_month"]
    version, accuracy = train(asked)
    if registry.version_of("champion") is None:                      # birinchi model: solishtiradigan raqib yo'q
        registry.gate(version, accuracy, None, "birinchi model")
