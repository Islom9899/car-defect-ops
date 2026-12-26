"""MODEL: reads a complaint and says which team should get it.

    python -m defect.train             # first model (its month is in params.yaml)
    python -m defect.train 2024-06     # learns from complaints before 2024-06, is tested on 2024-06

The test is ALWAYS the following month. With shuffled data the model could copy from "the future".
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
    """Two steps: text -> word table (TF-IDF) -> probability of each team (logistic regression).
    No max_features on purpose: which of the equally frequent words survive the cut depends on the processor."""
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=p["min_df"], sublinear_tf=True, strip_accents="unicode"),
        LogisticRegression(alpha=p["alpha"], class_weight="balanced", max_iter=1000))


def hits(model, df: pd.DataFrame) -> np.ndarray:
    """True/False per complaint: is the predicted team among the teams the owner marked?"""
    return np.array([team in teams for team, teams in zip(model.predict(df.text), df.teams, strict=True)])


def measure(model, df: pd.DataFrame) -> dict[str, float]:
    ok, one = hits(model, df), df[df.teams.str.len() == 1]
    share = ok.mean()
    return {
        "accuracy": share,                                                    # share sent to a right team
        "plus_minus": 1.96 * np.sqrt(share * (1 - share) / len(df)),  # sampling error: fewer complaints, wider
        "macro_f1": f1_score(one.teams.str[0], model.predict(one.text), average="macro"),  # all teams count equally
        "baseline": df.teams.map(lambda t: "engine" in t).mean(),             # no model: always say "engine"
    }


def shares(model, df: pd.DataFrame) -> dict[str, float]:
    """How does the model split the complaints between the teams?"""
    return pd.Series(model.predict(df.text)).value_counts(normalize=True).round(4).to_dict()


def train(month: str) -> tuple[str, float]:
    """Trains a model, tests it and logs it to MLflow. Returns the version number and the accuracy."""
    p, df = params()["train"], load()
    df = df[df.teams.str.len() > 0]                                  # complaints with a marked component
    past, test = df[df.month < month], df[df.month == month]
    sure = past[past.teams.str.len() == 1]                           # learn only where the team is unambiguous
    mlflow.set_experiment("defect-train")
    with mlflow.start_run(run_name=f"train {month}"):
        model = build_model(p).fit(sure.text, sure.teams.str[0])
        words = model[0]                                             # word -> column number, 60 to 120 thousand
        words.vocabulary_ = {w: int(i) for w, i in words.vocabulary_.items()}    # plain int: saves faster
        scores = measure(model, test)
        data_id = hashlib.sha256(CSV.read_bytes()).hexdigest()[:12]              # which CSV did it learn from?
        mlflow.log_params({**p, "month": month, "n_train": len(sure), "n_test": len(test), "data_id": data_id})
        mlflow.log_metrics(scores)
        mlflow.log_dict(shares(model, past.tail(8000)), "reference.json")     # last ~12 months: reference for drift
        info = mlflow.sklearn.log_model(model, name="model", registered_model_name=p["model_name"])
    print(f"[train] {month}: learned from {len(sure):,} complaints, tested on {len(test)}: "
          + ", ".join(f"{k} {v:.3f}" for k, v in scores.items()))
    return str(info.registered_model_version), scores["accuracy"]


if __name__ == "__main__":
    asked = sys.argv[1] if len(sys.argv) > 1 else params()["train"]["first_test_month"]
    version, accuracy = train(asked)
    if registry.version_of("champion") is None:                      # first model: nothing to compare with
        registry.gate(version, accuracy, None, "first model")
