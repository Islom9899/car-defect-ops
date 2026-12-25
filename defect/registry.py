"""MODEL REGISTRY: versions in MLflow and their aliases.

    champion  the model in use
    previous  the one before it: we go back to it if the new one turns out bad

    python -m defect.registry                        # all versions
    python -m defect.registry rollback "reason"      # back to the previous model
"""
import sys
import tempfile
from datetime import UTC, datetime

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from defect.config import params

NAME = params()["train"]["model_name"]


def version_of(alias: str) -> str | None:
    """Which version holds this alias? None if there is no model yet."""
    try:
        return str(MlflowClient().get_model_version_by_alias(NAME, alias).version)
    except MlflowException as e:
        if e.error_code in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"):
            return None
        raise                                      # other errors (server down, for example) are not hidden


def load(version: str):
    """Loads a model into memory. MLflow first saves the file to disk (40 MB), we delete it after reading."""
    with tempfile.TemporaryDirectory() as folder:
        return mlflow.sklearn.load_model(f"models:/{NAME}/{version}", dst_path=folder)


def passport(version: str) -> tuple[str, dict[str, float]]:
    """Model passport: up to which month did it learn, and what was the share of each team then?"""
    run_id = MlflowClient().get_model_version(NAME, version).run_id
    month = MlflowClient().get_run(run_id).data.params["month"]
    return month, mlflow.artifacts.load_dict(f"runs:/{run_id}/reference.json")


def promote(version: str, reason: str) -> None:
    """Makes a version the champion. The old one stays as previous. When and why: in the tags."""
    client, old = MlflowClient(), version_of("champion")
    if old and old != version:
        client.set_registered_model_alias(NAME, "previous", old)
    client.set_registered_model_alias(NAME, "champion", version)
    client.set_model_version_tag(NAME, version, "promoted_at", datetime.now(UTC).isoformat(timespec="seconds"))
    client.set_model_version_tag(NAME, version, "reason", reason)
    print(f"[registry] v{version} is now champion ({reason})")


def gate(version: str, new: float, old: float | None, reason: str = "") -> bool:
    """GATE: may the new model go live? Both models must have been tested on the same complaints.
    new, old - accuracy of the new and the present model. old = None when there is no champion yet."""
    low = params()["gate"]["min_accuracy"]
    if new < low or (old is not None and new < old):
        print(f"[registry] v{version} refused: accuracy {new:.3f}, present model {old}, minimum {low}")
        return False
    promote(version, reason or f"accuracy {new:.3f}")
    return True


def rollback(reason: str) -> str:
    """Goes back to the previous model. Calling it twice does not bring the bad one back."""
    client, bad, good = MlflowClient(), version_of("champion"), version_of("previous")
    if not good or good == bad:
        raise SystemExit("There is no version to go back to.")
    load(good)                                     # open it first: is the file intact?
    client.set_registered_model_alias(NAME, "champion", good)
    client.delete_registered_model_alias(NAME, "previous")
    client.set_model_version_tag(NAME, bad, "rolled_back", reason)
    print(f"[registry] v{bad} -> v{good} ({reason})")
    return good


def show() -> None:
    client = MlflowClient()
    names = {str(v): a for a, v in client.get_registered_model(NAME).aliases.items()}
    for v in sorted(client.search_model_versions(f"name = '{NAME}'"), key=lambda v: int(v.version)):
        run = client.get_run(v.run_id).data
        print(f"v{v.version:<3} month {run.params['month']}  accuracy {run.metrics['accuracy']:.3f}  "
              f"{names.get(str(v.version), ''):<9} {v.tags.get('rolled_back') or v.tags.get('reason', '')}")


if __name__ == "__main__":
    rollback(sys.argv[2]) if sys.argv[1:2] == ["rollback"] else show()
