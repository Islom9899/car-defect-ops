"""MODELLAR JAVONI: MLflow'dagi versiyalar va ularning laqablari.

    champion  hozir ishlayotgan model
    previous  undan oldingisi: yangisi yomon chiqsa, shunga qaytamiz

    python -m defect.registry                        # hamma versiyalar
    python -m defect.registry rollback "sababi"      # oldingi modelga qaytish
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
    """Laqab qaysi versiyada turibdi? Hali model yo'q bo'lsa: None."""
    try:
        return str(MlflowClient().get_model_version_by_alias(NAME, alias).version)
    except MlflowException as e:
        if e.error_code in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"):
            return None
        raise                                      # boshqa xato (masalan, server o'chiq) yashirilmaydi


def load(version: str):
    """Modelni xotiraga oladi. MLflow avval faylni diskka yuklaydi (40 MB), o'qib bo'lgach uni o'chiramiz."""
    with tempfile.TemporaryDirectory() as folder:
        return mlflow.sklearn.load_model(f"models:/{NAME}/{version}", dst_path=folder)


def passport(version: str) -> tuple[str, dict[str, float]]:
    """Model pasporti: qaysi oygacha o'rgangan va o'sha davrda jamoalar ulushi qanday bo'lgan?"""
    run_id = MlflowClient().get_model_version(NAME, version).run_id
    month = MlflowClient().get_run(run_id).data.params["month"]
    return month, mlflow.artifacts.load_dict(f"runs:/{run_id}/reference.json")


def promote(version: str, reason: str) -> None:
    """Versiyani champion qiladi. Eskisi o'chmaydi, previous bo'lib qoladi. Kim, qachon, nega: teglarda."""
    client, old = MlflowClient(), version_of("champion")
    if old and old != version:
        client.set_registered_model_alias(NAME, "previous", old)
    client.set_registered_model_alias(NAME, "champion", version)
    client.set_model_version_tag(NAME, version, "promoted_at", datetime.now(UTC).isoformat(timespec="seconds"))
    client.set_model_version_tag(NAME, version, "reason", reason)
    print(f"[registry] v{version} endi champion ({reason})")


def gate(version: str, new: float, old: float | None, reason: str = "") -> bool:
    """DARVOZA: yangi model ishga tushadimi? Ikkala model ham bir xil shikoyatlarda sinalgan bo'lishi shart.
    new, old - yangi va hozirgi modelning aniqligi. Hali champion bo'lmasa, old = None."""
    low = params()["gate"]["min_accuracy"]
    if new < low or (old is not None and new < old):
        print(f"[registry] v{version} o'tmadi: aniqligi {new:.3f}, hozirgisi {old}, eng kami {low}")
        return False
    promote(version, reason or f"aniqlik {new:.3f}")
    return True


def rollback(reason: str) -> str:
    """Oldingi modelga qaytadi. Ikki marta ketma-ket bosilsa, yomon modelga qaytib qolmaymiz."""
    client, bad, good = MlflowClient(), version_of("champion"), version_of("previous")
    if not good or good == bad:
        raise SystemExit("Qaytadigan versiya yo'q.")
    load(good)                                     # avval ochib ko'ramiz: fayli butunmi?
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
        print(f"v{v.version:<3} oy {run.params['month']}  aniqlik {run.metrics['accuracy']:.3f}  "
              f"{names.get(str(v.version), ''):<9} {v.tags.get('rolled_back') or v.tags.get('reason', '')}")


if __name__ == "__main__":
    rollback(sys.argv[2]) if sys.argv[1:2] == ["rollback"] else show()
