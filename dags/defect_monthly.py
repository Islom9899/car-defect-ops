"""OYLIK ISH (Apache Airflow 3). Har oyning 1-kuni o'tgan oyning shikoyatlari bilan modelni tekshiradi.

    data ──> check ──> retrain

data     o'tgan oy shikoyatlari bizda bormi? Yo'q bo'lsa, yuklaydi
check    model shu oyda yaxshi ishladimi, yangi nuqson chiqdimi?
retrain  sabab bo'lsa, yangi model o'rgatadi. Sabab bo'lmasa, qadam "skipped" (pushti) bo'lib qoladi

Airflow bu yerda faqat navbatchi: qachon, qaysi tartibda, yiqilsa necha marta. Ishning o'zi defect/ papkasida.
"""
import os
from datetime import datetime, timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, CronDataIntervalTimetable

HOME = os.getenv("DEFECT_HOME", "/app")                               # loyiha papkasi
PYTHON = os.getenv("DEFECT_PYTHON", f"{HOME}/.venv/bin/python")       # loyihaning O'Z Python'i, Airflow'niki emas
MONTH = "{{ data_interval_start.strftime('%Y-%m') }}"                # qaysi oy uchun ishlayapti: "2023-01"


def step(name: str, command: str, **more) -> BashOperator:
    return BashOperator(task_id=name, bash_command=f"{PYTHON} -m defect.{command} {MONTH}", cwd=HOME,
                        append_env=True, env={"PYTHONUNBUFFERED": "1", "PYTHONPATH": ""}, **more)


with DAG(
    dag_id="defect_monthly",
    schedule=CronDataIntervalTimetable("0 3 1 * *", timezone="UTC"),  # har oyning 1-kuni, soat 03:00 da
    start_date=datetime.fromisoformat(os.getenv("DEFECT_START", "2023-01-01")),  # serverda: qaysi oydan davom etsin
    catchup=True,                                                    # o'tgan oylarni ham birma-bir bajarib chiqadi
    max_active_runs=1,                                               # oylar navbat bilan: may apreldan keyin
    max_consecutive_failed_dag_runs=1,                               # oy yiqilsa, jadval to'xtaydi va odamni kutadi
    default_args={"execution_timeout": timedelta(minutes=30)},
    tags=["defect"],
    doc_md=__doc__,
) as dag:
    data = step("data", "data", retries=3, retry_delay=timedelta(hours=8))   # manba kechiksa, keyinroq yana urinadi
    check = step("check", "monitor check")
    retrain = step("retrain", "monitor retrain")                     # 99 kodi bilan tugasa: "kerak emas", xato emas
    data >> check >> retrain
