"""MONTHLY JOB (Apache Airflow 3). On the 1st of each month it checks the model on last month's complaints.

    data ──> check ──> retrain

data     do we have last month's complaints? If not, download them
check    did the model do well in that month, is there a new defect?
retrain  trains a new model if there is a reason. If not, the step stays "skipped" (pink)

Airflow is only the caretaker here: when, in which order, how many retries. The work itself is in defect/.
"""
import os
from datetime import datetime, timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, CronDataIntervalTimetable

HOME = os.getenv("DEFECT_HOME", "/app")                               # project folder
PYTHON = os.getenv("DEFECT_PYTHON", f"{HOME}/.venv/bin/python")       # the project's OWN Python, not Airflow's
MONTH = "{{ data_interval_start.strftime('%Y-%m') }}"                # the month to work on: "2023-01"


def step(name: str, command: str, **more) -> BashOperator:
    return BashOperator(task_id=name, bash_command=f"{PYTHON} -m defect.{command} {MONTH}", cwd=HOME,
                        append_env=True, env={"PYTHONUNBUFFERED": "1", "PYTHONPATH": ""}, **more)


with DAG(
    dag_id="defect_monthly",
    schedule=CronDataIntervalTimetable("0 3 1 * *", timezone="UTC"),  # 1st of every month at 03:00
    start_date=datetime.fromisoformat(os.getenv("DEFECT_START", "2023-01-01")),   # on a server: month to go on from
    catchup=True,                                                    # works through the past months one by one
    max_active_runs=1,                                               # in order: May comes after April
    max_consecutive_failed_dag_runs=1,                               # a failed month stops the schedule
    default_args={"execution_timeout": timedelta(minutes=30)},
    tags=["defect"],
    doc_md=__doc__,
) as dag:
    data = step("data", "data", retries=3, retry_delay=timedelta(hours=8))   # source late? tries again
    check = step("check", "monitor check")
    retrain = step("retrain", "monitor retrain")                     # exit code 99 means "not needed", not an error
    data >> check >> retrain
