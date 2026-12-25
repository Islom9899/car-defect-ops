# Two images from one file:  docker compose build
#   app      the API, the MLflow server and any `python -m defect...` command
#   airflow  official Airflow + the project's own environment (their libraries never mix)
FROM ghcr.io/astral-sh/uv:0.11.32 AS uv

FROM python:3.13-slim AS app
COPY --from=uv /uv /bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_NO_CACHE=1 PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH"
# Libraries first: when only the code changes, this heavy layer comes from the cache and a build takes seconds
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev
COPY params.yaml ./
COPY prompts ./prompts
COPY exams ./exams
COPY defect ./defect
# The program does not run as root. The code still belongs to root: the app user cannot change it
RUN useradd -m app && install -d -o app data /mlflow
USER app
EXPOSE 8000
CMD ["uvicorn", "defect.serve:app", "--host", "0.0.0.0", "--port", "8000"]

FROM apache/airflow:3.4.1-python3.13 AS airflow
COPY --from=uv /uv /bin/uv
USER root
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_NO_CACHE=1 UV_PYTHON=/usr/python/bin/python3 PYTHONUNBUFFERED=1
COPY pyproject.toml uv.lock ./
RUN /bin/uv sync --frozen --no-dev
COPY params.yaml ./
COPY prompts ./prompts
COPY exams ./exams
COPY defect ./defect
RUN install -d -o airflow -g 0 -m 775 data
COPY dags /opt/airflow/dags
USER airflow
WORKDIR /opt/airflow
CMD ["standalone"]
