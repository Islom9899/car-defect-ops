# Bitta fayldan ikki image:  docker compose build
#   app      API, MLflow serveri va istalgan `python -m defect...` buyrug'i
#   airflow  rasmiy Airflow + loyihaning o'z muhiti (ikkalasining kutubxonalari aralashmaydi)
FROM ghcr.io/astral-sh/uv:0.11.32 AS uv

FROM python:3.13-slim AS app
COPY --from=uv /uv /bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_NO_CACHE=1 PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH"
# Avval faqat kutubxonalar: kod o'zgarsa, bu og'ir qatlam keshdan olinadi va yig'ish bir necha soniya bo'ladi
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev
COPY params.yaml ./
COPY prompts ./prompts
COPY exams ./exams
COPY defect ./defect
# Dastur root bo'lib ishlamaydi. Kod root'niki bo'lib qoladi: app foydalanuvchisi uni o'zgartira olmaydi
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
