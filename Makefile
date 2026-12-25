# Qisqa buyruqlar: "make data" deb yozsangiz, shu qatorning o'ng tomonidagi buyruq ishlaydi.
.PHONY: setup up all down data train months index exams serve tune-data tune tuned test lint audit
RUN = uv run python -m

setup:     ; uv sync                                            # kutubxonalar
up:        ; docker compose up -d --build --wait db mlflow      # baza va MLflow (http://localhost:5001)
all:       ; docker compose --profile all up -d --build         # hammasi: API, Airflow, Prometheus, Grafana ham
down:      ; docker compose --profile all down                  # to'xtatish. Ma'lumotlar o'chmaydi

data:      ; $(RUN) defect.data && $(RUN) defect.data db          # NHTSA fayllari -> CSV -> Postgres
train:     ; $(RUN) defect.train                                 # birinchi model
months:    ; $(RUN) defect.monitor 2023-01 2026-11               # 47 oy ketma-ket (Airflow ham shuni qiladi)
serve:     ; DEFECT_OPEN=1 uv run uvicorn defect.serve:app        # API: http://localhost:8000/docs

index:     ; $(RUN) defect.rag index                             # shikoyatlarga vektor qo'yish (Ollama kerak)
exams:     ; $(RUN) defect.evaluate all                          # LLM ishlarining beshta imtihoni
tune-data: ; $(RUN) defect.finetune data                         # kichik LLM uchun o'quv misollari
tune:      ; uv run --group tune python -m defect.finetune train
tuned:     ; uv run --group tune python -m defect.finetune serve # o'rgatilgan LLM: http://localhost:8081/v1

test:      ; uv run pytest -q
lint:      ; uv run ruff check .
# Bilib turib o'tkazilgani: pillow'ning rasm hisobidagi xatosi (25.12.2026). Tuzatilgani hali chiqmagan, biz esa
# begona rasm ochmaymiz: pillow bizga mlflow bilan birga keladi. Yangi versiyasi chiqsa, shu qator o'chiriladi
KNOWN = --ignore-vuln CVE-2026-137940
audit:     ; uv export --frozen --no-dev -o /tmp/req.txt >/dev/null \
             && uvx pip-audit -r /tmp/req.txt --disable-pip --require-hashes $(KNOWN)
