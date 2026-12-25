# Short commands: "make data" runs the command on the right of that line.
.PHONY: setup up all down data train months index exams serve tune-data tune tuned test lint audit
RUN = uv run python -m

setup:     ; uv sync                                            # libraries
up:        ; docker compose up -d --build --wait db mlflow      # database and MLflow (http://localhost:5001)
all:       ; docker compose --profile all up -d --build         # everything: API, Airflow, Prometheus and Grafana too
down:      ; docker compose --profile all down                  # stop. The data stays

data:      ; $(RUN) defect.data && $(RUN) defect.data db          # NHTSA files -> CSV -> Postgres
train:     ; $(RUN) defect.train                                 # first model
months:    ; $(RUN) defect.monitor 2023-01 2026-11               # 47 months in a row (Airflow does the same)
serve:     ; DEFECT_OPEN=1 uv run uvicorn defect.serve:app        # API: http://localhost:8000/docs

index:     ; $(RUN) defect.rag index                             # add vectors to the complaints (needs Ollama)
exams:     ; $(RUN) defect.evaluate all                          # the five exams of the LLM jobs
tune-data: ; $(RUN) defect.finetune data                         # training examples for the small LLM
tune:      ; uv run --group tune python -m defect.finetune train
tuned:     ; uv run --group tune python -m defect.finetune serve # the tuned LLM: http://localhost:8081/v1

test:      ; uv run pytest -q
lint:      ; uv run ruff check .
# Let through on purpose: a bug in pillow's image handling (2026-12-25). No fixed release yet, and we never open
# images from strangers: pillow only comes along with mlflow. Delete this line when a new version is out
KNOWN = --ignore-vuln CVE-2026-137940
audit:     ; uv export --frozen --no-dev -o /tmp/req.txt >/dev/null \
             && uvx pip-audit -r /tmp/req.txt --disable-pip --require-hashes $(KNOWN)
