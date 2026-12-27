# Car Defect Ops: an MLOps + LLMOps system that reads car complaints

[한국어](README.md) · English

A personal project built on 53,056 public complaints about Hyundai, Kia and Genesis cars, published by the US
road safety agency (NHTSA). A model sends every complaint to the right team (engine, brakes, electrical, nine in
all). It is checked every month and trained again only when there is a reason. An LLM pulls facts out of the text,
answers questions with quotes and counts complaints through SQL tools.
**The LLM is never taken at its word.** Code compares every quote with the source, and every task has an exam with known answers.

![Monthly accuracy, prediction drift and ICCU complaints, January 2023 to November 2026](docs/dashboard.png)

## At a glance

| Area | What is inside |
|---|---|
| Data | Two public NHTSA files (648,625 rows), three makes kept, duplicates dropped, phone numbers, e-mails and VINs masked |
| ML | TF-IDF + logistic regression, MLflow registry (`champion` / `previous`), quality gate before every swap, one-command rollback |
| Monitoring | Airflow DAG that checks accuracy, prediction drift (PSI) and suddenly frequent words every month |
| LLM | Structured extraction, RAG with hybrid search (pgvector) and quote checking, tool-calling agent, LoRA fine-tuning of Qwen3-1.7B |
| LLM evaluation | Five exams: extraction, search, LLM judge, quoted answers, agent. Right answers come from the owner's own form and from SQL |
| Serving | FastAPI: API keys, per-minute limits, model swap without restart, Prometheus metrics and four alert rules |
| Deployment | Docker Compose, Linux server (systemd, nightly backup), Kubernetes (Helm), AWS (Terraform) |
| Size | 14 Python files, about 1,600 lines, 78 tests (33 of them on a real Postgres) |

## Architecture

```mermaid
flowchart LR
  N([NHTSA files]) --> D[clean] --> PG[(Postgres)]
  D --> T[train] --> G{better?} -- yes --> R[(MLflow)]
  AF[Airflow, monthly] --> M[check] -- reason --> T
  R -. every minute .-> API[FastAPI]
  PG --> API --> L[LLM]
  X[5 exams] --> L
  API -. metrics .-> P[Prometheus, Grafana]
```

## 47 months, replayed

The first model learned from complaints up to November 2022. Then time moved forward month by month, from January
2023 to November 2026. Every month the model is tested on complaints it has **never seen**.

| Policy | Retrainings | Mean accuracy | Worst month |
|---|---|---|---|
| Never retrain | 0 | 0.855 | 0.781 |
| **This project: only if accuracy < 0.85 or PSI > 0.2** | 8 | 0.877 | 0.834 |
| Retrain every month | 47 | 0.880 | 0.844 |

The new-word check first pointed at the charging unit of electric cars (ICCU) in the complaints of May 2023.
NHTSA [opened its investigation](https://static.nhtsa.gov/odi/inv/2023/INCLA-PE23011-18973.pdf) on 8 June 2023, the recall was announced in March 2024.
This is a back-test, and I chose the thresholds while looking at the same period.

## LLM exam results

Measured on a laptop (MacBook Air M5, 16 GB) with the local model `qwen3:4b-instruct`. The judge is the same model, so the judge is tested first.

| Task | Questions | Where the right answer comes from | Result |
|---|---|---|---|
| Pull facts out of a complaint | 199 complaints | the owner's own form | team 0.74 (the classic model above: 0.85), crash 0.88, fire 0.98, speed 0.95, mileage 0.99 |
| Find similar complaints | 22 questions | the part the owner ticked, or words in the text | 0.90 of the top 8 (words alone 0.82, meaning alone 0.86) |
| Test the LLM judge | 197 statements | statements known to be true or false | missed 0 of 97 false statements, refused 6 of 100 true ones |
| Answer with quotes | 18 questions | source comparison and the judge | quotes that match the source 0.95 (code drops the rest), supported statements 0.87 by the judge (0.84 of 111 that a larger AI model read separately), answer or refuse decided right in 17 of 18 |
| Answer "how many" questions (agent) | 117 questions | SQL | 111 of 117 |
| LoRA fine-tuning of a 1.7B model | the same 199 complaints | the owner's own form | before → after training: team 0.00 → 0.80, crash 0.74 → 0.96, fire 0.94 → 0.96, prompt 570 → 189 tokens. Most forms were broken before the training, so I scored field by field. Exam time: 282 s for the 4B model above, 70 s for this one |

### What reading the wrong answers changed

A score does not say why, so I read the wrong answers one by one. After each fix I measured again on **new** questions, not on the ones I had already seen.

| What the wrong answers showed | Cause | Fix | On new questions |
|---|---|---|---|
| 31 of 38 "crash" mistakes were cars that burned without hitting anything | The prompt only described what a crash is, and the crash field came before the fire field | The sentence "a fire is not a crash" did not help (41 → 45 mistakes). A clearer list of teams, asking about the fire first and two examples did | 41 → 25 crash mistakes (199 complaints). An exam of this size cannot tell which of the three did the most |
| 5 of the agent's 7 wrong answers were counts with the wrong filter | Vague tool arguments such as `year` and `until` | Clearer names, and code finds the highest month instead of the LLM | 23 → 29 right (35 questions) |
| The repaired agent filtered by a time and a brand nobody had asked for, and misspelled car names | A 4B model does not keep every written rule. A second repair with more detailed rules made it worse (60 → 56 right of 77), so I threw it away | The LLM only proposes the filters, code compares them with the question: a brand or time that was not asked for is dropped, a car name must exist in the data | 26 → 35 right (40 questions written before the code) |
| The judge let 8 of 10 false statements from real answers pass | The false statements in its exam were easy: only a number or a car name was different | One more line, "compare every word". Two longer instructions refused a third of the true statements, so I threw them away | 8 → 6 false ones passed, kappa 0.16 → 0.36 (71 statements, labelled by a larger AI model without seeing the judge's decisions). That is a small step, so I use the judge to compare versions and never to decide about a single statement |
| 7 of 199 answers of the small model that I trained were broken JSON | All were complaints whose mileage is "unknown" or written like "114K". My code that builds the right answers had dropped such complaints as unclear: 1 of 2,752 training examples | Repaired the data, not the model settings, and trained again | 7 → 0 broken answers. On new complaints outside the exam: "unknown" 46 → 134 right of 134, "114K" 6 → 57 of 140 (85 examples of the first kind were added, only 6 of the second) |
| The same long complaints came up for unrelated questions, and a fault code such as `P0017` was not found | A ranking function that treats common and rare words the same | Rare words count more (the core idea of BM25) | 0.80 → 0.90 (28 questions) |

## What happens when a part fails

I switched the parts off one by one. All 512 requests sent to `/predict` meanwhile got an answer.

| Failure | Result |
|---|---|
| LLM server down | routing keeps working, requests that need the LLM get a 503 at once, an alert fires after 39 seconds |
| MLflow down | the model in memory keeps answering |
| Database down | routing and extraction keep working, the first request after recovery is fine |
| A worse new model | refused by the gate. If it got through anyway, one `rollback` command brings the old model back in about a minute |

## Quick start

You need [uv](https://docs.astral.sh/uv/) and Docker, and [Ollama](https://ollama.com) for the LLM part.

```bash
make setup && make up            # libraries, Postgres, MLflow
make data                        # download the NHTSA files (124 MB), clean, load
make train && make months        # first model, then the 47 months
make serve                       # http://localhost:8000/docs
ollama pull qwen3:4b-instruct-2507-q4_K_M && ollama pull embeddinggemma
make index && make exams         # vectors, then the five LLM exams
make test                        # 78 tests
```

`make all` runs everything in containers, including the API, Airflow, Prometheus and Grafana.

## Why it is built this way

- **Logistic regression routes the complaints, not the LLM.** It answers within 0.01 seconds, retrains in 30 seconds and shows which words decided. The LLM only gets the work that fixed classes cannot do.
- **Retraining needs a reason, not a date.** A person can review 8 new versions, not 47.
- **One protocol for every LLM server.** Ollama, vLLM and Bedrock all speak the OpenAI format, so switching means changing an address.
- **No separate vector database.** One Postgres is enough for 17,000 complaints.

## Limits, and what was really run

- The labels are the parts the owners ticked themselves, some are wrong. Complaint counts are not defect rates, because the number of cars sold is unknown.
- There is no real user traffic. Prompt injection cannot be stopped completely, so the agent only has read-only tools.
- Run and checked on the laptop: data, training, the 47 months, LLM exams, fine-tuning, API, Airflow, Grafana, failure tests.
- Written but not yet run for real: AWS (only against an emulator), the GPU server, a Kubernetes cluster.

Every number above comes from running the code in this repository.

Islom Mansurov · mansurovislom2@gmail.com · [LinkedIn](https://www.linkedin.com/in/islom-mansurov-63a36b376)
