"""OUR OWN LLM: we teach a small model to fill in the complaint form (LoRA, mlx-lm on Apple Silicon).

    python -m defect.finetune data       # examples: data/tune/train.jsonl and valid.jsonl
    python -m defect.finetune train      # training
    python -m defect.finetune serve      # starts the tuned model at http://localhost:8081/v1
    python -m defect.finetune base       # the same model untuned: to compare "before and after"

LoRA: the 1.7 billion numbers of the model stay as they are, we write a small extra notebook (adapter) next to them.
The exam is the same, only the address changes:
    LLM_BASE_URL=http://localhost:8081/v1 LLM_CHAT_MODEL=default_model LLM_EXTRACT_PROMPT=extract_tuned \\
        python -m defect.evaluate extract
"""
import json
import subprocess
import sys

import pandas as pd

from defect.config import DATA, params
from defect.data import load
from defect.evaluate import truth
from defect.extract import Facts, question

FOLDER = DATA / "tune"


def examples(df: pd.DataFrame, per_team: int) -> list[dict]:
    """Question and answer pairs. The answer comes from the owner's form, not from an LLM. Only complete forms."""
    df = df[df.teams.str.len() == 1]
    rare = df[df.crash | df.fire]                                    # crashes and fires are rare: we take more
    groups = [part for _, part in df.groupby(df.teams.str[0])] + [rare]
    picked = pd.concat([part.sample(min(len(part), per_team), random_state=7) for part in groups])
    out = []
    for row in picked.drop_duplicates("id").sample(frac=1, random_state=7).itertuples():
        form = truth(row)
        if "speed_mph" in form and "mileage" in form:
            answer = Facts(team=row.teams[0], **form).model_dump_json()
            out.append({"messages": [*question(row.text, "extract_tuned"),
                                     {"role": "assistant", "content": answer}]})
    return out


def make_data() -> None:
    p, df = params()["tune"], load()
    rows = examples(df[df.month < p["until"]], p["per_team"])        # the exam months stay out
    FOLDER.mkdir(parents=True, exist_ok=True)
    cut = len(rows) // 10
    for name, part in (("valid", rows[:cut]), ("train", rows[cut:])):
        text = "\n".join(json.dumps(r, ensure_ascii=False) for r in part)
        (FOLDER / f"{name}.jsonl").write_text(text + "\n", encoding="utf-8")
    print(f"[tune] {len(rows) - cut:,} training examples, {cut} validation examples -> {FOLDER}")


def command(what: str) -> list[str]:
    p, mlx = params()["tune"], [sys.executable, "-m", "mlx_lm"]
    model, adapter = ["--model", p["base"]], ["--adapter-path", str(FOLDER / "adapter")]
    if what in ("serve", "base"):
        return [*mlx, "server", *model, *(adapter if what == "serve" else []), "--port", "8081",
                "--chat-template-args", '{"enable_thinking": false}']
    return [*mlx, "lora", "--train", *model, *adapter, "--data", str(FOLDER), "--mask-prompt",
            "--iters", str(p["iters"]), "--batch-size", str(p["batch"]), "--learning-rate", str(p["learning_rate"]),
            "--max-seq-length", "1024", "--steps-per-eval", "200", "--save-every", "400", "--seed", "7"]


if __name__ == "__main__":
    if sys.argv[1] == "data":
        make_data()
    else:
        subprocess.run(command(sys.argv[1]), check=True)     # noqa: S603 (our own command, no outside text)
