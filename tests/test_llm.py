"""Working with the LLM: the form, asking again, the answer key of the exam and the tuning examples."""
import json
from types import SimpleNamespace

import mlflow
import pytest
import requests

from defect import evaluate, extract, finetune, llm, rag
from defect.data import load

GOOD = {"team": "brakes", "crash": True, "fire": False, "speed_mph": 45, "mileage": None}


def test_form_is_filled_and_private_data_never_leaves(server):
    server.answers = [GOOD]
    facts, reply = extract.extract("Brakes failed at 45 mph, call me at 555-123-4567")
    assert facts.team == "brakes" and facts.speed_mph == 45 and reply.input_tokens == 100
    sent = server.asked[0]
    assert "[PHONE]" in sent["messages"][0]["content"] and "555" not in sent["messages"][0]["content"]
    assert sent["response_format"]["json_schema"]["schema"]["properties"].keys() == GOOD.keys()


def test_form_fits_the_strictest_server():
    """Bedrock wants "no extra fields" stated in every object and refuses number limits (400)."""
    schema = llm.strict(extract.Facts.model_json_schema())
    assert schema["additionalProperties"] is False and "maximum" not in json.dumps(schema)
    assert llm.strict(rag.Claims.model_json_schema())["$defs"]["Claim"]["additionalProperties"] is False


def test_prompt_names_every_field_of_its_form():
    """Some servers do not enforce the form (schema): then the LLM knows the fields only from the prompt."""
    for name, form in {"extract": extract.Facts, "ask": rag.Claim, "judge": evaluate.Verdict}.items():
        text = extract.prompt(name)
        assert "JSON" in text and all(field in text for field in form.model_fields)


def test_broken_form_is_asked_again_with_the_error(server):
    server.answers = [GOOD | {"team": "kitchen"}, 'Sure! Here it is:\n```json\n' + json.dumps(GOOD) + "\n```"]
    assert extract.extract("The brakes failed")[0].team == "brakes"
    assert "team" in server.asked[1]["messages"][-1]["content"]


def test_two_broken_forms_are_an_error(server):
    server.answers = ["I cannot help with that", "Sorry"]
    with pytest.raises(llm.LLMError):
        extract.extract("The brakes failed")


def test_dead_server_is_an_llm_error(monkeypatch):
    def dead(*args, **kwargs):
        raise requests.ConnectionError("refused")
    monkeypatch.setattr(llm.requests, "post", dead)
    with pytest.raises(llm.LLMError):
        llm.chat([{"role": "user", "content": "hi"}], "test")


def test_address_and_model_come_from_environment(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://gpu:8000/v1")
    assert llm.settings()["base_url"] == "http://gpu:8000/v1"


AWS = "https://bedrock-runtime.ap-northeast-1.amazonaws.com"


def test_bedrock_key_is_made_from_the_role(monkeypatch):
    """On AWS the LLM key is stored nowhere: it is made from the server's role. It never goes to other servers."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    assert llm.api_key(AWS + "/openai/v1").startswith("bedrock-api-key-")
    assert llm.api_key("http://localhost:11434/v1") is None
    monkeypatch.setenv("LLM_API_KEY", "ready-key")
    assert llm.api_key("http://gpu:8000/v1") == "ready-key"


def test_bedrock_vectors_go_through_the_same_door(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", AWS + "/openai/v1")
    monkeypatch.setenv("LLM_EMBED_MODEL", "amazon.titan-embed-text-v2:0")
    asked = []
    monkeypatch.setattr(llm, "post", lambda url, body: asked.append((url, body)) or {"embedding": [0.5, 1, 2]})
    assert llm.embed(["brakes", "engine"]).shape == (2, 3)
    assert asked[1] == (AWS + "/model/amazon.titan-embed-text-v2:0/invoke", {"inputText": "engine"})


def row(**changes):
    base = {"text": "Failed at 45 MPH. Mileage was 97,501.", "speed": 45, "miles": 97501,
            "crash": False, "fire": False}
    return SimpleNamespace(**base | changes)


def test_truth_uses_only_numbers_that_the_text_shows():
    assert evaluate.truth(row()) == {"crash": False, "fire": False, "speed_mph": 45, "mileage": 97501}
    assert "mileage" not in evaluate.truth(row(miles=50000))           # in the form, not in the text: we do not ask
    assert evaluate.truth(row(text="It just stopped", speed=0, miles=0))["mileage"] is None


def test_unknown_mileage_and_114k_have_an_answer_too():               # without them the tuned LLM broke the form
    unknown = row(text="The failure mileage was unknown.", speed=0, miles=0)
    assert evaluate.truth(unknown)["mileage"] is None
    assert evaluate.truth(row(text="It died at 114K miles", miles=114000))["mileage"] == 114000
    assert "mileage" not in evaluate.truth(row(text="It died at 114K miles", miles=0))


def test_tuning_examples_have_full_and_valid_answers():
    rows = finetune.examples(load(), per_team=5)
    assert len(rows) >= 40
    for r in rows:
        extract.Facts.model_validate_json(r["messages"][1]["content"])


def test_exam_counts_mistakes(server, monkeypatch):
    rows = load().head(3).copy()                                       # all three "engine", speeds 30, 31, 32
    monkeypatch.setattr(evaluate, "exam_rows", lambda n, seed: rows)

    def answer(body):
        n = next(i for i in rows.itertuples() if i.text in body["messages"][0]["content"])
        return {"team": "engine", "crash": n.crash, "fire": n.fire, "speed_mph": 30, "mileage": n.miles}
    server.answers = [answer] * 3
    scores, mistakes = evaluate.extract_exam(3)
    assert scores["team"] == 1 and scores["mileage"] == 1 and scores["speed_mph"] == pytest.approx(1 / 3)
    assert [m["wrong"] for m in mistakes] == [["speed_mph"], ["speed_mph"]]


def test_practice_set_has_no_exam_complaints(monkeypatch):
    late = load().assign(month="2025-03", crash=lambda d: d.id % 4 == 0, fire=lambda d: d.id % 4 == 1)
    monkeypatch.setattr(evaluate, "load", lambda: late)
    exam, practice = evaluate.exam_rows(80), evaluate.exam_rows(80, 8)
    assert len(exam) > 40 and len(practice) > 40 and not set(exam.id) & set(practice.id)
    assert set(exam.id) == set(evaluate.exam_rows(80).id)              # the exam is always the same


def test_exam_traces_never_mix_with_the_scores(server, monkeypatch):
    def exam():                                                        # an exam with a single question
        server.answers = ["yes"]
        llm.chat([{"role": "user", "content": "are you there?"}], "judge")
        return {"both": 1.0}, []
    monkeypatch.setitem(evaluate.EXAMS, "search", exam)
    assert evaluate.main("search") and evaluate.main("search")         # asks again after the scores are written
    mlflow.flush_trace_async_logging()
    scores = mlflow.get_experiment_by_name("defect-llm-exams").experiment_id
    assert len(mlflow.search_traces(locations=[scores])) == 0
