import json

import numpy as np
import pytest

from evaltutor.api import Unavailable
from evaltutor.budget import Budget
from evaltutor.evaluate import run, schedule
from evaltutor.retrieval import Library
from evaltutor.runner import grade
from evaltutor.schemas import METHODS, cases, read_rows


class FakeAPI:
    def __init__(self, tmp_path):
        self.budget = Budget(tmp_path / "test.sqlite")
        self.inputs = []
        self.answer = json.dumps(
            {
                "grade": "correct",
                "intent": "Yes.",
                "explanation": "Good.",
                "suggestion": "Yes, please.",
                "rule_ids": [],
            }
        )

    def embed(self, texts):
        return np.eye(42)[: len(texts)], {"input_tokens": 10, "cost_nano": 200, "api_ms": 3}

    def complete(self, body):
        self.inputs.append(body)
        if self.answer is None:
            raise Unavailable("Timeout")
        return self.answer, {
            "input_tokens": 40,
            "output_tokens": 30,
            "api_ms": 25,
            "cached_tokens": 0,
            "cost_nano": 165000,
        }


def test_paired_plan_and_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("EVALTUTOR_LIVE", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "fake")
    monkeypatch.setenv("EVALTUTOR_MAX_COST_USD", "1.00")
    api = FakeAPI(tmp_path)
    run(tmp_path, 1, api)
    assert (tmp_path / "development.json").is_file()
    run(tmp_path, 2, api)
    run(tmp_path, 2, api)
    assert len(api.inputs) == 6
    for row in read_rows(tmp_path / "predictions.jsonl"):
        assert {t["method"] for t in row["trials"]} == set(METHODS)
        assert all(not t["error"] for t in row["trials"])
    for batch in (api.inputs[:3], api.inputs[3:]):
        assert len({q["input"] for q in batch}) == 1
        assert (
            len({json.dumps({k: v for k, v in q.items() if k != "instructions"}) for q in batch}) == 1
        )
    plan = list(schedule(cases("evaluation")))
    assert len({c.scenario for c, _ in plan[:29]}) == 29
    assert len({c.case_id for c, _ in plan}) == 90


@pytest.mark.parametrize(
    "answer,error", [("", "invalid_output"), ("{}", "invalid_output"), (None, "Timeout")]
)
def test_system_failure_is_never_a_learner_grade(tmp_path, answer, error):
    api = FakeAPI(tmp_path)
    api.answer = answer
    trial = grade(cases("development")[0].item, "zero", Library(), 3, api)
    assert trial["feedback"] is None and trial["error"] == error
