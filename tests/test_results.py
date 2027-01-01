"""Recreate prompts, scores and the two sensitivity checks from public artifacts."""

import json

import numpy as np
import pytest

from evaltutor.api import digest
from evaltutor.grading import baseline, parse_feedback, request
from evaltutor.metrics import frame, retry_scores, summarize
from evaltutor.retrieval import Library, recall, select_k
from evaltutor.schemas import METHODS, RESULTS, cases, read_rows


def test_development_choice_and_rankings():
    lock = json.loads((RESULTS / "development.json").read_text(encoding="utf-8"))
    library = Library()
    assert lock["fingerprint"] == library.fingerprint(lock["backend"])
    scores = {
        int(k): np.mean(
            [
                recall(ex.rule_ids, lock["rankings"][ex.case_id], int(k))
                for ex in library.examples.values()
            ]
        )
        for k in lock["recall"]
    }
    assert scores == {int(k): v for k, v in lock["recall"].items()}
    assert select_k(scores) == lock["k"]


def test_every_saved_request_has_the_original_inputs_and_grounded_citations():
    library = Library()
    test = {x.case_id: x for x in cases("evaluation")}
    k = json.loads((RESULTS / "development.json").read_text(encoding="utf-8"))["k"]
    rows = read_rows(RESULTS / "predictions.jsonl")
    assert len({r["experiment"] for r in rows}) == 1
    assert {r["case_id"] for r in rows} == set(test)
    retries = {r["request_hash"]: r for r in read_rows(RESULTS / "recovery.jsonl")}
    for row in rows:
        item = test[row["case_id"]].item
        assert {t["method"] for t in row["trials"]} == set(METHODS)
        for t in row["trials"]:
            if t["method"] == "rules":
                assert t["feedback"] == baseline(item).model_dump()
                continue
            if t["method"] == "rag":
                assert len({h["id"] for h in t["hits"]}) == k + 3
                for pool in (t["hits"][:k], t["hits"][k:]):
                    scores = [h["score"] for h in pool]
                    assert all(-1 <= s <= 1 for s in scores)
                    assert scores == sorted(scores, reverse=True)
            rules, examples = library.context(t["method"], k, t.get("hits", []))
            assert digest(request(item, rules, examples)) == t["request_hash"]
            assert t["source"] == "live"
            value = t["feedback"]
            if t["error"]:
                assert value is None and t["error"] == "API HTTP 503"
                value = retries.pop(t["request_hash"])["feedback"]
            assert parse_feedback(json.dumps(value), rules).model_dump() == value
    assert not retries


def test_saved_metrics_and_recovery_are_reproducible():
    rows = read_rows(RESULTS / "predictions.jsonl")
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    assert summarize(frame(rows), summary["retrieval"]["k"]) == summary
    assert summary["complete_cases"]["n"] == 88
    retries = read_rows(RESULTS / "recovery.jsonl")
    scores = retry_scores(rows, retries)
    assert scores["accuracy"]["few"] == scores["accuracy"]["rag"] == 86 / 90
    with pytest.raises(ValueError):
        retry_scores(rows, retries * 2)


def test_readme_quote_matches_saved_feedback():
    readme = (RESULTS.parent / "README.md").read_text(encoding="utf-8")
    quoted = json.loads(readme.split("```json", 1)[1].split("```", 1)[0])
    case = next(row for row in read_rows(RESULTS / "predictions.jsonl") if row["case_id"] == "E003")
    assert quoted == next(t["feedback"] for t in case["trials"] if t["method"] == "few")
