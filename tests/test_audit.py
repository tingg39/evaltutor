import json
import shutil

import pytest

from evaltutor.api import Unavailable
from evaltutor.evaluate import read_run, run
from evaltutor.metrics import audit, frame, report, stage_totals
from evaltutor.retrieval import Library
from evaltutor.runner import grade
from evaltutor.schemas import METHODS, RESULTS, cases, read_rows
from tests.test_experiment import FakeAPI


def test_retrospective_v1():
    _, rows, _ = read_run(RESULTS)
    df = frame(rows)
    check = audit(df)
    subset = check["excluding_reservation_demo"]
    assert (subset["n"], subset["families"]) == (84, 28)
    assert [subset["matches"][m] for m in METHODS] == [46, 73, 80, 79]
    assert check["complete"]["n"] == 88
    assert check["complete"]["matches"]["few"] == check["complete"]["matches"]["rag"] == 84
    assert check["static"] == ["R09", "R10", "R08", "R01", "R05"]
    assert list(check["mean_recall_5"].values()) == pytest.approx(
        [0.4722, 0.5056, 0.5444, 0.5667], abs=0.0001
    )
    assert check["decisions"]["few"] == {"clarification": [22, 23], "false_approval": [1, 58]}
    assert check["decisions"]["zero"] == {"clarification": [13, 23], "false_approval": [3, 58]}
    assert check["dense_by_rule"]["R12"] == {"n": 9, "retrieved": 0, "cited": 0, "matched": 8}
    assert stage_totals(df)["missing_usage"] == 2


@pytest.mark.parametrize(
    "change", ["id", "experiment", "arm", "hash", "retry", "missing", "lock", "extra", "model"]
)
def test_reject_mismatches_before_return_or_report(tmp_path, change):
    for name in ("development.json", "predictions.jsonl", "recovery.jsonl", "summary.json"):
        shutil.copy(RESULTS / name, tmp_path / name)
    path = tmp_path / "predictions.jsonl"
    rows = read_rows(path)
    first = rows[0]
    if change == "id":
        first["case_id"] = rows[1]["case_id"]
    elif change == "experiment":
        first["experiment"] = "different"
    elif change == "arm":
        first["trials"][1] = first["trials"][0]
    elif change == "hash":
        first["trials"][0]["request_hash"] = "new"
    elif change == "retry":
        p = tmp_path / "recovery.jsonl"
        content = p.read_text(encoding="utf-8")
        p.write_text(content.replace('"request_hash": "', '"request_hash": "a'), encoding="utf-8")
    elif change == "missing":
        rows.pop()
    elif change == "lock":
        p = tmp_path / "development.json"
        lock = json.loads(p.read_text(encoding="utf-8"))
        p.write_text(json.dumps(dict(lock, k=1)), encoding="utf-8")
    elif change == "extra":
        rows.append(first)
    elif change == "model":
        first["trials"][0]["generation"]["model"] = "gpt-5.4-mini-2099-01-01"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    api = FakeAPI(tmp_path)
    with pytest.raises(ValueError):
        run(tmp_path, 1, api)
    with pytest.raises(ValueError):
        report(tmp_path)
    assert api.inputs == []


@pytest.mark.parametrize(
    "cache_embed, cache_grade, fail, expected, source",
    [
        (True, False, False, 645000, "mixed"),
        (False, True, False, 200, "mixed"),
        (True, True, False, 0, "cached"),
        (False, False, True, 200, "live"),
        (True, False, True, 0, "mixed"),
    ],
)
def test_each_stage_once(tmp_path, cache_embed, cache_grade, fail, expected, source):
    api, lib = FakeAPI(tmp_path), Library()
    lib.index(api)
    vector, embedding = api.embed(["query"])
    if cache_embed:
        embedding["cache_ms"] = 1
    api.embed = lambda _: (vector, embedding)

    def complete(_):
        if fail:
            raise Unavailable("timeout", {"hold_nano": 30, "missing_usage": True})
        usage = {"input_tokens": 500, "output_tokens": 60, "cost_nano": 645000, "api_ms": 100}
        if cache_grade:
            usage["cache_ms"] = 2
        return api.answer, usage

    api.complete = complete
    case = cases("evaluation")[0]
    t = grade(case.item, "rag", lib, 5, api)
    assert t["source"] == source
    rows = [
        {
            "case_id": case.case_id,
            "trials": [
                t if m == "rag" else dict(grade(case.item, "rules", lib, 5), method=m) for m in METHODS
            ],
        }
    ]
    stats = stage_totals(frame(rows))
    assert stats["cost_nano"] == expected
    assert stats["held_nano"] == (30 if fail else 0)
    assert stats["missing_usage"] == int(fail)
    assert stats == stage_totals(frame(rows))


@pytest.mark.parametrize(
    "case_id,method,original,target",
    [
        ("E070", "few", "correct", "Tuesday."),
        ("E020", "rag", "correct", "8:30 am."),
        ("E004", "few", "incorrect", "Seven o'clock."),
    ],
)
def test_neutral_practice_keeps_audit_intact(case_id, method, original, target):
    from app import guidance, load

    test, rows, *_ = load()
    item = next(c.item for c in test if c.case_id == case_id)
    feedback = rows[case_id][method]["feedback"]
    before = feedback.copy()
    prompt, example = guidance(item, feedback["grade"])
    assert feedback == before and feedback["grade"] == original
    assert example == target and feedback["suggestion"] != target
    assert "correct" not in prompt.lower()
    if case_id == "E070":
        assert feedback["suggestion"] == "On Thursday."
    assert guidance(item, None)[1] is None
