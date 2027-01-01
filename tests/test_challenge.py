import json
from pathlib import Path

import pytest

from evaltutor import challenge as et
from evaltutor.api import digest
from evaltutor.budget import Blocked, Budget
from evaltutor.evaluate import SNAPSHOT
from evaltutor.paired import agreement, analyze, review
from evaltutor.retrieval import Library, query
from tests.test_experiment import FakeAPI


@pytest.fixture
def anchored(tmp_path, monkeypatch):
    monkeypatch.setenv("EVALTUTOR_LIVE", "1")
    monkeypatch.setenv("EVALTUTOR_MAX_COST_USD", "1.00")
    monkeypatch.setenv("OPENAI_API_KEY", "test-fixture")
    path = tmp_path / "isolated.db"
    with pytest.raises(Blocked):
        Budget.study(path)
    assert not path.exists()
    budget = Budget(path)
    budget.reserve("held", 10)
    budget.reserve("paid", 50)
    budget.settle("paid", 30)
    with budget.database() as db:
        rows = db.execute("SELECT operation,reserved,estimated FROM calls ORDER BY rowid").fetchall()
    (tmp_path / "et48-limit.json").write_text(
        json.dumps({"count": 2, "history": digest(rows), "spent": 30, "holds": 10, "cap": 250000040}),
        encoding="utf-8",
    )
    return Budget.study(path)


def test_atomic_ceiling_survives_resume(anchored):
    anchored.reserve("first", 249999999)
    again = Budget.study(anchored.path)
    with pytest.raises(Blocked):
        again.reserve("over", 2)
    again.reserve("last", 1)
    with pytest.raises(Blocked):
        again.reserve("retry", 1, "first")
    with again.database() as db:
        db.execute("UPDATE calls SET reserved=11 WHERE operation='held'")
    with pytest.raises(Blocked):
        again.reserve("tamper", 1)
    with pytest.raises(Blocked):
        Budget.study(anchored.path)


def test_design_and_sentinel_barrier(tmp_path, monkeypatch):
    lib = Library()
    items, pairs = et.blind_inputs()
    spec = et.design(lib, items, pairs, tmp_path, freeze=True, available=250000000)
    assert spec["include_e"] and spec["plan"]["expected_nano"] < 250000000
    assert len(spec["order"]) == 48 and len(lib.ids) == 42
    assert len(spec["order"][0]) == 10
    assert spec["order"] == et.design(lib, items, pairs, tmp_path)["order"]
    assert all(k[0] in "DR" for k in lib.ids)
    original = et.read_rows

    def poisoned(path):
        assert path.name != "provisional_labels.jsonl"
        rows = original(path)
        if path.name == "pairs.jsonl":
            for row in rows:
                row.update(
                    pair_id="PAIR_SENTINEL",
                    rationale="WHY_SENTINEL",
                    expected="GRADE_SENTINEL",
                    rule_ids=["RULE_SENTINEL"],
                )
        return rows

    monkeypatch.setattr(et, "read_rows", poisoned)
    blind, groups = et.blind_inputs()
    assert groups == pairs
    lib.index()
    key, item = next(iter(blind.items()))
    hits, _ = lib.search(item, 5)
    for arm in et.ARMS:
        body = et.request(item, *et.select(lib, arm, hits))
        assert set(json.loads(body["input"])) == {"question", "reference", "response"}
        payload = json.dumps(body) + query(item) + str(lib.texts)
        assert "SENTINEL" not in payload and key not in payload
        if arm in "AD":
            assert body == et.request(item, *lib.context("few" if arm == "A" else "rag", 5, hits))
    changes = {**spec, "snapshot": "new"}
    et.write_json(tmp_path / "manifest.json", changes)
    with pytest.raises(ValueError):
        et.design(lib, items, pairs, tmp_path)


def test_offline_partial_resume_drift_and_seal(tmp_path, anchored):
    items, groups = et.blind_inputs()
    lib = Library()
    spec = et.design(lib, items, groups, tmp_path, freeze=True, available=250000000)
    api = FakeAPI(tmp_path)
    api.budget = anchored
    # Simulate an already cached document index in this disposable ledger.
    with anchored.database() as db:
        db.executemany(
            "INSERT INTO cache VALUES (?,?)", [(et.embedding_key(t), "1") for t in lib.texts]
        )
    raw = api.complete

    def respond(body):
        if len(api.inputs) == 2:
            raise InterruptedError()
        text, usage = raw(body)
        return text, dict(usage, model=SNAPSHOT)

    api.complete = respond
    with pytest.raises(InterruptedError):
        et.collect(tmp_path, spec, lib, items, api)
    path = tmp_path / "predictions.json"
    state = et.restore(path, spec, lib, items)
    assert len(state["events"]) == 3
    with pytest.raises(ValueError, match="Seal"):
        analyze(state, spec, tmp_path)
    change = state["events"][1]
    for key, value in [
        ("case_id", "X999"),
        ("method", "E"),
        ("request_hash", "bogus"),
        ("generation", dict(change["generation"], model="changed")),
    ]:
        old = change[key]
        change[key] = value
        et.checkpoint(path, state)
        with pytest.raises(ValueError):
            et.collect(tmp_path, spec, lib, items, api)
        change[key] = old
    et.checkpoint(path, state)
    anchored.cap = 100
    with pytest.raises(Blocked):
        et.collect(tmp_path, spec, lib, items, api)
    assert len(api.inputs) == 2
    api.budget = Budget.study(anchored.path)

    def complete(body):
        text, usage = raw(body)
        return text, dict(usage, model=SNAPSHOT)

    api.complete = complete
    state = et.collect(tmp_path, spec, lib, items, api)
    assert state["sealed"] and len(state["events"]) == 288 and len(api.inputs) == 240
    assert et.collect(tmp_path, spec, lib, items, api) == state and len(api.inputs) == 240
    state["events"].pop()
    et.checkpoint(path, state)
    with pytest.raises(ValueError):
        et.restore(path, spec, lib, items)


def test_reviews_ignore_notes_validate_coverage_and_kappa(tmp_path):
    p = tmp_path / "review.json"
    obj = {
        "version": "ET48-v1",
        "completed": 1,
        "rows": [
            {"case_id": "X001", "grade": "incorrect", "note": "PRIVATE"},
            {"case_id": "X002", "grade": None},
        ],
    }
    p.write_text(json.dumps(obj), encoding="utf-8")
    ids = {"X001", "X002"}
    grades = review(p, ids)
    assert grades == {"X001": "incorrect"} and agreement(grades, grades)["kappa"] is None
    assert (
        agreement({"a": "correct", "b": "incorrect"}, {"a": "incorrect", "b": "correct"})["kappa"]
        == -1
    )
    with pytest.raises(ValueError):
        review(p, {"X001"})
    obj["rows"][0]["grade"] = "not_valid"
    p.write_text(json.dumps(obj), encoding="utf-8")
    with pytest.raises(ValueError):
        review(p, ids)


def test_paired_failure_is_miss_and_whole_pair_resampling():
    from evaltutor.paired import score

    spec = {"selection": {"arms": "ABCD"}, "scoring": {"draws": 100, "exploratory": ["B-A"]}}
    events = []
    for i in ["x", "y"]:
        for arm in "ABCD":
            fail = i == "x" and arm == "A"
            events.append(
                {
                    "case_id": i,
                    "method": arm,
                    "error": "timeout" if fail else None,
                    "feedback": None if fail else {"grade": "correct"},
                }
            )
    pairs = [{"pair_id": "p", "case_ids": ["x", "y"], "relationship": "preserve"}]
    result = score(events, spec, pairs, {"x": "correct", "y": "correct"})
    assert result["primary_D-A"]["accuracy_ci"] == [0.5, 0.5]
    assert result["primary_D-A"]["ties"] == 1 and result["primary_D-A"]["wins"] == 1
    assert result["arms"]["A"]["failures"] == [1, 2]
    assert result["arms"]["D"]["both_correct"]["preserve"] == [1, 1]


def test_restore_reads_utf8_with_cp1252_default(monkeypatch):
    read_text = Path.read_text

    def windows_default(path, encoding=None, **kwargs):
        return read_text(path, encoding=encoding or "cp1252", **kwargs)

    monkeypatch.setattr(Path, "read_text", windows_default)
    path = et.OUT / "predictions.json"
    items, groups = et.blind_inputs()
    lib = Library()
    state = et.restore(path, et.design(lib, items, groups), lib, items)
    assert not json.dumps(state, ensure_ascii=False).isascii()
    assert state == json.loads(path.read_bytes().decode("utf-8"))["run"]


def test_saved_challenge_replays_without_a_ledger():
    from sklearn.metrics import f1_score

    from evaltutor.schemas import LABELS, read_rows

    items, groups = et.blind_inputs()
    lib = Library()
    spec = et.design(lib, items, groups)
    state = et.restore(et.OUT / "predictions.json", spec, lib, items)
    result = analyze(state, spec, et.INPUT)
    assert result == json.loads((et.OUT / "summary.json").read_text(encoding="utf-8"))
    y = {r["case_id"]: r["expected"] for r in read_rows(et.INPUT / "provisional_labels.jsonl")}
    assert len([e for e in state["events"] if e["method"] == "search"]) == 48
    total = result["usage_nano"]
    assert total["new"] == (
        total["shared_embedding_nano"]
        + total["index_nano"]
        + sum(a["new_generation_nano"] for a in total["arms"].values())
    )
    for m, score in result["provisional"]["arms"].items():
        pred = {
            e["case_id"]: (e["feedback"] or {}).get("grade", "failure")
            for e in state["events"]
            if e["method"] == m
        }
        assert set(pred) == set(y)
        assert score["macro_f1"] == pytest.approx(
            f1_score([y[i] for i in items], [pred[i] for i in items], labels=LABELS, average="macro")
        )
        assert sum(v[0] for v in score["both_correct"].values()) == sum(
            all(y[i] == pred[i] for i in g) for g in groups
        )
    assert sum(result["provisional"]["primary_D-A"][n] for n in ["wins", "losses", "ties"]) == 48
