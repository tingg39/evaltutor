import json
from difflib import SequenceMatcher
from itertools import product

from evaltutor.grading import request
from evaltutor.retrieval import Library, query
from evaltutor.schemas import LABELS, cases, policies


def test_case_integrity_and_coverage():
    kb = policies()
    rule_ids = {p.id for p in kb}
    assert len(rule_ids) == len(kb) == 12
    assert all(p.topic and p.title and p.text for p in kb)
    dev, test = cases("development"), cases("evaluation")
    assert {r.category for r in dev} == {r.category for r in test}
    for split, prefix, n in [(dev, "D", 30), (test, "E", 90)]:
        assert len(split) == len({r.case_id for r in split}) == n
        assert len({query(r.item) for r in split}) == n
        assert all(r.case_id.startswith(prefix) and r.rationale and r.scenario for r in split)
        assert all(sum(r.expected == label for r in split) >= n // 4 for label in LABELS)
        assert {k for r in split for k in r.rule_ids} == rule_ids
        assert len({r.category for r in split}) == 15


def test_no_cross_split_duplicates_or_shared_families():
    dev, test = cases("development"), cases("evaluation")
    for field in ("question", "scenario", "response"):
        assert {getattr(x, field).casefold() for x in dev}.isdisjoint(
            getattr(x, field).casefold() for x in test
        )

    # Shared questions within a family deliberately contrast different replies.
    def text(case):
        return " ".join(case.item.model_dump().values()).casefold()

    for a, b in product(dev, test):
        assert SequenceMatcher(None, text(a), text(b)).ratio() < 0.8


def test_annotations_never_enter_the_query_or_held_out_prompt():
    library = Library()
    assert all(i.startswith(("D", "R")) for i in library.ids)
    documents = "\n".join(library.texts)
    for example in cases("evaluation"):
        assert example.rationale not in documents
        assert example.question not in documents
        body = request(example.item, *library.context("few", 3, []))
        assert json.loads(body["input"]) == example.item.model_dump()
        assert example.rationale not in json.dumps(body)
        assert example.case_id not in json.dumps(body)
        assert example.rationale not in query(example.item)
