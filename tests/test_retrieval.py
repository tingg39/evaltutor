import numpy as np
import pytest

from evaltutor.retrieval import Library, cosine, recall, select_k


def test_cosine_ignores_scale_and_respects_direction():
    scores = cosine(np.array([[3.0, 0], [0, 2], [-1, 0]]), np.array([2.0, 0]))
    np.testing.assert_allclose(scores, [1, 0, -1])
    for v in [np.zeros(2), np.array([0, np.nan])]:
        with pytest.raises(ValueError):
            cosine(np.eye(2), v)


def test_recall_and_predeclared_selection():
    assert recall(["a", "b"], ["a", "a", "b"], 2) == 0.5
    assert recall(["a", "b"], ["a", "a", "b"], 3) == 1
    assert select_k({1: 0.1, 3: 0.81, 5: 0.92}) == 3
    assert select_k({1: 0.1, 3: 0.2, 5: 0.2}) == 3
    assert select_k({1: 0.1, 3: 0.2, 5: 0.5}) == 5


def test_rank_ties_and_separate_context_budgets():
    library = Library()
    library.matrix = np.eye(len(library.texts))
    vec = np.ones(len(library.ids))
    vec[2] = 2
    hits = library.rank(vec, 3, exclude_family=library.examples["D001"].scenario)
    assert [h["id"] for h in hits] == ["R03", "R01", "R02", "D004", "D005", "D006"]
    for method in ("rag", "few"):
        rules, examples = library.context(method, 3, hits)
        assert len(rules) == len(examples) == 3
    with pytest.raises(ValueError):
        library.rank(vec, 0)


def test_offline_ranking_never_indexes_test_cases():
    lib = Library()
    lib.index()
    assert len(lib.development()["rankings"]) == 30
    hits, stats = lib.search(lib.examples["D003"].item, 1)
    assert hits[1]["id"] == "D003" and hits[1]["score"] == 1
    assert all(h["id"].startswith(("D", "R")) for h in hits)
    assert stats == {}
