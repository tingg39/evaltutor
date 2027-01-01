import copy

import numpy as np
import pytest
from sklearn.metrics import precision_recall_fscore_support

from evaltutor.metrics import COLUMNS, frame, scores, summarize
from evaltutor.schemas import LABELS, METHODS, cases


def test_matrix_scores_agree_with_sklearn_including_abstentions():
    table = np.array([[2, 1, 1, 1], [1, 3, 0, 0], [0, 1, 2, 1]])
    truth, prediction = [], []
    for i, j in np.ndindex(table.shape):
        truth.extend([LABELS[i]] * table[i, j])
        prediction.extend([COLUMNS[j]] * table[i, j])
    metrics = scores(table)
    p, r, f1, _ = precision_recall_fscore_support(truth, prediction, labels=LABELS, average=None)
    np.testing.assert_allclose(metrics["precision"], p)
    np.testing.assert_allclose(metrics["recall"], r)
    assert np.isclose(metrics["macro_f1"], f1.mean())
    assert np.isclose(metrics["accuracy"], 7 / 13)


def trials():
    # First six synthetic references: C, C, C, I, I, N. Three different misses plus one failure.
    output = ["correct", "needs_clarification", "incorrect", "correct", "incorrect", None]
    rows = []
    for example, prediction in zip(cases("evaluation")[:6], output, strict=True):
        block = []
        for method in METHODS:
            label = example.expected if method == "rag" else prediction
            block.append(
                {
                    "method": method,
                    "error": None if label else "invalid_output",
                    "feedback": {"grade": label} if label else None,
                    "latency_ms": 45,
                    "source": "live",
                    "hits": [{"id": i} for i in example.rule_ids],
                    "generation": {
                        "input_tokens": 100,
                        "cached_tokens": 20,
                        "output_tokens": 10,
                        "api_ms": 42,
                        "cost_nano": 120000,
                    },
                }
            )
        rows.append({"case_id": example.case_id, "trials": block})
    return rows


def test_exact_denominators_and_family_bootstrap():
    summary = summarize(frame(trials()), 3, draws=100)
    model = summary["models"]["few"]
    assert model["accuracy"] == 2 / 6
    assert model["false_acceptance"] == 1 / 3
    assert model["false_rejection"] == 1 / 3  # Clarifying a correct response is not rejecting it.
    assert model["clarification_rate"] == 1 / 6
    assert model["invalid_rate"] == model["failure_rate"] == 1 / 6
    assert model["confusion"][2] == [0, 0, 0, 1]
    assert model["usd_per_1000"] == pytest.approx(0.1065)
    delta = summary["paired"]["rag-few"]
    assert delta["wins"] == 4 and delta["losses"] == 0
    assert summary["families"] == 1  # Resampling one family cannot create variation.
    np.testing.assert_allclose(delta["accuracy_ci"], [4 / 6, 4 / 6])
    assert summary["paired"]["few-zero"]["macro_f1_ci"] == [0, 0]


def test_reject_missing_methods_or_duplicate_cases():
    rows = trials()
    missing = copy.deepcopy(rows)
    missing[0]["trials"].pop()
    for data in (missing, [*rows, rows[0]]):
        with pytest.raises(ValueError):
            frame(data)


def test_cached_latency_does_not_dilute_live_latency():
    rows = trials()
    rows[0]["trials"][2].update(source="cached", latency_ms=2)
    result = summarize(frame(rows), 5, draws=12)["models"]["few"]
    assert result["mean_ms"] == result["p95_ms"] == 45
    assert result["cache_n"] == 1 and result["cache_mean_ms"] == 2
    assert result["timed_n"] == 5 and result["input_tokens"] == 500
