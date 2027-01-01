import json
from unittest.mock import Mock

import httpx
import numpy as np
import pytest
from openai import OpenAI

from evaltutor.api import API, DIMENSIONS, Unavailable, embedding_key, estimate
from evaltutor.budget import Blocked, Budget
from evaltutor.grading import request
from evaltutor.schemas import cases


@pytest.fixture
def gateway(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "offline-fixture")
    monkeypatch.setenv("EVALTUTOR_LIVE", "1")
    monkeypatch.setenv("EVALTUTOR_MAX_COST_USD", "1.00")
    handler = Mock()
    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client = OpenAI(api_key="offline-fixture", max_retries=0, http_client=http)
        yield API(Budget(tmp_path / "spend.db"), client), handler


def make_request():
    return request(cases("development")[0].item, [], [])


def completion():
    return {
        "model": "gpt-5.4-mini-2026-03-17",
        "status": "completed",
        "output": [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "{}"}]}
        ],
        "usage": {
            "input_tokens": 100,
            "output_tokens": 10,
            "total_tokens": 110,
            "input_tokens_details": {"cached_tokens": 0},
        },
    }


def test_reserve_before_transport_and_cache_by_full_request(gateway):
    api, handler = gateway
    body = make_request()

    def success(req):
        assert req.url.path == "/v1/responses"
        assert api.budget.totals()[1] == estimate(body)
        return httpx.Response(200, json=completion())

    handler.side_effect = success
    value, stats = api.complete(body)
    assert value == "{}" and stats["api_ms"] >= 0
    assert api.budget.totals() == (120_000, 0)
    assert "cache_ms" in api.complete(body)[1]
    assert handler.call_count == 1
    body["instructions"] += " Test."
    api.complete(body)
    assert handler.call_count == 2 and api.budget.totals() == (240_000, 0)


def test_cache_only_changed_vectors_and_restore_order(gateway, monkeypatch):
    api, handler = gateway

    def reply(req):
        sent = json.loads(req.content)
        rows = [
            {"index": i, "embedding": [float(len(t))] * DIMENSIONS, "object": "embedding"}
            for i, t in enumerate(sent["input"])
        ]
        return httpx.Response(
            200,
            json={
                "model": sent["model"],
                "object": "list",
                "data": rows[::-1],
                "usage": {"prompt_tokens": 4, "total_tokens": 4},
            },
        )

    handler.side_effect = reply
    matrix, _ = api.embed(["abcd", "abc", "abcd"])
    np.testing.assert_allclose(matrix[:, 0], [4, 3, 4])
    api.embed(["abc", "new"])
    assert json.loads(handler.call_args.args[0].content)["input"] == ["new"]
    _, stats = api.embed(["new", "abc"])
    assert stats["cost_nano"] == 0 and "cache_ms" in stats and handler.call_count == 2
    key = embedding_key("new")
    monkeypatch.setattr("evaltutor.api.EMBED_MODEL", "other")
    assert key != embedding_key("new")


def test_timeout_leaves_hold_and_no_duplicate_or_secret(gateway):
    api, handler = gateway
    body = make_request()
    handler.side_effect = httpx.ReadTimeout("offline-fixture")
    with pytest.raises(Unavailable) as error:
        api.complete(body)
    assert "offline-fixture" not in str(error.value)
    assert api.budget.totals() == (0, estimate(body))
    with pytest.raises(Blocked):
        api.complete(body)
    assert handler.call_count == 1


def test_invalid_usage_retains_hold(gateway):
    api, handler = gateway
    response = completion()
    response["usage"]["total_tokens"] = 0
    handler.return_value = httpx.Response(200, json=response)
    with pytest.raises(Unavailable):
        api.complete(make_request())
    assert api.budget.totals() == (0, estimate(make_request()))


def test_invalid_embedding_is_charged_and_never_cached(gateway):
    api, handler = gateway
    handler.return_value = httpx.Response(
        200,
        json={
            "model": "text-embedding-3-small",
            "object": "list",
            "data": [{"index": 0, "embedding": [0] * DIMENSIONS, "object": "embedding"}],
            "usage": {"prompt_tokens": 1, "total_tokens": 1},
        },
    )
    with pytest.raises(Unavailable):
        api.embed(["hello"])
    assert api.budget.totals() == (20, 0)
    assert api.budget.lookup(embedding_key("hello")) is None


def test_at_most_one_rate_limit_retry_and_both_count(gateway, monkeypatch):
    monkeypatch.setattr("evaltutor.api.time.sleep", lambda _: None)
    api, handler = gateway
    handler.side_effect = lambda _: httpx.Response(
        429, json={"error": {"code": "rate_limit_exceeded", "message": "offline-fixture"}}
    )
    with pytest.raises(Unavailable, match="HTTP 429"):
        api.complete(make_request())
    assert api.budget.totals() == (0, 2 * estimate(make_request()))
    assert handler.call_count == 2


def test_closed_gate_and_invalid_model_block_transport(gateway, monkeypatch):
    api, handler = gateway
    body = make_request()
    for patch in [
        {"model": "another-model"},
        {"max_output_tokens": 999_999},
        {"max_output_tokens": -1},
        {"service_tier": "priority"},
        {"tools": [{"type": "web_search"}]},
        {"previous_response_id": "other"},
    ]:
        with pytest.raises(Blocked):
            api.complete({**body, **patch})
    monkeypatch.setenv("EVALTUTOR_LIVE", "0")
    with pytest.raises(Blocked):
        api.complete(body)
    with pytest.raises(Blocked):
        api.embed(["text"])
    handler.assert_not_called()


def test_503_recovery_requires_identical_unresolved_first_call(gateway):
    api, handler = gateway
    body = make_request()
    with pytest.raises(Blocked):
        api.complete(body, retry_503=True)
    handler.assert_not_called()
    handler.return_value = httpx.Response(503, json={"error": {"message": "try later"}})
    with pytest.raises(Unavailable):
        api.complete(body)
    with pytest.raises(Blocked):
        api.complete({**body, "input": "changed"}, retry_503=True)
    with pytest.raises(Unavailable):
        api.complete(body, retry_503=True)
    with pytest.raises(Blocked):
        api.complete(body, retry_503=True)
    assert handler.call_count == 2
    assert api.budget.totals() == (0, 2 * estimate(body))
