import json
from types import SimpleNamespace

from streamlit.testing.v1 import AppTest

from evaltutor import api
from evaltutor.budget import Budget
from evaltutor.schemas import ROOT


def app():
    page = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    assert not page.exception
    return page


def submit(page, text):
    page.text_area[0].set_value(text)
    page.button[0].click().run()
    assert not page.exception
    return page.session_state["current"]


def test_offline_views_and_empty_reply():
    page = app()
    assert not page.toggle
    assert page.session_state["current"][3] == "E003"
    assert len(page.tabs) == 4
    assert (
        submit(page, "Maybe seven or ten.")[1]["rules"]["feedback"]["grade"] == "needs_clarification"
    )
    assert any("Needs clarification" in info.value for info in page.info)
    from app import guidance

    prompt, answer = guidance(page.session_state["current"][0], "needs_clarification")
    assert "?" in prompt and answer is None and "seven" not in prompt.lower()
    assert submit(page, "   ") is None
    assert page.warning
    assert submit(page, "At seven.")[3] == "E002"
    for view in ["By grade", "By category", "Retrieval", "Retries", "Error cases"]:
        page.get("segmented_control")[0].set_value(view).run()
        assert not page.exception


def test_live_reruns_are_idempotent(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "offline-fixture")
    monkeypatch.setenv("EVALTUTOR_LIVE", "1")
    monkeypatch.setenv("EVALTUTOR_MAX_COST_USD", "1.00")
    monkeypatch.setattr(api, "Budget", lambda: Budget(tmp_path / "app.sqlite"))
    requests = []

    def fake_send(self, body):
        requests.append(body)
        if body["model"] == api.EMBED_MODEL:
            rows = [
                SimpleNamespace(index=i, embedding=[i + 1] + [1] * (api.DIMENSIONS - 1))
                for i in range(len(body["input"]))
            ]
            return SimpleNamespace(
                model=api.EMBED_MODEL,
                data=rows,
                usage=SimpleNamespace(prompt_tokens=100, total_tokens=100),
            )
        feedback = {
            "grade": "incorrect",
            "intent": "A time",
            "explanation": "Check the time.",
            "suggestion": "At seven.",
            "rule_ids": [],
        }
        return SimpleNamespace(
            model=api.MODEL,
            status="completed",
            output_text=json.dumps(feedback),
            usage=SimpleNamespace(input_tokens=350, output_tokens=30, total_tokens=380),
        )

    monkeypatch.setattr(api.API, "_send", fake_send)
    page = app()
    page.toggle[0].set_value(True).run()
    submit(page, "At seven.")
    assert not requests
    text = "At ten in the morning, thank you."
    assert submit(page, text)[2] == "Live run"
    assert len(requests) == 5  # One batched index, one query, three grading requests.
    page.run()
    page.selectbox[2].select("rag").run()
    assert submit(page, text)[2] == "Local cache"
    assert len(requests) == 5
