"""No test may rely on a real key, the real ledger or a network connection."""

import socket

import pytest


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("EVALTUTOR_LIVE", "0")

    def deny_network(*args, **kwargs):
        raise AssertionError("Unexpected network request during an offline test")

    monkeypatch.setattr(socket.socket, "connect", deny_network)
