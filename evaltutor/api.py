"""The only billable transport. Cache entries and costs commit together."""

import hashlib
import json
import re
import ssl
import time

import httpx
import numpy as np
from openai import APIError, APIStatusError, OpenAI

from .budget import PRICES, Blocked, Budget, configured_limit
from .grading import MAX_OUTPUT, MODEL

EMBED_MODEL = "text-embedding-3-small"
DIMENSIONS = 256


class Unavailable(Exception):
    """Safe to display. Never pass through request bodies, headers or SDK error text."""

    def __init__(self, message, usage=None):
        super().__init__(message)
        self.usage = usage or {"missing_usage": True}


def embedding_body(texts):
    return {"model": EMBED_MODEL, "input": texts, "dimensions": DIMENSIONS, "encoding_format": "float"}


def digest(value) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def estimate(body: dict) -> int:
    """Text only. Reserve one token per serialized UTF-8 byte plus framing and output."""
    model = body.get("model")
    maximum = body.get("max_output_tokens", 0)
    if model == MODEL:
        if type(maximum) is not int or not 0 < maximum <= MAX_OUTPUT:
            raise Blocked("Invalid output limit")
        if (
            not isinstance(body.get("input"), str)
            or body.get("service_tier") != "default"
            or set(body)
            - {
                "input",
                "instructions",
                "model",
                "temperature",
                "reasoning",
                "text",
                "max_output_tokens",
                "service_tier",
                "store",
            }
        ):
            raise Blocked("Only standalone standard-tier text requests are priced")
    elif model != EMBED_MODEL or maximum:
        raise Blocked("Unsupported model or output limit")
    return PRICES[model].cost(len(json.dumps(body).encode()) + 512, maximum)


def embedding_key(text: str) -> str:
    return digest([EMBED_MODEL, DIMENSIONS, text])


def _usage(response, body: dict, elapsed: float) -> dict:
    model = body["model"]
    if not re.fullmatch(re.escape(model) + r"(-\d{4}-\d\d-\d\d)?", response.model):
        raise ValueError("Unexpected model")
    usage = response.usage
    if model == EMBED_MODEL:
        inputs, outputs, cached = usage.prompt_tokens, 0, 0
    else:
        inputs, outputs = usage.input_tokens, usage.output_tokens
        cached = getattr(getattr(usage, "input_tokens_details", None), "cached_tokens", 0) or 0
    cost = PRICES[model].cost(inputs, outputs)
    if (
        inputs < 1
        or outputs > body.get("max_output_tokens", 0)
        or usage.total_tokens != inputs + outputs
        or not 0 <= cached <= inputs
    ):
        raise ValueError("Inconsistent usage")
    return {
        "model": response.model,
        "input_tokens": inputs,
        "output_tokens": outputs,
        "cached_tokens": cached,
        "cost_nano": cost,
        "api_ms": round(elapsed * 1000, 2),
    }


class API:
    def __init__(self, budget: Budget | None = None, client=None):
        self.budget = budget or Budget()
        self.client = client

    def _send(self, body: dict):
        if self.client is None:
            configured_limit()
            self.client = OpenAI(
                base_url="https://api.openai.com/v1",
                max_retries=0,
                timeout=30,
                http_client=httpx.Client(follow_redirects=False, verify=ssl.create_default_context()),
            )
        if body["model"] == EMBED_MODEL:
            return self.client.embeddings.create(**body)
        return self.client.responses.create(**body)

    def _call(self, body: dict, unpack, retry_503=False):
        key = digest(body)
        maximum = estimate(body)
        held = 0
        for attempt in range(1 if retry_503 else 0, 2):
            operation = f"{key}/{attempt}"
            self.budget.reserve(operation, maximum, previous=f"{key}/0" if attempt else None)
            held += maximum
            missing = {"missing_usage": True, "hold_nano": held}
            started = time.perf_counter()
            try:
                response = self._send(body)
            except APIStatusError as exc:
                # Retry only short, explicit rate limits. Retain the first hold.
                delay = exc.response.headers.get("retry-after", "1")
                if (
                    attempt == 0
                    and exc.status_code == 429
                    and exc.code == "rate_limit_exceeded"
                    and delay.isdigit()
                    and 0 < int(delay) <= 5
                ):
                    time.sleep(int(delay))
                    continue
                raise Unavailable(f"API HTTP {exc.status_code}", missing) from None
            except (APIError, httpx.HTTPError, TimeoutError, ValueError, OSError):
                raise Unavailable("API connection or response failure", missing) from None
            try:
                stats = _usage(response, body, time.perf_counter() - started)
                if stats["cost_nano"] > maximum:
                    raise ValueError("Estimate exceeded")
            except (AttributeError, TypeError, ValueError):
                raise Unavailable("Missing or inconsistent model usage", missing) from None
            if held > maximum:
                stats["hold_nano"] = held - maximum
            try:
                entries = unpack(response, stats)
            except (TypeError, AttributeError, ValueError, KeyError, IndexError, OverflowError):
                self.budget.settle(operation, stats["cost_nano"])
                raise Unavailable("Invalid response structure", stats) from None
            self.budget.settle(operation, stats["cost_nano"], entries)
            return entries, stats

    def complete(self, body: dict, *, retry_503=False) -> tuple[str, dict]:
        start = time.perf_counter()
        key = digest(body)
        saved = self.budget.lookup(key)
        if saved:
            return saved["text"], {**saved["stats"], "cache_ms": (time.perf_counter() - start) * 1000}

        def unpack(response, stats):
            text = response.output_text if response.status == "completed" else ""
            return {key: {"text": text or "", "stats": stats}}

        entries, stats = self._call(body, unpack, retry_503=retry_503)
        return entries[key]["text"], stats

    def embed(self, texts: list[str]) -> tuple[np.ndarray, dict]:
        start = time.perf_counter()
        unique = {embedding_key(t): t for t in texts}
        vectors = {key: self.budget.lookup(key) for key in unique}
        missing = [key for key, v in vectors.items() if v is None]
        if missing:
            body = embedding_body([unique[k] for k in missing])

            def unpack(response, stats):
                ordered = sorted(response.data, key=lambda x: x.index)
                if [row.index for row in ordered] != list(range(len(missing))):
                    raise ValueError("Missing vector")
                matrix = np.asarray([row.embedding for row in ordered], dtype=float)
                if matrix.shape != (len(missing), DIMENSIONS) or not np.isfinite(matrix).all():
                    raise ValueError("Bad dimensions or entries")
                if (np.linalg.norm(matrix, axis=1) == 0).any():
                    raise ValueError("Zero vector")
                return dict(zip(missing, matrix.tolist(), strict=True))

            entries, stats = self._call(body, unpack)
            vectors.update(entries)
        else:
            stats = {
                "cache_ms": (time.perf_counter() - start) * 1000,
                "cost_nano": 0,
                "input_tokens": 0,
            }
        return np.asarray([vectors[embedding_key(t)] for t in texts]), stats
