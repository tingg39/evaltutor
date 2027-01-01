"""A trial returns feedback or an explicit system failure. Timing includes retrieval."""

import time

from .api import API, Unavailable, digest
from .grading import baseline, parse_feedback, request
from .retrieval import Library
from .schemas import Item


def stage_source(trial):
    stages = [trial[key] for key in ("embedding", "generation") if key in trial]
    cached = sum("cache_ms" in t for t in stages)
    if not cached:
        return "local" if trial["method"] == "rules" else "live"
    return "cached" if cached == len(stages) else "mixed"


def generate(trial, body, rules, api):
    """Keep metered usage even when parsing fails or the transport leaves a hold."""
    trial["request_hash"] = digest(body)
    try:
        raw, trial["generation"] = api.complete(body)
        trial["feedback"] = parse_feedback(raw, rules).model_dump()
    except Unavailable as exc:
        trial.update(error=str(exc), generation=exc.usage)
    except ValueError:
        trial["error"] = "invalid_output"


def grade(item: Item, method: str, library: Library, k: int, api: API | None = None) -> dict:
    start = time.perf_counter()
    trial = {
        "method": method,
        "feedback": None,
        "error": None,
        "source": "local" if method == "rules" else "live",
    }
    try:
        if method == "rules":
            trial["feedback"] = baseline(item).model_dump()
        else:
            if api is None:
                raise Unavailable("Offline")
            hits = []
            if method == "rag":
                hits, usage = library.search(item, k, api)
                trial.update(hits=hits, embedding=usage)
            rules, examples = library.context(method, k, hits)
            body = request(item, rules, examples)
            generate(trial, body, rules, api)
    except Unavailable as exc:
        trial["error"] = str(exc)
        if method == "rag" and api is not None:
            trial["embedding"] = exc.usage
    except ValueError:
        trial["error"] = "invalid_context"
    trial["source"] = stage_source(trial)
    trial["latency_ms"] = round((time.perf_counter() - start) * 1000, 3)
    return trial
