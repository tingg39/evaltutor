"""A trial returns feedback or an explicit system failure. Timing includes retrieval."""

import time

from .api import API, Unavailable, digest
from .grading import baseline, parse_feedback, request
from .retrieval import Library
from .schemas import Item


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
            feedback = baseline(item)
        else:
            if api is None:
                raise Unavailable("Offline")
            hits = []
            if method == "rag":
                hits, usage = library.search(item, k, api)
                trial.update(hits=hits, embedding=usage)
            rules, examples = library.context(method, k, hits)
            body = request(item, rules, examples)
            trial["request_hash"] = digest(body)
            raw, usage = api.complete(body)
            trial["generation"] = usage
            feedback = parse_feedback(raw, rules)
        trial["feedback"] = feedback.model_dump()
    except Unavailable as exc:
        trial["error"] = str(exc)
    except ValueError:
        trial["error"] = "invalid_output" if "generation" in trial else "invalid_context"
    timings = [trial[key] for key in ("embedding", "generation") if key in trial]
    if any("cache_ms" in t for t in timings):
        trial["source"] = "cached" if all("cache_ms" in t for t in timings) else "mixed"
    trial["latency_ms"] = round((time.perf_counter() - start) * 1000, 3)
    return trial
