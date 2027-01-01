"""ET48. Freeze the design, journal first attempts, then score the sealed predictions."""

import argparse
import hashlib
import json
import os
import random
import re
import sqlite3
import time
from pathlib import Path

from .api import (
    API,
    DIMENSIONS,
    EMBED_MODEL,
    Unavailable,
    digest,
    embedding_body,
    embedding_key,
    estimate,
)
from .budget import PRICES, USD, Blocked, Budget, configured_limit
from .evaluate import SEED, SNAPSHOT, check_answer, check_archive, check_hits
from .grading import FIXED_EXAMPLES, FIXED_POLICIES, MODEL, request
from .retrieval import Library, query
from .runner import generate, stage_source
from .schemas import DATA, RESULTS, ROOT, Item, read_rows

INPUT = DATA / "v2"
OUT = RESULTS / "v2"
HASHES = {
    "blind_inputs.jsonl": "aed493180c13ca07cb939b00135d20a764ce70239075210cf962a9dc74fd87f9",
    "pairs.jsonl": "f880acbdfdc089111671cb1fc69daa5aea30acda6a67aa192c20657c2c0cd628",
    "provisional_labels.jsonl": "8b49ec20f11c2219882c88e23ad68fdce4986d3eac6cdc12bde5dd70b1950123",
}
# E is a separately scheduled extension to protect the paired factorial.
ARMS = {
    "A": ("fixed", "fixed"),
    "B": ("dense", "fixed"),
    "C": ("fixed", "dense"),
    "D": ("dense", "dense"),
    "E": ("all", "fixed"),
}
K = 5


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def blind_inputs(folder=INPUT):
    for name, expected in HASHES.items():
        if sha(folder / name) != expected:
            raise ValueError(f"Challenge checksum mismatch: {name}")
    items = {}
    for row in read_rows(folder / "blind_inputs.jsonl"):
        key = row.pop("case_id")
        if not re.fullmatch(r"X\d{3}", key) or key in items:
            raise ValueError("Invalid blind ID")
        items[key] = Item.model_validate(row)
    # Discard everything except membership. No scoring annotations are joined here.
    groups = [r["case_ids"] for r in read_rows(folder / "pairs.jsonl")]
    if (
        len(groups) != 24
        or len(items) != 48
        or any(len(g) != 2 for g in groups)
        or sorted(i for g in groups for i in g) != sorted(items)
    ):
        raise ValueError("Expected a partition of 48 inputs into 24 pairs")
    return items, groups


def select(lib, arm, hits):
    policy, example = ARMS[arm]
    if "dense" in (policy, example):
        check_hits(lib, hits, K)
    rules = (
        [h["id"] for h in hits[:K]]
        if policy == "dense"
        else (list(lib.rules) if policy == "all" else list(FIXED_POLICIES))
    )
    demos = [h["id"] for h in hits[K:]] if example == "dense" else list(FIXED_EXAMPLES)
    return [lib.rules[k] for k in rules], [lib.examples[k] for k in demos]


def blocks(groups, include_e):
    rng = random.Random(SEED)
    pairs = rng.sample(groups, len(groups))
    for pair in pairs:
        yield [(i, a) for i in pair for a in ["search", *rng.sample("ABCD", 4)]]
    if include_e:
        for pair in pairs:
            yield [(i, "E") for i in pair]


def plan_cost(lib, items, groups, include_e):
    """Bound each dense context by its longest possible documents in serialized bytes."""
    sample = next(iter(items.values()))
    rules = sorted(lib.rules.values(), key=lambda p: estimate(request(sample, [p], [])), reverse=True)
    demos = sorted(
        lib.examples.values(), key=lambda d: estimate(request(sample, [], [d])), reverse=True
    )
    longest = [
        {"id": key, "score": 1.0}
        for key in [p.id for p in rules[:K]] + [d.case_id for d in demos[: len(FIXED_EXAMPLES)]]
    ]
    bounds = []
    for block in blocks(groups, include_e):
        total = 0
        for key, arm in block:
            item = items[key]
            body = (
                embedding_body([query(item)])
                if arm == "search"
                else request(item, *select(lib, arm, longest))
            )
            total += estimate(body)
        bounds.append(total)
    # Rounded up from v1 prompt lengths and completions, plus ~300 tokens for seven rules.
    grade = PRICES[MODEL]
    dense = PRICES[EMBED_MODEL]
    embedding = dense.cost(1116 + 30 * len(items))
    base = embedding + len(items) * 4 * grade.cost(600, 70)
    extra = len(items) * grade.cost(900, 70) if include_e else 0
    index = estimate(embedding_body(lib.texts))
    return {
        "expected_nano": base + extra,
        "embedding_expected_nano": embedding,
        "index_bound": index,
        "pair_bounds": bounds,
        "first_attempt_bound": sum(bounds) + index,
        "peak_with_retry": 2 * max(bounds + [index]),
        "planning_threshold": max(
            base + 2 * max(bounds[:24]), base + extra + 2 * max(bounds[24:], default=0)
        ),
    }


def manifest(lib, items, groups, include_e):
    check_archive()
    if len(lib.rules) != 12 or len(lib.examples) != 30:
        raise ValueError("Unexpected corpus")
    sample = next(iter(items.values()))
    return {
        "version": "ET48-1",
        "inputs": HASHES["blind_inputs.jsonl"],
        "annotations": {"pairs": HASHES["pairs.jsonl"], "labels": HASHES["provisional_labels.jsonl"]},
        "policies": sha(DATA / "knowledge_base.jsonl"),
        "examples": sha(DATA / "development.jsonl"),
        "renderer": sha(ROOT / "evaltutor/grading.py"),
        "retriever": sha(ROOT / "evaltutor/retrieval.py"),
        "request_template": digest(request(sample, *select(lib, "A", []))),
        "model": MODEL,
        "snapshot": SNAPSHOT,
        "embedding": [EMBED_MODEL, DIMENSIONS, "float"],
        "corpus": lib.fingerprint(EMBED_MODEL),
        "fixed": [list(FIXED_POLICIES), list(FIXED_EXAMPLES)],
        "selection": {
            "k": K,
            "examples": 3,
            "arms": {m: list(v) for m, v in ARMS.items() if m != "E" or include_e},
        },
        "include_e": include_e,
        "seed": SEED,
        "order": [[list(step) for step in b] for b in blocks(groups, include_e)],
        "pricing_nano_per_token": {
            MODEL: [PRICES[MODEL].input_rate, 75, PRICES[MODEL].output_rate],
            EMBED_MODEL: [PRICES[EMBED_MODEL].input_rate, 0],
        },
        "plan": plan_cost(lib, items, groups, include_e),
        "scoring": {
            "version": 1,
            "primary": "D-A macro_f1",
            "labels": ["correct", "incorrect", "needs_clarification"],
            "bootstrap_seed": SEED,
            "both_correct": ["change", "preserve"],
            "other_counts": [
                "false approvals",
                "explicit rejections",
                "clarification recall",
                "failures",
            ],
            "failures": "miss",
            "unit": "whole pair",
            "draws": 10000,
            "percentiles": [2.5, 97.5],
            "exploratory": ["B-A", "D-C", "C-A", "D-B"] + (["E-A"] if include_e else []),
        },
    }


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(obj, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def design(lib, items, groups, folder=OUT, *, freeze=False, available=0):
    path = folder / "manifest.json"
    if not path.exists():
        if not freeze or (folder / "predictions.json").exists():
            raise ValueError("Missing pre-run manifest")
        full = manifest(lib, items, groups, True)
        selected = (
            full
            if available >= full["plan"]["planning_threshold"]
            else manifest(lib, items, groups, False)
        )
        folder.mkdir(parents=True, exist_ok=True)
        write_json(path, selected)
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved != manifest(lib, items, groups, saved["include_e"]):
        raise ValueError("Frozen ET48 design changed")
    return saved


def checkpoint(path, state):
    write_json(path, {"sha256": digest(state), "run": state})


def verify_step(event, item, lib, hits, search_error):
    arm = event["method"]
    if arm == "search":
        if event["query_hash"] != embedding_key(query(item)):
            raise ValueError("Search input changed")
        if event["error"] is None:
            check_hits(lib, event["hits"], K)
        elif event["hits"]:
            raise ValueError("Unexpected hits for a failed search")
        if event["embedding"].get("model", EMBED_MODEL) != EMBED_MODEL:
            raise ValueError("Embedding model drift")
        return
    if search_error and arm in "BCD":
        if (
            event["error"] != "retrieval_failed"
            or event["feedback"] is not None
            or "request_hash" in event
            or "generation" in event
        ):
            raise ValueError("Unmatched retrieval failure")
        return
    rules, examples = select(lib, arm, hits)
    if (
        event["policies"] != [p.id for p in rules]
        or event["examples"] != [e.case_id for e in examples]
        or event["request_hash"] != digest(request(item, rules, examples))
    ):
        raise ValueError("Grading input or selection changed")
    check_answer(event, rules)
    usage = event["generation"]
    if ("cost_nano" in usage and usage.get("model") != SNAPSHOT) or event["source"] != stage_source(
        event
    ):
        raise ValueError("Generation model or source changed")


def restore(path, spec, lib, items):
    if not path.exists():
        if (path.parent / "summary.json").exists():
            raise ValueError("Sealed predictions are missing")
        return {"experiment": digest(spec), "index": None, "events": [], "sealed": False}
    payload = json.loads(path.read_text(encoding="utf-8"))
    state = payload["run"]
    if digest(state) != payload["sha256"] or state["experiment"] != digest(spec):
        raise ValueError("Predictions or experiment ID changed")
    summary = path.parent / "summary.json"
    if (
        summary.exists()
        and json.loads(summary.read_text(encoding="utf-8"))["predictions"] != payload["sha256"]
    ):
        raise ValueError("Predictions no longer match sealed summary")
    plan = [step for block in spec["order"] for step in block]
    events = state["events"]
    if len(events) > len(plan) or (state["sealed"] and len(events) != len(plan)):
        raise ValueError("Unexpected or missing steps")
    if not state["index"] or state["index"].get("model", EMBED_MODEL) != EMBED_MODEL:
        raise ValueError("Missing index or wrong model")
    searches = {}
    for event, (key, arm) in zip(events, plan):
        if (event["case_id"], event["method"]) != (key, arm):
            raise ValueError("Unexpected pair, item or arm")
        previous = searches.get(key, {})
        verify_step(event, items[key], lib, previous.get("hits", []), previous.get("error"))
        if arm == "search":
            searches[key] = event
    return state


def step(key, item, arm, lib, api, search):
    start = time.perf_counter()
    event = {"case_id": key, "method": arm, "error": None}
    if arm == "search":
        event["query_hash"] = embedding_key(query(item))
        try:
            event["hits"], event["embedding"] = lib.search(item, K, api)
        except Unavailable as exc:
            event.update(error=str(exc), hits=[], embedding=exc.usage)
    else:
        event["feedback"] = None
        if arm in "BCD" and search["error"]:
            event.update(error="retrieval_failed", source="unavailable")
        else:
            rules, demos = select(lib, arm, search.get("hits", []))
            event.update(policies=[p.id for p in rules], examples=[e.case_id for e in demos])
            generate(event, request(item, rules, demos), rules, api)
            event["source"] = stage_source(event)
    event["latency_ms"] = round((time.perf_counter() - start) * 1000, 3)
    return event


def room(budget):
    return min(configured_limit(), budget.cap) - sum(budget.totals())


def collect(folder, spec, lib, items, api):
    path = folder / "predictions.json"
    state = restore(path, spec, lib, items)
    if state["sealed"]:
        return state
    if api.budget.anchor is None:
        raise Blocked("ET48 requires the original checkpoint")
    plan, events = spec["plan"], state["events"]
    indexed = all(api.budget.lookup(embedding_key(t)) is not None for t in lib.texts)
    if state["index"] and not indexed:
        raise Blocked("Original index cache missing")
    if not indexed and room(api.budget) < 2 * (plan["index_bound"] + plan["pair_bounds"][0]):
        raise Blocked("Insufficient headroom for index and first pair")
    if len(events) < sum(len(b) for b in spec["order"][:24]):
        stats = lib.index(api)
        if not state["index"]:
            state["index"] = stats
            checkpoint(path, state)
    searches = {e["case_id"]: e for e in events if e["method"] == "search"}
    offset = 0
    for number, block in enumerate(spec["order"]):
        completed = len(events) - offset
        offset += len(block)
        if completed >= len(block):
            continue
        # Two reservations per stage cover the existing single bounded rate-limit retry.
        if room(api.budget) < 2 * plan["pair_bounds"][number]:
            raise Blocked("Stopped before an unaffordable pair. Existing attempts retained.")
        for key, arm in block[completed:]:
            search = searches.get(key, {})
            event = step(key, items[key], arm, lib, api, search)
            events.append(event)
            checkpoint(path, state)
            verify_step(event, items[key], lib, search.get("hits", []), search.get("error"))
            if arm == "search":
                searches[key] = event
            if event["error"] in (
                "API HTTP 401",
                "API HTTP 403",
                "API HTTP 404",
                "API HTTP 429",
                "Missing or inconsistent model usage",
            ):
                raise Blocked("Check access, rate limits or model. Attempt retained.")
        spent, held = api.budget.totals()
        print(
            f"Block {number + 1}/{len(spec['order'])} estimated=${spent / USD:.8f} holds=${held / USD:.8f}",
            flush=True,
        )
        if sum(bool(e["error"]) for e in events[-len(block) :]) >= 2:
            raise Blocked("Multiple failures in a pair. Review availability before resuming.")
    state["sealed"] = True
    checkpoint(path, state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--live", action="store_true")
    parser.add_argument(
        "--freeze", action="store_true", help="Write the pre-study design once with --dry-run"
    )
    parser.add_argument(
        "--confirmed-credit",
        action="store_true",
        help="Eligible credit covers $0.25 above the $20 reserve, no cash fallback",
    )
    parser.add_argument(
        "--confirmed-access-pricing",
        action="store_true",
        help="Dedicated access and frozen standard prices verified",
    )
    parser.add_argument(
        "--review",
        type=Path,
        action="append",
        default=[],
        help="Private ET48 export for offline scoring",
    )
    args = parser.parse_args()
    if args.freeze and not args.dry_run:
        parser.error("Freeze only during a dry run")
    if args.live and not (args.confirmed_credit and args.confirmed_access_pricing):
        parser.error(
            "Verify promotional coverage, no cash fallback, protected reserve, model access and prices"
        )
    if args.review and (args.live or args.dry_run or len(args.review) > 2):
        parser.error("Score one or two private exports in a separate offline replay")
    try:
        lib = Library()
        items, groups = blind_inputs()
        budget = Budget.study() if args.freeze or args.live else None
        spec = design(lib, items, groups, freeze=args.freeze, available=room(budget) if budget else 0)
        path = OUT / "predictions.json"
        state = restore(path, spec, lib, items)
        if args.dry_run:
            plan = spec["plan"]
            print("Frozen arms", list(spec["selection"]["arms"]), "24 pairs, 48 shared queries")
            for field, n in plan.items():
                if field != "pair_bounds":
                    print(f"{field}: ${n / USD:.8f}")
            print("Maximum A-D pair with retry", 2 * max(plan["pair_bounds"][:24]) / USD)
            if spec["include_e"]:
                print("Maximum E pair with retry", 2 * max(plan["pair_bounds"][24:]) / USD)
            print("Saved steps", len(state["events"]), "No requests sent.")
            return
        if args.live:
            collect(OUT, spec, lib, items, API(budget))
            state = restore(path, spec, lib, items)
        if not state["sealed"]:
            print(f"Unsealed study. {len(state['events'])} steps. No annotation join.")
            return
        from .paired import analyze

        result = analyze(state, spec, INPUT, args.review)
        if args.live:
            write_json(OUT / "summary.json", result)
        elif (
            not args.review
            and (OUT / "summary.json").exists()
            and json.loads((OUT / "summary.json").read_text(encoding="utf-8")) != result
        ):
            raise ValueError("Saved study summary does not match predictions")
        print(json.dumps(result, indent=2, allow_nan=False))
    except (Blocked, Unavailable, ValueError, KeyError, OSError, sqlite3.Error) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
