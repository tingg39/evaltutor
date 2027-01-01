"""Offline ET48 scoring. Read annotations only after checking the sealed run."""

import json
from collections import Counter

import numpy as np
import pandas as pd

from .api import digest
from .metrics import FAILURE, charges, classification
from .schemas import LABELS, policies, read_rows


def review(path, ids):
    export = json.loads(path.read_text(encoding="utf-8"))
    rows = export["rows"]
    if (
        export.get("version") != "ET48-v1"
        or len(rows) != len(ids)
        or {r["case_id"] for r in rows} != ids
        or any(r["grade"] not in (*LABELS, None) for r in rows)
    ):
        raise ValueError("Review needs each ID once and valid grades or null")
    grades = {r["case_id"]: r["grade"] for r in rows if r["grade"] is not None}
    if not grades or len(grades) != export["completed"]:
        raise ValueError("Check completed review count")
    return grades


def agreement(first, second):
    common = sorted(first.keys() & second.keys())
    n = len(common)
    different = [i for i in common if first[i] != second[i]]
    a, b = (Counter(r[i] for i in common) for r in (first, second))
    expected = sum(a[v] * b[v] for v in LABELS)
    denominator = n * n - expected
    return {
        "overlap": n,
        "agree": n - len(different),
        "agreement": 1 - len(different) / n if n else None,
        "disagreements": different,
        "kappa": 1 - n * len(different) / denominator if denominator else None,
    }


def counts(table):
    m = np.asarray(table)
    return {
        "matches": [int(np.trace(m)), int(m.sum())],
        "false_approvals": [int(m[1:, 0].sum()), int(m[1:].sum())],
        "explicit_rejections": [int(m[0, 1]), int(m[0].sum())],
        "clarification_recall": [int(m[2, 2]), int(m[2].sum())],
        "failures": [int(m[:, 3].sum()), int(m.sum())],
    }


def score(events, spec, pairs, truth):
    arms = list(spec["selection"]["arms"])
    group = {i: r["pair_id"] for r in pairs for i in r["case_ids"]}
    records = []
    for e in events:
        i, arm = e["case_id"], e["method"]
        if arm == "search" or i not in truth:
            continue
        label = (e["feedback"] or {}).get("grade", FAILURE)
        records.append(
            {
                "case_id": i,
                "scenario": group[i],
                "method": arm,
                "prediction": label,
                "truth": truth[i],
                "accurate": label == truth[i],
                "error": e["error"],
            }
        )
    df = pd.DataFrame(records)
    models, contrasts = classification(df, spec["scoring"]["draws"], arms, operations=False)
    ok = df.pivot(index="case_id", columns="method", values="accurate").sort_index()
    if ok.isna().any().any() or len(ok) != len(truth):
        raise ValueError("Unmatched grading arms")
    for arm, model in models.items():
        model.update(counts(model["confusion"]))
        model["both_correct"] = {}
        for relationship in ("change", "preserve"):
            eligible = [
                p["case_ids"]
                for p in pairs
                if p["relationship"] == relationship and all(i in truth for i in p["case_ids"])
            ]
            n = sum(bool(ok.loc[group_ids, arm].all()) for group_ids in eligible)
            model["both_correct"][relationship] = [n, len(eligible)]
    for c in contrasts.values():
        c["ties"] = len(ok) - c["wins"] - c["losses"]
    config = spec["scoring"]
    helpful = ok.index[ok.D & ~ok.A].tolist()
    wrong = ok.index[~ok.D & ok.A].tolist() or ok.index[~ok.D].tolist()
    return {
        "replies": len(ok),
        "pairs_represented": df.scenario.nunique(),
        "arms": models,
        "primary_D-A": contrasts["D-A"],
        "exploratory": {m: contrasts[m] for m in config["exploratory"]},
        "D_fixes_A": helpful[:1],
        "D_miss": wrong[:1],
    }


def operations(state, arms):
    """Transport totals count each query once. Standalone times add the shared lookup to B/C/D."""
    events = state["events"]
    searches = {e["case_id"]: e for e in events if e["method"] == "search"}
    stages = [state["index"]] + [
        e[key] for e in events for key in ("embedding", "generation") if key in e
    ]
    costs = [charges(s) for s in stages]
    results = {k: sum(c[k] for c in costs) for k in ("reported", "new", "held", "missing")}
    results["shared_embedding_nano"] = sum(charges(e["embedding"])["new"] for e in searches.values())
    results["query_tokens"] = sum(e["embedding"].get("input_tokens", 0) for e in searches.values())
    results["index_nano"] = charges(state["index"])["new"]
    results["arms"] = {}
    for arm in arms:
        cold, elapsed, usage = [], [], []
        for e in events:
            if e["method"] != arm:
                continue
            search = searches[e["case_id"]] if arm in "BCD" else None
            stats = e.get("generation", {})
            if stats:
                usage.append(stats)
            if "cache_ms" in stats or not stats:
                continue
            elapsed.append(e["latency_ms"])
            if not search or "cache_ms" not in search["embedding"]:
                cold.append(e["latency_ms"] + (search["latency_ms"] if search else 0))
        paid = [u for u in usage if "cache_ms" not in u]
        results["arms"][arm] = {
            "identical_request_hits": len(usage) - len(paid),
            "new_generation_nano": sum(charges(u)["new"] for u in paid),
            "input_tokens": sum(u.get("input_tokens", 0) for u in paid),
            "output_tokens": sum(u.get("output_tokens", 0) for u in paid),
            "generation_n": len(elapsed),
            "mean_generation_step_ms": float(np.mean(elapsed)) if elapsed else None,
            "cold_n": len(cold),
            "standalone_mean_ms": float(np.mean(cold)) if cold else None,
            "standalone_p95_ms": float(np.percentile(cold, 95)) if cold else None,
        }
    return results


def analyze(state, spec, folder, reviews=()):
    if not state["sealed"] or state["experiment"] != digest(spec):
        raise ValueError("Seal predictions before loading annotations")
    pairs = read_rows(folder / "pairs.jsonl")
    labels = read_rows(folder / "provisional_labels.jsonl")
    ids = {e["case_id"] for e in state["events"]}
    truth = {r["case_id"]: r["expected"] for r in labels}
    allowed = {p.id for p in policies()}
    if (
        len(labels) != 48
        or set(truth) != ids
        or set(truth.values()) - set(LABELS)
        or any(not r["rule_ids"] or set(r["rule_ids"]) - allowed for r in labels)
        or len({p["pair_id"] for p in pairs}) != 24
        or Counter(p["relationship"] for p in pairs) != {"change": 18, "preserve": 6}
    ):
        raise ValueError("Invalid provisional annotations")
    result = {
        "predictions": digest(state),
        "provisional": score(state["events"], spec, pairs, truth),
        "usage_nano": operations(state, spec["selection"]["arms"]),
    }
    if reviews:
        if len({p.resolve() for p in reviews}) != len(reviews):
            raise ValueError("Use separate exports")
        grades = [review(p, ids) for p in reviews]
        result["private_scores"] = [score(state["events"], spec, pairs, g) for g in grades]
        if len(grades) == 2:
            result["pre_adjudication"] = agreement(*grades)
    return result
