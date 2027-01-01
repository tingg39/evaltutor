"""Replay saved trials. All uncertainty estimates resample entire scenario families."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .budget import USD
from .grading import FIXED_POLICIES
from .retrieval import Library, recall
from .schemas import LABELS, METHODS, RESULTS, cases

FAILURE = "failure"
COLUMNS = (*LABELS, FAILURE)


def charges(stage, cached=False):
    """Application hits carry original generation stats. Provider cache hits still cost money."""
    reported = stage.get("cost_nano", 0) - 675 * stage.get("cached_tokens", 0)
    hit = cached or "cache_ms" in stage
    return {
        "reported": reported,
        "new": 0 if hit else reported,
        "held": 0 if hit else stage.get("hold_nano", 0),
        "missing": int(not hit and stage.get("missing_usage", False)),
    }


def stage_totals(df):
    return {
        key: int(df[key].sum())
        for key in (
            "new_generation_nano",
            "new_embedding_nano",
            "cost_nano",
            "reported_nano",
            "held_nano",
            "missing_usage",
        )
    }


def frame(rows: list[dict], test=None, *, validated=False) -> pd.DataFrame:
    if not validated and any("experiment" in r for r in rows):
        from .evaluate import validate_rows

        validate_rows(rows, json.loads((RESULTS / "development.json").read_text(encoding="utf-8")))
    references = {x.case_id: x for x in (cases("evaluation") if test is None else test)}
    if not rows or len({r["case_id"] for r in rows}) != len(rows):
        raise ValueError("No trials or duplicate case IDs")
    records = []
    for row in rows:
        if row["case_id"] not in references:
            raise ValueError("Unexpected case ID")
        case = references[row["case_id"]]
        if sorted(t["method"] for t in row["trials"]) != sorted(METHODS):
            raise ValueError("Expected one complete paired block per case")
        for trial in row["trials"]:
            prediction = (trial["feedback"] or {}).get("grade", FAILURE)
            if prediction not in COLUMNS or (prediction == FAILURE) != bool(trial["error"]):
                raise ValueError("Invalid prediction or missing failure status")
            generation = trial.get("generation", {})
            embedding = trial.get("embedding", {})
            cached = trial["source"] == "cached"
            if trial["error"] and "request_hash" in trial and "generation" not in trial:
                generation = {"missing_usage": True}  # legacy 503, hold not recorded in v1 rows
            g, e = charges(generation, cached), charges(embedding, cached)
            if cached or "cache_ms" in generation:
                generation = {}
            if cached or "cache_ms" in embedding:
                embedding = {}
            records.append(
                {
                    "case_id": case.case_id,
                    "scenario": case.scenario,
                    "category": case.category,
                    "truth": case.expected,
                    "method": trial["method"],
                    "prediction": prediction,
                    "accurate": prediction == case.expected,
                    "error": trial["error"],
                    "source": trial["source"],
                    "latency_ms": trial["latency_ms"],
                    "generation_ms": generation.get("api_ms"),
                    "embedding_ms": embedding.get("api_ms"),
                    "input_tokens": generation.get("input_tokens", 0),
                    "output_tokens": generation.get("output_tokens", 0),
                    "cached_tokens": generation.get("cached_tokens", 0),
                    "embedding_tokens": embedding.get("input_tokens", 0),
                    "cost_nano": g["new"] + e["new"],
                    "new_generation_nano": g["new"],
                    "new_embedding_nano": e["new"],
                    "reported_nano": g["reported"] + e["reported"],
                    "held_nano": g["held"] + e["held"],
                    "missing_usage": g["missing"] + e["missing"],
                    "cited": (trial["feedback"] or {}).get("rule_ids", []),
                    "relevant": case.rule_ids,
                    "ranked": [h["id"] for h in trial.get("hits", [])],
                }
            )
    return pd.DataFrame.from_records(records)


def ratio(num, den):
    return np.divide(num, den, out=np.zeros_like(num, dtype=float), where=np.asarray(den) != 0)


def scores(tables: np.ndarray) -> dict:
    """Confusion table shape (..., 3, 4). The last column records system failures."""
    tp = np.diagonal(tables[..., :3], axis1=-2, axis2=-1)
    actual = tables.sum(axis=-1)
    predicted = tables.sum(axis=-2)[..., :3]
    return {
        "accuracy": ratio(tp.sum(axis=-1), actual.sum(axis=-1)),
        "macro_f1": ratio(2 * tp, actual + predicted).mean(axis=-1),
        "precision": ratio(tp, predicted),
        "recall": ratio(tp, actual),
    }


def operation_metrics(part: pd.DataFrame) -> dict:
    fresh = part[part.source.isin(["live", "local"])]
    cached = part[part.source == "cached"]
    priced = fresh[fresh.generation_ms.notna() | (fresh.method == "rules")]

    def mean(series):
        return float(series.mean()) if series.count() else None

    return {
        "timed_n": len(fresh),
        "mean_ms": mean(fresh.latency_ms),
        "p95_ms": float(fresh.latency_ms.quantile(0.95)) if len(fresh) else None,
        "mean_generation_ms": mean(fresh.generation_ms),
        "mean_embedding_ms": mean(fresh.embedding_ms),
        "cache_n": len(cached),
        "cache_mean_ms": mean(cached.latency_ms),
        "mixed_n": int((part.source == "mixed").sum()),
        **{
            key: int(part[key].sum())
            for key in ("input_tokens", "output_tokens", "cached_tokens", "embedding_tokens")
        },
        "priced_n": len(priced),
        "usd_per_1000": mean(priced.cost_nano) * 1000 / USD if len(priced) else None,
    }


def classification(
    df: pd.DataFrame, draws: int = 10_000, methods=METHODS, *, operations=True
) -> tuple[dict, dict]:
    groups = sorted(df.scenario.unique())
    weights = np.random.default_rng(710).multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), size=draws
    )
    models, samples = {}, {}
    correct = df.pivot(index="case_id", columns="method", values="accurate")
    for method in methods:
        part = df[df.method == method]
        cubes = np.zeros((len(groups), 3, 4), dtype=int)
        np.add.at(
            cubes,
            (
                part.scenario.map(groups.index),
                part.truth.map(LABELS.index),
                part.prediction.map(COLUMNS.index),
            ),
            1,
        )
        table = cubes.sum(axis=0)
        point = scores(table)
        samples[method] = scores((weights @ cubes.reshape(len(groups), -1)).reshape(-1, 3, 4))
        models[method] = {
            **{name: value.tolist() for name, value in point.items()},
            "confusion": table.tolist(),
            "false_acceptance": float(ratio(table[1:, 0].sum(), table[1:].sum())),
            "false_rejection": float(ratio(table[0, 1], table[0].sum())),
            "clarification_rate": float(table[:, 2].sum() / len(part)),
            "invalid_rate": float((part.error == "invalid_output").mean()),
            "failure_rate": float(table[:, 3].sum() / len(part)),
            **(operation_metrics(part) if operations else {}),
        }
    pairs = {}
    for first, second in combinations(methods, 2):
        pair = {
            "wins": int((correct[second] & ~correct[first]).sum()),
            "losses": int((~correct[second] & correct[first]).sum()),
        }
        for metric in ("accuracy", "macro_f1"):
            delta = samples[second][metric] - samples[first][metric]
            pair[metric] = models[second][metric] - models[first][metric]
            pair[metric + "_ci"] = np.quantile(delta, [0.025, 0.975]).tolist()
        pairs[f"{second}-{first}"] = pair
    return models, pairs


def summarize(df: pd.DataFrame, k: int, draws=10_000) -> dict:
    models, pairs = classification(df, draws)
    failed = df.loc[df.prediction == FAILURE, "case_id"].unique()
    complete = df[~df.case_id.isin(failed)]
    sensitivity = None
    if len(failed) and len(complete):
        clean_models, clean_pairs = classification(complete, draws)
        sensitivity = {
            "n": int(complete.case_id.nunique()),
            "excluded": sorted(failed),
            "models": clean_models,
            "paired": clean_pairs,
        }
    rag = df[df.method == "rag"].copy()
    rag["policy_recall"] = [recall(r.relevant, r.ranked, k) for r in rag.itertuples()]
    categories = {}
    for name, part in rag.groupby("category"):
        subset = df[df.category == name]
        categories[name] = {
            "n": len(part),
            "policy_recall": float(part.policy_recall.mean()),
            "accuracy": subset.groupby("method").accurate.mean().to_dict(),
        }
    return {
        "n": len(rag),
        "families": int(rag.scenario.nunique()),
        "draws": draws,
        "labels": list(LABELS),
        "models": models,
        "paired": pairs,
        "categories": categories,
        "complete_cases": sensitivity,
        "retrieval": {
            "k": k,
            "recall": float(rag.policy_recall.mean()),
            "fixed_recall": float(np.mean([recall(r, list(FIXED_POLICIES), k) for r in rag.relevant])),
        },
    }


def retry_scores(rows: list[dict], retries: list[dict], *, lock=None) -> dict:
    """Score recovered labels separately without overwriting trials or latency."""
    from .evaluate import validate_rows

    if lock is None:
        lock = json.loads((RESULTS / "development.json").read_text(encoding="utf-8"))
    validate_rows(rows, lock, retries)
    df = frame(rows, validated=True)
    failed = {
        (r["case_id"], t["method"]): t.get("request_hash")
        for r in rows
        for t in r["trials"]
        if t["error"] == "API HTTP 503"
    }
    for retry in retries:
        key = (retry["case_id"], retry["method"])
        if key not in failed or failed.pop(key) != retry["request_hash"]:
            raise ValueError("Recovery does not correspond to one failed trial")
        if retry["feedback"]:
            mask = (df.case_id == key[0]) & (df.method == key[1])
            grade = retry["feedback"]["grade"]
            df.loc[mask, "prediction"] = grade
            df.loc[mask, "accurate"] = df.loc[mask, "truth"] == grade
    models, pairs = classification(df)
    return {
        "accuracy": {m: v["accuracy"] for m, v in models.items()},
        "macro_f1": {m: v["macro_f1"] for m, v in models.items()},
        "rag-few": pairs["rag-few"],
    }


def report(folder: Path, save=False) -> dict:
    from .evaluate import read_run

    lock, rows, retries = read_run(folder)
    if save and folder.resolve() == RESULTS.resolve():
        raise ValueError("The v1 archive is read-only")
    df = frame(rows, validated=True)
    summary = summarize(df, lock["k"])
    if save:
        (folder / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    print(f"{summary['n']} paired cases across {summary['families']} families")
    print(
        pd.DataFrame(summary["models"])
        .T[["accuracy", "macro_f1", "false_rejection", "failure_rate", "mean_ms", "usd_per_1000"]]
        .to_string()
    )
    print("RAG minus few-shot", summary["paired"]["rag-few"])
    clean = summary["complete_cases"]
    if clean:
        print(f"Complete cases only (n={clean['n']})", clean["paired"]["rag-few"])
    if retries:
        check = retry_scores(rows, retries, lock=lock)
        print("Separate retry sensitivity", check)
    print("V1 run usage (nanodollars, missing holds unknown). Replay spends $0.", stage_totals(df))
    print("Exploratory audit", audit(df))
    return summary


def audit(df):
    """Separate test overlap, answer decisions, evidence coverage and citation overlap."""
    demo = {f"E{i:03}" for i in range(1, 7)}
    complete = df[~df.case_id.isin(df.loc[df.prediction == FAILURE, "case_id"])]

    def matches(part):
        return {
            "n": part.case_id.nunique(),
            "families": part.scenario.nunique(),
            "matches": part.groupby("method").accurate.sum().to_dict(),
        }

    lib = Library()
    lib.index()
    weights = dict.fromkeys(lib.rules, 0.0)
    for ex in lib.examples.values():
        for rule in ex.rule_ids:
            weights[rule] += 1 / len(ex.rule_ids)
    static = sorted(weights, key=lambda rule: (-weights[rule], rule))[:5]
    items = {c.case_id: c.item for c in cases("evaluation")}
    rag = df[df.method == "rag"]
    hits = []
    for r in rag.itertuples():
        sparse = [h["id"] for h in lib.search(items[r.case_id], 5)[0]]
        hits.append(
            [recall(r.relevant, ranked, 5) for ranked in (FIXED_POLICIES, sparse, static, r.ranked)]
        )
    rules = {}
    for rule in ("R03", "R05", "R12"):
        relevant = [r for r in rag.itertuples() if rule in r.relevant]
        rules[rule] = {
            "n": len(relevant),
            "retrieved": sum(rule in r.ranked for r in relevant),
            "cited": sum(rule in r.cited for r in relevant),
            "matched": sum(r.accurate for r in relevant),
        }
    decisions = {}
    for method in ("zero", "few"):
        part = df[df.method == method]
        unclear = part[part.truth == LABELS[2]]
        negatives = part[part.truth != LABELS[0]]
        decisions[method] = {
            "clarification": [int(unclear.accurate.sum()), len(unclear)],
            "false_approval": [int((negatives.prediction == LABELS[0]).sum()), len(negatives)],
        }
    return {
        "all": matches(df),
        "excluding_reservation_demo": matches(df[~df.case_id.isin(demo)]),
        "complete": matches(complete),
        "decisions": decisions,
        "static": static,
        "mean_recall_5": dict(
            zip(("fixed", "tfidf", "static", "dense"), np.mean(hits, axis=0).tolist())
        ),
        "dense_by_rule": rules,
    }
