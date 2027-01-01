"""Replay saved trials. All uncertainty estimates resample entire scenario families."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .budget import USD
from .grading import FIXED_POLICIES
from .retrieval import recall
from .schemas import LABELS, METHODS, cases, read_rows

FAILURE = "failure"
COLUMNS = (*LABELS, FAILURE)


def frame(rows: list[dict], test=None) -> pd.DataFrame:
    references = {x.case_id: x for x in (cases("evaluation") if test is None else test)}
    if not rows or len({r["case_id"] for r in rows}) != len(rows):
        raise ValueError("No trials or duplicate case IDs")
    records = []
    for row in rows:
        case = references[row["case_id"]]
        if sorted(t["method"] for t in row["trials"]) != sorted(METHODS):
            raise ValueError("Expected one complete paired block per case")
        for trial in row["trials"]:
            prediction = (trial["feedback"] or {}).get("grade", FAILURE)
            if prediction not in COLUMNS or (prediction == FAILURE) != bool(trial["error"]):
                raise ValueError("Invalid prediction or missing failure status")
            generation = trial.get("generation", {})
            embedding = trial.get("embedding", {})
            cached = generation.get("cached_tokens", 0)
            # Provider-side prompt caching is billed at $0.075 instead of $0.75 per million.
            cost = generation.get("cost_nano", 0) - 675 * cached + embedding.get("cost_nano", 0)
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
                    "cached_tokens": cached,
                    "embedding_tokens": embedding.get("input_tokens", 0),
                    "cost_nano": cost,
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
            key: int(fresh[key].sum())
            for key in ("input_tokens", "output_tokens", "cached_tokens", "embedding_tokens")
        },
        "priced_n": len(priced),
        "usd_per_1000": mean(priced.cost_nano) * 1000 / USD if len(priced) else None,
    }


def classification(df: pd.DataFrame, draws: int = 10_000) -> tuple[dict, dict]:
    groups = sorted(df.scenario.unique())
    weights = np.random.default_rng(710).multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), size=draws
    )
    models, samples = {}, {}
    correct = df.pivot(index="case_id", columns="method", values="accurate")
    for method in METHODS:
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
            **operation_metrics(part),
        }
    pairs = {}
    for first, second in combinations(METHODS, 2):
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


def retry_scores(rows: list[dict], retries: list[dict]) -> dict:
    """Score recovered labels separately without overwriting trials or latency."""
    df = frame(rows)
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
    lock = json.loads((folder / "development.json").read_text(encoding="utf-8"))
    rows = read_rows(folder / "predictions.jsonl")
    df = frame(rows)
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
    if (folder / "recovery.jsonl").exists():
        check = retry_scores(rows, read_rows(folder / "recovery.jsonl"))
        print("Separate retry sensitivity", check)
    return summary
