"""Select retrieval on development, then run paired, interleaved trials."""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

from .api import API, DIMENSIONS, EMBED_MODEL, Unavailable, digest
from .budget import USD, Blocked, configured_limit
from .grading import FIXED_EXAMPLES, FIXED_POLICIES, parse_feedback, request
from .retrieval import KS, Library, recall, select_k
from .runner import grade
from .schemas import METHODS, RESULTS, ROOT, cases, read_rows

SEED = 710


def prepare(folder: Path, library: Library, api: API, *, replay_only=False) -> dict:
    if (folder / "predictions.jsonl").exists():
        read_run(folder)
    signature = library.fingerprint(EMBED_MODEL)
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "development.json"
    if path.exists():
        lock = json.loads(path.read_text(encoding="utf-8"))
        if lock["fingerprint"] != signature:
            raise ValueError("Development data or configuration changed. Use a new result folder.")
        validate_rows([], lock)
        if replay_only:
            return lock
        library.index(api)
        if library.development()["rankings"] != lock["rankings"]:
            raise ValueError("Rankings no longer match the development lock")
        return lock
    stats = library.index(api)
    lock = dict(
        backend=EMBED_MODEL,
        dimensions=DIMENSIONS,
        fingerprint=signature,
        index_usage=stats,
        **library.development(),
    )
    path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    return lock


def schedule(test):
    """Cover different families early if a budget cut forces a smaller sample."""
    rng = random.Random(SEED)
    groups = {}
    for case in test:
        groups.setdefault(case.scenario, []).append(case)
    for group in groups.values():
        rng.shuffle(group)
    while any(groups.values()):
        active = [group for group in groups.values() if group]
        rng.shuffle(active)
        for group in active:
            yield group.pop(), rng.sample(METHODS, len(METHODS))


SNAPSHOT = "gpt-5.4-mini-2026-03-17"


def check_archive(folder=RESULTS):
    """The original run predates manifests. Anchor its bytes to the audited checkout."""
    for line in (ROOT / "docs/v1.sha256").read_text(encoding="utf-8").splitlines():
        expected, name = line.split()
        if name.startswith("results/") and folder.resolve() != RESULTS.resolve():
            continue
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed or missing v1 artifact: {name}")


def experiment(lock, test):
    return digest(
        [
            lock["fingerprint"],
            lock["k"],
            SEED,
            FIXED_POLICIES,
            FIXED_EXAMPLES,
            request(test[0].item, [], []),
            [x.model_dump() for x in test],
        ]
    )


def check_hits(lib, hits, k):
    if len(hits) != k + len(FIXED_EXAMPLES) or len({h["id"] for h in hits}) != len(hits):
        raise ValueError("Incomplete or duplicate retrieval")
    for group, pool in ((hits[:k], lib.rules), (hits[k:], lib.examples)):
        scores = [h["score"] for h in group]
        if (
            any(h["id"] not in pool for h in group)
            or not all(-1 <= v <= 1 for v in scores)
            or scores != sorted(scores, reverse=True)
        ):
            raise ValueError("Invalid retrieval pool, order or score")


def check_answer(t, rules):
    if (t["feedback"] is None) != bool(t["error"]):
        raise ValueError("Invalid feedback or failure state")
    if t["feedback"] is not None:
        parse_feedback(json.dumps(t["feedback"]), rules)
        if "generation" not in t:
            raise ValueError("Missing generation")
    if t.get("generation", {}).get("model", SNAPSHOT) != SNAPSHOT:
        raise ValueError("Model snapshot drift")


def validate_rows(rows, lock, retries=(), *, complete=False):
    """Require an exact prefix of the seeded schedule, even for an interrupted run."""
    lib, test = Library(), cases("evaluation")
    k = lock["k"]
    ranks = lock["rankings"]
    if (
        lock["backend"] != EMBED_MODEL
        or lock["dimensions"] != DIMENSIONS
        or lock["fingerprint"] != lib.fingerprint(EMBED_MODEL)
        or set(ranks) != set(lib.examples)
        or any(
            len(set(ids)) != max(KS) or len(ids) != max(KS) or set(ids) - lib.rules.keys()
            for ids in ranks.values()
        )
    ):
        raise ValueError("Invalid development lock")
    recalls = {
        n: sum(recall(ex.rule_ids, ranks[i], n) for i, ex in lib.examples.items()) / len(ranks)
        for n in KS
    }
    if k != select_k(recalls) or any(
        not math.isclose(lock["recall"][str(n)], v) for n, v in recalls.items()
    ):
        raise ValueError("Invalid development selection")
    if len(rows) > len(test) or (complete and len(rows) != len(test)):
        raise ValueError("Unexpected v1 case count")
    signature = experiment(lock, test)
    failed = {}
    for row, (case, order) in zip(rows, schedule(test)):
        if (
            row["case_id"] != case.case_id
            or row["experiment"] != signature
            or [t["method"] for t in row["trials"]] != order
        ):
            raise ValueError("Experiment, case or arm order changed")
        for t in row["trials"]:
            method = t["method"]
            if method == "rules":
                if t["error"] or t["feedback"] != grade(case.item, method, lib, k)["feedback"]:
                    raise ValueError("Rule prediction changed")
                continue
            hits = t.get("hits", [])
            if method == "rag":
                if (
                    not hits
                    and t["error"]
                    and t["feedback"] is None
                    and "request_hash" not in t
                    and "generation" not in t
                ):
                    continue  # Retrieval failed before a grading request existed.
                check_hits(lib, hits, k)
            elif hits:
                raise ValueError("Unexpected retrieval")
            rules, examples = lib.context(method, k, hits)
            if t.get("request_hash") != digest(request(case.item, rules, examples)):
                raise ValueError("Request changed")
            check_answer(t, rules)
            if t["error"] == "API HTTP 503":
                failed[case.case_id, method, t["request_hash"]] = rules
    for retry in retries:
        key = retry["case_id"], retry["method"], retry["request_hash"]
        if key not in failed:
            raise ValueError("Unmatched or repeated retry")
        check_answer(retry, failed.pop(key))


def read_run(folder: Path):
    check_archive(folder)
    try:
        lock = json.loads((folder / "development.json").read_text(encoding="utf-8"))
        rows = read_rows(folder / "predictions.jsonl")
        path = folder / "recovery.jsonl"
        retries = read_rows(path) if path.exists() else []
        summary = folder / "summary.json"
        if summary.exists() and json.loads(summary.read_text(encoding="utf-8"))["n"] > len(rows):
            raise ValueError("Saved run was truncated")
        validate_rows(rows, lock, retries, complete=folder.resolve() == RESULTS.resolve())
        return lock, rows, retries
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("Malformed stored run") from exc


def run(folder: Path, limit: int, api: API) -> None:
    library = Library()
    rows_path = folder / "predictions.jsonl"
    rows = []
    if rows_path.exists():
        _, rows, _ = read_run(folder)
    elif folder.resolve() == RESULTS.resolve() or any(
        (folder / name).exists() for name in ("recovery.jsonl", "summary.json")
    ):
        raise ValueError("Missing predictions")
    if len(rows) >= limit:
        print(f"{len(rows)} paired cases already saved. No calls made.")
        return
    lock = prepare(folder, library, api)
    k = lock["k"]
    test = cases("evaluation")
    plan = list(schedule(test))[:limit]
    signature = experiment(lock, test)
    for case, order in plan[len(rows) :]:
        # Leave space for an entire block. Every individual call also reserves atomically.
        if min(api.budget.cap, configured_limit()) - sum(api.budget.totals()) < 15_000_000:
            raise Blocked("Insufficient headroom for another complete case")
        trials = [grade(case.item, method, library, k, api) for method in order]
        record = {"case_id": case.case_id, "experiment": signature, "trials": trials}
        with rows_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        rows.append(record)
        failures = [t["error"] for t in trials if t["error"]]
        estimated, held = api.budget.totals()
        print(
            f"{len(rows)}/{len(plan)} {case.case_id} failures={failures} "
            f"estimated=${estimated / USD:.6f} held=${held / USD:.6f}",
            flush=True,
        )
        if len(failures) >= 2 or any(e != "invalid_output" for e in failures):
            raise Unavailable("Stopped on upstream failures. Completed blocks were saved.")


def recover(folder: Path, api: API) -> None:
    """A separate sensitivity check. Never overwrite first attempts or re-embed queries."""
    library = Library()
    lock, rows, retries = read_run(folder)
    k = lock["k"]
    by_id = {case.case_id: case.item for case in cases("evaluation")}
    path = folder / "recovery.jsonl"
    done = {r["request_hash"] for r in retries}
    for row in rows:
        for t in row["trials"]:
            if t["error"] != "API HTTP 503" or "request_hash" not in t or t["request_hash"] in done:
                continue
            rules, examples = library.context(t["method"], k, t.get("hits", []))
            body = request(by_id[row["case_id"]], rules, examples)
            if digest(body) != t["request_hash"]:
                raise Blocked("The original request has changed")
            result = {
                "case_id": row["case_id"],
                "method": t["method"],
                "request_hash": t["request_hash"],
                "feedback": None,
                "error": None,
            }
            try:
                raw, result["generation"] = api.complete(body, retry_503=True)
                result["feedback"] = parse_feedback(raw, rules).model_dump()
            except Unavailable as exc:
                result.update(error=str(exc), generation=exc.usage)
            except ValueError:
                result["error"] = "invalid_output"
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            print(result["case_id"], result["method"], result["error"] or "recovered")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--live", action="store_true", help="Explicitly allow metered calls")
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--limit", type=int, default=90, help="Number of identical cases per arm")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--development", action="store_true", help="Retrieval only")
    mode.add_argument("--retry-503", action="store_true", help="One separate retry of failed grades")
    args = parser.parse_args()
    if not 1 <= args.limit <= 90:
        parser.error("Choose a limit from 1 to 90")
    try:
        if args.live and args.output.resolve() == RESULTS.resolve():
            raise Blocked("The v1 archive is read-only")
        if args.development:
            existing = (args.output / "predictions.jsonl").exists()
            if existing or args.output.resolve() == RESULTS.resolve():
                read_run(args.output)
            library = Library()
            if args.live:
                lock = prepare(args.output, library, API(), replay_only=True)
            else:
                library.index()
                lock = {"backend": "char-tfidf", **library.development()}
            print({key: lock[key] for key in ("backend", "k", "recall")})
            return
        if args.retry_503:
            if not args.live:
                parser.error("--retry-503 requires --live")
            recover(args.output, API())
            return
        if args.live:
            run(args.output, args.limit, API())
        from .metrics import report

        report(args.output, save=args.live)
    except (Blocked, Unavailable, ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
