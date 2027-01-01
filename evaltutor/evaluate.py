"""Select retrieval on development, then run paired, interleaved trials."""

import argparse
import json
import random
from pathlib import Path

from .api import API, DIMENSIONS, EMBED_MODEL, Unavailable, digest
from .budget import USD, Blocked, configured_limit
from .grading import FIXED_EXAMPLES, FIXED_POLICIES, parse_feedback, request
from .retrieval import Library
from .runner import grade
from .schemas import METHODS, RESULTS, cases, read_rows

SEED = 710


def prepare(folder: Path, library: Library, api: API, *, replay_only=False) -> dict:
    signature = library.fingerprint(EMBED_MODEL)
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "development.json"
    if path.exists():
        lock = json.loads(path.read_text(encoding="utf-8"))
        if lock["fingerprint"] != signature:
            raise ValueError("Development data or configuration changed. Use a new result folder.")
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


def run(folder: Path, limit: int, api: API) -> None:
    library = Library()
    rows_path = folder / "predictions.jsonl"
    rows = read_rows(rows_path) if rows_path.exists() else []
    if len(rows) >= limit:
        print(f"{len(rows)} paired cases already saved. No calls made.")
        return
    lock = prepare(folder, library, api)
    k = lock["k"]
    test = cases("evaluation")
    plan = list(schedule(test))[:limit]
    # Refuse to mix changed inputs or model settings into an interrupted run.
    signature = digest(
        [
            lock["fingerprint"],
            k,
            SEED,
            FIXED_POLICIES,
            FIXED_EXAMPLES,
            request(test[0].item, [], []),
            [x.model_dump() for x in test],
        ]
    )
    for row, (case, _) in zip(rows, plan):
        if row["case_id"] != case.case_id or row["experiment"] != signature:
            raise ValueError("Run changed. Use a new output directory.")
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
    k = json.loads((folder / "development.json").read_text())["k"]
    by_id = {case.case_id: case.item for case in cases("evaluation")}
    path = folder / "recovery.jsonl"
    done = {r["request_hash"] for r in read_rows(path)} if path.exists() else set()
    for row in read_rows(folder / "predictions.jsonl"):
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
                result["error"] = str(exc)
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
        if args.development:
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
