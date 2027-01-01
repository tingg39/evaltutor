"""SQLite serializes concurrent spend reservations. Unresolved calls retain the full hold."""

import json
import os
import re
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

USD = 1_000_000_000  # Use integer billionths of a dollar throughout.
LIMIT = USD
TARGET = 590_000_000
LEDGER = Path(__file__).resolve().parents[1] / ".evaltutor" / "budget.sqlite3"


class Blocked(Exception):
    """Live operation refused locally."""


def checks() -> dict[str, bool]:
    return {
        "key_accessible": bool(os.environ.get("OPENAI_API_KEY", "").strip()),
        "live_equals_1": os.environ.get("EVALTUTOR_LIVE") == "1",
        "max_cost_equals_1.00": os.environ.get("EVALTUTOR_MAX_COST_USD") == "1.00",
    }


def configured_limit() -> int:
    status = checks()
    value = os.getenv("EVALTUTOR_MAX_COST_USD", "")
    if not status["key_accessible"] or not status["live_equals_1"]:
        raise Blocked("Live mode requires EVALTUTOR_LIVE=1 and a key")
    if not re.fullmatch(r"\d{1,6}(?:\.\d{1,9})?", value) or Decimal(value) <= 0:
        raise Blocked("Set a positive EVALTUTOR_MAX_COST_USD")
    return min(int(Decimal(value) * USD), LIMIT)


@dataclass(frozen=True)
class Rates:
    input_rate: int
    output_rate: int

    def cost(self, inputs: int, outputs: int = 0) -> int:
        if any(type(n) is not int or n < 0 for n in (inputs, outputs)):
            raise ValueError("Invalid token count")
        if outputs and not self.output_rate:
            raise ValueError("Unexpected output tokens")
        return self.input_rate * inputs + self.output_rate * outputs


# Standard prices. Charge even cached input at the full rate for the guard.
PRICES = {
    "gpt-4.1-nano": Rates(100, 400),  # Historical preflight only
    "gpt-5.4-mini": Rates(750, 4500),
    "text-embedding-3-small": Rates(20, 0),
}


class Budget:
    def __init__(self, path: Path = LEDGER, cap: int = TARGET):
        self.path = path
        self.cap = min(cap, LIMIT)

    @contextmanager
    def database(self):
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.execute("PRAGMA synchronous = FULL")
            db.execute("""CREATE TABLE IF NOT EXISTS calls (
                operation TEXT PRIMARY KEY,
                reserved INTEGER NOT NULL CHECK(reserved > 0),
                estimated INTEGER CHECK(estimated >= 0 AND estimated <= reserved)
            ) STRICT""")
            db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT) STRICT")
            yield db

    def totals(self) -> tuple[int, int]:
        with self.database() as db:
            return db.execute("""SELECT COALESCE(SUM(estimated), 0),
                COALESCE(SUM(CASE WHEN estimated IS NULL THEN reserved END), 0) FROM calls""").fetchone()

    def reserve(self, operation: str, maximum: int, previous: str | None = None) -> None:
        cap = min(self.cap, configured_limit())
        if type(maximum) is not int or not 0 < maximum <= cap:
            raise Blocked("Invalid reservation or over budget")
        with self.database() as db:
            db.execute("BEGIN IMMEDIATE")
            if (
                previous
                and not db.execute(
                    "SELECT 1 FROM calls WHERE operation=? AND estimated IS NULL", (previous,)
                ).fetchone()
            ):
                raise Blocked("Retry requires an unresolved original reservation")
            if db.execute("SELECT 1 FROM calls WHERE operation=?", (operation,)).fetchone():
                raise Blocked("Already attempted without a reusable result")
            (spent,) = db.execute(
                "SELECT COALESCE(SUM(COALESCE(estimated, reserved)), 0) FROM calls"
            ).fetchone()
            if spent + maximum > cap:
                raise Blocked("Insufficient remaining budget")
            db.execute("INSERT INTO calls(operation, reserved) VALUES(?, ?)", (operation, maximum))

    def settle(self, operation: str, estimate: int, cache: dict | None = None) -> None:
        if type(estimate) is not int or not 0 <= estimate <= LIMIT:
            raise Blocked("Invalid usage estimate")
        with self.database() as db:
            result = db.execute(
                """UPDATE calls SET estimated=?
                   WHERE operation=? AND estimated IS NULL AND reserved>=?""",
                (estimate, operation, estimate),
            )
            if result.rowcount != 1:
                raise Blocked("Could not reconcile usage")
            for key, value in (cache or {}).items():
                db.execute(
                    "INSERT OR IGNORE INTO cache VALUES(?, ?)",
                    (key, json.dumps(value, allow_nan=False)),
                )

    def lookup(self, key: str):
        with self.database() as db:
            result = db.execute("SELECT value FROM cache WHERE key=?", (key,)).fetchone()
        return json.loads(result[0]) if result else None
