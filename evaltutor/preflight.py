"""Read-only environment and budget summary. No network calls."""

import json

from .budget import LEDGER, USD, Blocked, Budget, checks, configured_limit


def main():
    budget = Budget()
    estimated, held = budget.totals() if LEDGER.exists() else (0, 0)
    try:
        cap = min(budget.cap, configured_limit())
    except Blocked:
        cap = 0
    print(
        json.dumps(
            {
                **checks(),
                "estimated_usd": estimated / USD,
                "held_usd": held / USD,
                "available_usd": max(0, cap - estimated - held) / USD,
            }
        )
    )


if __name__ == "__main__":
    main()
