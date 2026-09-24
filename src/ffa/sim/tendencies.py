"""How each manager uses the waiver wire and the trade market, from the transaction ledger.

Plain counts from Sleeper's own transactions (rule 1: code does the arithmetic), kept over time
in the store (``manager_tendencies``) for a Trade Analyst to read: how often a manager trades and
with whom, how active they are on the wire, how they bid. ``activity`` ranks managers against
the rest of their league by moves per week, in thirds; it describes, it doesn't predict.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from ffa.sleeper.models import TX_COMPLETE, TX_FAILED, Roster, Transaction


def tendencies(
    transactions: Sequence[Transaction], rosters: Sequence[Roster], *, week: int
) -> dict[int, dict[str, Any]]:
    """Metrics per roster id for every roster in ``rosters``, as of NFL ``week``."""
    stats: dict[int, dict[str, Any]] = {
        r.roster_id: {
            "trades": 0,
            "trade_partners": set(),
            "adds": 0,
            "drops": 0,
            "waiver_claims_won": 0,
            "waiver_claims_lost": 0,
            "faab_spent": 0,
            "max_bid": 0,
            "weeks_active": set(),
            "last_move_ms": None,
        }
        for r in rosters
    }
    for txn in transactions:
        involved = [rid for rid in txn.roster_ids if rid in stats]
        if txn.status == TX_FAILED and txn.type == "waiver":
            for rid in involved:
                stats[rid]["waiver_claims_lost"] += 1
            continue
        if txn.status != TX_COMPLETE:
            continue
        for rid in involved:
            s = stats[rid]
            if txn.leg is not None:
                s["weeks_active"].add(txn.leg)
            if txn.created is not None:
                s["last_move_ms"] = max(s["last_move_ms"] or 0, txn.created)
        if txn.type != "trade":  # a trade moves players between rosters; it isn't wire activity
            for rid in txn.adds.values():
                if rid in stats:
                    stats[rid]["adds"] += 1
            for rid in txn.drops.values():
                if rid in stats:
                    stats[rid]["drops"] += 1
        if txn.type == "trade":
            for rid in involved:
                stats[rid]["trades"] += 1
                stats[rid]["trade_partners"].update(r for r in involved if r != rid)
        elif txn.type == "waiver" and involved:
            bid = int((txn.settings or {}).get("waiver_bid") or 0)
            s = stats[involved[0]]
            s["waiver_claims_won"] += 1
            s["faab_spent"] += bid
            s["max_bid"] = max(s["max_bid"], bid)

    weeks = max(1, week)
    out: dict[int, dict[str, Any]] = {}
    for rid, s in stats.items():
        out[rid] = {
            **{k: v for k, v in s.items() if k not in ("trade_partners", "weeks_active")},
            "trade_partners": sorted(s["trade_partners"]),
            "weeks_active": len(s["weeks_active"]),
            "moves_per_week": round(s["adds"] / weeks, 2),
            "trades_per_week": round(s["trades"] / weeks, 3),
        }
    _rank_activity(out)
    return out


def _rank_activity(metrics: Mapping[int, dict[str, Any]]) -> None:
    order = sorted(metrics, key=lambda rid: (metrics[rid]["moves_per_week"], -rid), reverse=True)
    third = max(1, round(len(order) / 3))
    for i, rid in enumerate(order):
        metrics[rid]["activity"] = "high" if i < third else "medium" if i < 2 * third else "low"
