"""Deterministic fantasy-point scoring from a league's own ``scoring_settings``.

CLAUDE.md rule 1: this is the code that does the math. It never chooses a projection or
invents a scoring rule (rule 2) — it applies a league's real ``scoring_settings`` dict to a
stat line, whatever handed that stat line to it (an imported projection, an actual nflverse
weekly stat line — anything shaped like the same category names).

Sleeper's ``scoring_settings`` has no schema in its own docs (CLAUDE.md), so the key names
below are not guessed: they were confirmed against a live response from Sleeper's own public
demo league (``GET /v1/league/289646328504385536``), which returns keys like ``pass_yd``,
``bonus_pass_yd_300``, ``bonus_rush_yd_100`` with real numeric weights. ``bonus_rec_te`` (TE
premium) wasn't present in that particular league's settings — Sleeper appears to omit it
entirely rather than default it to 0 — but it is a documented, real Sleeper scoring key (other
tools built on Sleeper's API, e.g. the public SleeperScore project, detect TE-premium leagues
by checking for exactly this key), so it's still handled here as an optional key.

Only offense skill-position categories (QB/RB/WR/TE) are covered. Kicker (field-goal-distance
tiers, PAT) and defense/IDP/special-teams scoring use structurally different stat shapes and
are out of scope for this module.

A key present in ``scoring_settings`` that this module does not know how to apply is never
silently ignored: :func:`unsupported_keys` names it, so a caller can warn rather than
mis-score a league using a rule (IDP, defense/special-teams, an exotic bonus) this module
hasn't been taught yet.
"""

from collections.abc import Mapping
from dataclasses import dataclass

# scoring_settings key -> the stat category (same field names sim.scoring and data.projections
# share) it multiplies. No positional restriction — every offensive skill position can carry
# any of these.
DIRECT_STAT_KEYS: Mapping[str, str] = {
    "pass_att": "pass_att",
    "pass_cmp": "pass_cmp",
    "pass_yd": "pass_yd",
    "pass_td": "pass_td",
    "pass_int": "pass_int",
    "pass_2pt": "pass_2pt",
    "rush_att": "rush_att",
    "rush_yd": "rush_yd",
    "rush_td": "rush_td",
    "rush_2pt": "rush_2pt",
    "rec": "rec",
    "rec_yd": "rec_yd",
    "rec_td": "rec_td",
    "rec_2pt": "rec_2pt",
    "fum_lost": "fum_lost",
}

# scoring_settings key -> (stat category it thresholds on, yardage the stat must reach).
# Tiers stack: a league with both bonus_pass_yd_300 and bonus_pass_yd_400 set awards both
# once a QB clears 400 yards, since each is its own independent flat bonus in Sleeper.
THRESHOLD_BONUSES: Mapping[str, tuple[str, float]] = {
    "bonus_pass_yd_300": ("pass_yd", 300.0),
    "bonus_pass_yd_400": ("pass_yd", 400.0),
    "bonus_rush_yd_100": ("rush_yd", 100.0),
    "bonus_rush_yd_200": ("rush_yd", 200.0),
    "bonus_rec_yd_100": ("rec_yd", 100.0),
    "bonus_rec_yd_200": ("rec_yd", 200.0),
}

# TE premium: an *additional* per-reception bonus for tight ends, on top of the base `rec`
# value above — not a replacement for it.
TE_PREMIUM_KEY = "bonus_rec_te"

_KNOWN_KEYS = frozenset({*DIRECT_STAT_KEYS, *THRESHOLD_BONUSES, TE_PREMIUM_KEY})


@dataclass(frozen=True)
class ScoreBreakdown:
    """A stat line's fantasy points under one league's ``scoring_settings``, and why."""

    total: float
    by_key: Mapping[str, float]  # scoring_settings key -> points it contributed


def score(
    stats: Mapping[str, float],
    scoring_settings: Mapping[str, float],
    *,
    position: str | None = None,
) -> ScoreBreakdown:
    """Apply ``scoring_settings`` to ``stats``.

    A ``scoring_settings`` key this module doesn't know is silently skipped *here* — call
    :func:`unsupported_keys` on the same ``scoring_settings`` to surface it as a warning
    rather than have it disappear into an unexplained gap in the total.
    """
    by_key: dict[str, float] = {}

    for setting_key, stat_key in DIRECT_STAT_KEYS.items():
        weight = scoring_settings.get(setting_key)
        if not weight:
            continue
        value = stats.get(stat_key, 0.0)
        if value:
            by_key[setting_key] = weight * value

    for setting_key, (stat_key, threshold) in THRESHOLD_BONUSES.items():
        bonus = scoring_settings.get(setting_key)
        if bonus and stats.get(stat_key, 0.0) >= threshold:
            by_key[setting_key] = bonus

    te_bonus = scoring_settings.get(TE_PREMIUM_KEY)
    if te_bonus and position == "TE":
        catches = stats.get("rec", 0.0)
        if catches:
            by_key[TE_PREMIUM_KEY] = te_bonus * catches

    return ScoreBreakdown(total=sum(by_key.values()), by_key=by_key)


def unsupported_keys(scoring_settings: Mapping[str, float]) -> set[str]:
    """Keys in ``scoring_settings`` with a non-zero weight that :func:`score` does not apply.

    A data-quality signal, not an exception: a league using IDP, defense/special-teams
    scoring, or an exotic bonus this module hasn't been taught still gets scored for
    everything it *does* know, with the gap named rather than silently mis-totaled.
    """
    return {key for key, weight in scoring_settings.items() if weight and key not in _KNOWN_KEYS}
