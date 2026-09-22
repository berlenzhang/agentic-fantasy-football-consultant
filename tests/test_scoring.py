"""sim.scoring: hand-computed totals against real Sleeper scoring_settings shapes.

Every ``scoring_settings``/stat-line pair here is worked out by hand in the comment above it,
so a wrong total is caught against arithmetic a human can re-check, not just against the
code's own idea of what it should produce.
"""

import pytest

from ffa.sim.scoring import score, unsupported_keys


@pytest.mark.parametrize(
    "scoring_settings, stats, position, expected_total",
    [
        # Full PPR WR: 7 catches + 95 yards + 1 TD = 7*1 + 95*0.1 + 1*6 = 7 + 9.5 + 6 = 22.5
        (
            {"rec": 1.0, "rec_yd": 0.1, "rec_td": 6.0},
            {"rec": 7.0, "rec_yd": 95.0, "rec_td": 1.0},
            "WR",
            22.5,
        ),
        # Half-PPR, same stat line: 7*0.5 + 9.5 + 6 = 3.5 + 9.5 + 6 = 19.0
        (
            {"rec": 0.5, "rec_yd": 0.1, "rec_td": 6.0},
            {"rec": 7.0, "rec_yd": 95.0, "rec_td": 1.0},
            "WR",
            19.0,
        ),
        # Standard (no `rec` key at all): 9.5 + 6 = 15.5
        (
            {"rec_yd": 0.1, "rec_td": 6.0},
            {"rec": 7.0, "rec_yd": 95.0, "rec_td": 1.0},
            "WR",
            15.5,
        ),
        # TE premium: base rec 6*0.5=3, TE bonus 6*0.5=3 (additional, on top), yards 70*0.1=7
        # -> 3 + 3 + 7 = 13.0
        (
            {"rec": 0.5, "bonus_rec_te": 0.5, "rec_yd": 0.1},
            {"rec": 6.0, "rec_yd": 70.0},
            "TE",
            13.0,
        ),
        # TE premium bonus does NOT apply to a non-TE with the same stat line: 3 + 7 = 10.0
        (
            {"rec": 0.5, "bonus_rec_te": 0.5, "rec_yd": 0.1},
            {"rec": 6.0, "rec_yd": 70.0},
            "WR",
            10.0,
        ),
        # 100-yard rushing bonus: 110*0.1 + 1*6 + 3 (bonus) = 11 + 6 + 3 = 20.0
        (
            {"rush_yd": 0.1, "rush_td": 6.0, "bonus_rush_yd_100": 3.0},
            {"rush_att": 20.0, "rush_yd": 110.0, "rush_td": 1.0},
            "RB",
            20.0,
        ),
        # Both rushing bonus tiers stack once both thresholds clear: 210*0.1 + 3 + 5 = 29.0
        (
            {"rush_yd": 0.1, "bonus_rush_yd_100": 3.0, "bonus_rush_yd_200": 5.0},
            {"rush_att": 25.0, "rush_yd": 210.0},
            "RB",
            29.0,
        ),
        # A threshold not reached earns no bonus: 90*0.1 = 9.0, no bonus_rush_yd_100
        (
            {"rush_yd": 0.1, "bonus_rush_yd_100": 3.0},
            {"rush_att": 18.0, "rush_yd": 90.0},
            "RB",
            9.0,
        ),
        # 300-yard passing bonus + INT penalty:
        # 320*0.04 + 2*4 - 1*2 + 3 (bonus) = 12.8 + 8 - 2 + 3 = 21.8
        (
            {"pass_yd": 0.04, "pass_td": 4.0, "pass_int": -2.0, "bonus_pass_yd_300": 3.0},
            {"pass_yd": 320.0, "pass_td": 2.0, "pass_int": 1.0},
            "QB",
            21.8,
        ),
        # Fumble lost penalty: 50*0.1 - 2 = 3.0
        (
            {"rush_yd": 0.1, "fum_lost": -2.0},
            {"rush_att": 12.0, "rush_yd": 50.0, "fum_lost": 1.0},
            "RB",
            3.0,
        ),
        # A zero-weighted key contributes nothing even if the stat is present (Sleeper
        # returns most keys at 0.0 rather than omitting them).
        (
            {"rec": 1.0, "rec_yd": 0.0, "pass_att": 0.0},
            {"rec": 5.0, "rec_yd": 60.0, "pass_att": 30.0},
            "WR",
            5.0,
        ),
        # An empty stat line scores zero, whatever the settings say.
        (
            {"rec": 1.0, "rec_yd": 0.1, "rec_td": 6.0},
            {},
            "WR",
            0.0,
        ),
    ],
)
def test_hand_computed_totals(
    scoring_settings: dict[str, float],
    stats: dict[str, float],
    position: str,
    expected_total: float,
) -> None:
    breakdown = score(stats, scoring_settings, position=position)
    assert breakdown.total == pytest.approx(expected_total)


def test_breakdown_by_key_sums_to_the_total() -> None:
    scoring_settings = {"rec": 1.0, "rec_yd": 0.1, "rec_td": 6.0, "bonus_rec_yd_100": 3.0}
    stats = {"rec": 8.0, "rec_yd": 110.0, "rec_td": 1.0}
    breakdown = score(stats, scoring_settings, position="WR")
    assert breakdown.total == pytest.approx(sum(breakdown.by_key.values()))
    assert set(breakdown.by_key) == {"rec", "rec_yd", "rec_td", "bonus_rec_yd_100"}


def test_unsupported_keys_are_named_not_silently_dropped() -> None:
    scoring_settings = {
        "rec": 1.0,  # known
        "bonus_pass_cmp_25": 1.0,  # not known
        "idp_tkl_solo": 1.0,  # not known
        "def_td": 0.0,  # known key, but zero weight: not "unsupported", just unused
    }
    assert unsupported_keys(scoring_settings) == {"bonus_pass_cmp_25", "idp_tkl_solo"}


def test_unsupported_keys_is_empty_for_an_all_known_settings_dict() -> None:
    scoring_settings = {"rec": 1.0, "rec_yd": 0.1, "pass_yd": 0.04, "bonus_pass_yd_300": 3.0}
    assert unsupported_keys(scoring_settings) == set()
