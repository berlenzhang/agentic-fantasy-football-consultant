"""Preferences: loading and merging, and what risk tolerance and untouchables change."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from ffa.preferences import PreferencesError, load_preferences
from ffa.sim.scout import ScoutConfig, risk_posture, with_risk_shift
from ffa.sim.waivers import WaiverState, bid_tiers
from test_trades import step_ctx


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "prefs.yaml"
    path.write_text(text)
    return path


def test_no_file_means_the_defaults(tmp_path: Path) -> None:
    prefs = load_preferences(tmp_path / "missing.yaml").for_league("any")
    assert (prefs.risk_tolerance, prefs.untouchable_players) == ("balanced", ())


def test_a_league_overrides_risk_and_adds_to_the_untouchables(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        """
defaults:
  risk_tolerance: conservative
  untouchable_players: [Star One]
leagues:
  123456789: {untouchable_players: [Star Two, Star One]}
  "999": {risk_tolerance: aggressive}
""",
    )
    prefs = load_preferences(path)
    numeric = prefs.for_league("123456789")  # an unquoted YAML id still matches
    assert numeric.risk_tolerance == "conservative"  # inherited
    assert numeric.untouchable_players == ("Star One", "Star Two")  # added, never replaced
    assert prefs.for_league("999").risk_tolerance == "aggressive"
    assert prefs.for_league("unlisted").untouchable_players == ("Star One",)
    assert numeric.untouchables_with("Env Guy, Star One") == "Env Guy, Star One, Star Two"


@pytest.mark.parametrize(
    "text",
    [
        "defaults: {risk_tolerance: yolo}\n",
        "defaults: {unknown_key: 1}\n",
        "leagues: [not, a, map]\n",
        "defaults: [unclosed\n",
    ],
)
def test_an_invalid_file_is_an_error_not_a_guess(tmp_path: Path, text: str) -> None:
    with pytest.raises(PreferencesError):
        load_preferences(write(tmp_path, text))


def test_risk_tolerance_moves_the_scouts_posture_thresholds() -> None:
    base = ScoutConfig()  # floor above 65%, ceiling below 40%
    conservative = with_risk_shift(base, -0.10)
    aggressive = with_risk_shift(base, 0.10)
    assert (conservative.favorite_threshold, conservative.underdog_threshold) == pytest.approx(
        (0.55, 0.30)
    )
    assert (aggressive.favorite_threshold, aggressive.underdog_threshold) == pytest.approx(
        (0.75, 0.50)
    )
    assert risk_posture(0.60, base) == "ev"
    assert risk_posture(0.60, conservative) == "floor"  # protect the lead sooner
    assert risk_posture(0.45, aggressive) == "ceiling"  # chase upside sooner
    assert with_risk_shift(base, 0.0) is base
    extreme = with_risk_shift(ScoutConfig(0.9, 0.85, 0.02, 0.05), 0.2)  # stays valid
    assert 0 < extreme.underdog_threshold < extreme.favorite_threshold < 1


def test_a_conservative_manager_isnt_offered_the_top_faab_tier() -> None:
    state = WaiverState("faab", 100, 100, None, 12, None, None)
    balanced = [t.name for t in bid_tiers(state)]
    conservative = [t.name for t in bid_tiers(state, risk="conservative")]
    assert balanced[-1] == "aggressive" and "aggressive" not in conservative
    assert conservative == balanced[:-1]


def test_a_leagues_untouchables_keep_a_player_out_of_trade_ideas(tmp_path: Path) -> None:
    from ffa.jobs.steps import trade_step

    ctx, inputs, _ = step_ctx(tmp_path)
    [idea] = trade_step(ctx, inputs).watch
    assert "First my_wr2" in idea.headline  # the unprotected best idea

    path = write(tmp_path, 'leagues:\n  "L": {untouchable_players: [First my_wr2]}\n')
    protected: Any = replace(inputs, preferences=load_preferences(path))
    extras = trade_step(ctx, protected)
    assert all("send First my_wr2" not in i.headline for i in extras.watch)

    elsewhere = write(tmp_path, 'leagues:\n  "OTHER": {untouchable_players: [First my_wr2]}\n')
    other = replace(inputs, preferences=load_preferences(elsewhere))  # rule 5: per league
    [again] = trade_step(ctx, other).watch
    assert "First my_wr2" in again.headline
