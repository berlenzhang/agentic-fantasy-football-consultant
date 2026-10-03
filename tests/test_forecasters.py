"""Close start/sit calls: the betting line, the three independent forecasters, agreement as
confidence, and the lineup step's close-call items."""

import re
import threading
import time
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from conftest import LineupScenario, load_games
from ffa.agents.base import AgentClient
from ffa.agents.evidence import Evidence
from ffa.agents.forecasters import (
    Approach,
    Forecast,
    ForecastAnswer,
    ForecastFact,
    Question,
    check_answer,
    consensus,
    run_forecasters,
)
from ffa.data.nflverse_stats import WeeklyActual
from ffa.data.projections import StatLine
from ffa.data.schedule import parse_games
from ffa.jobs.close_calls import ForecasterConfig, fact_sheets
from ffa.jobs.daily import LeagueContext
from ffa.jobs.steps import lineup_step
from ffa.sim.scout import ScoutConfig
from ffa.sleeper.models import Player
from test_job_steps import context, inputs, store_with_run, usage

GAMES = load_games()


def reply(answer: dict[str, Any]) -> SimpleNamespace:
    block = SimpleNamespace(type="tool_use", id="t", name="respond", input=answer)
    return SimpleNamespace(content=[block], usage=usage(), stop_reason="tool_use")


def approach_of(kwargs: dict[str, Any]) -> str | None:
    system = str(kwargs.get("system"))
    for approach, marker in (
        ("usage", "lens is usage"),
        ("matchup", "lens is the matchup"),
        ("game_script", "lens is game script"),
    ):
        if marker in system:
            return approach
    return None


class Forecasters:
    """Answers each forecaster with ``picks[approach]``, citing its first fact; counts how many
    are in flight at once; anything else goes to ``other``."""

    def __init__(self, picks: dict[str, str], other: Any = None, pause: float = 0.0) -> None:
        self.picks, self.other, self.pause = picks, other, pause
        self.calls: list[dict[str, Any]] = []
        self.lock = threading.Lock()
        self.in_flight = self.peak = 0

    def create(self, **kwargs: Any) -> Any:
        approach = approach_of(kwargs)
        if approach is None:
            return self.other.create(**kwargs)
        with self.lock:
            self.calls.append(kwargs)
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
        time.sleep(self.pause)
        with self.lock:
            self.in_flight -= 1
        pick = self.picks[approach]
        facts = re.findall(r"^([UMG]\d+):", kwargs["messages"][0]["content"], re.M)
        return reply(
            {
                "pick": pick,
                "reason": f"The {approach} facts point that way." if pick != "no_edge" else "",
                "fact_ids": facts[:1] if pick != "no_edge" else [],
            }
        )


def client(messages: Any) -> AgentClient:
    return AgentClient(client=SimpleNamespace(messages=messages), daily_cap_usd=5.0)


# -- the betting line -----------------------------------------------------------------------------


def test_the_line_gives_the_favorite_and_implied_points() -> None:
    [game] = [g for g in GAMES if g.game_id == "2026_03_KC_MIA"]  # MIA home, spread -11.5
    assert (game.favored_by("KC"), game.favored_by("MIA")) == (11.5, -11.5)
    assert (game.implied_points("KC"), game.implied_points("MIA")) == (29.0, 17.5)
    assert game.implied_points("BUF") is None


def test_a_game_without_a_line_has_none() -> None:
    row = {
        "game_id": "2026_09_A_B",
        "season": "2026",
        "game_type": "REG",
        "week": "9",
        "gameday": "2026-11-01",
        "gametime": "13:00",
        "away_team": "KC",
        "home_team": "MIA",
        "spread_line": "",
        "total_line": "NA",
    }
    [game] = parse_games([row], season=2026)
    assert game.spread_line is None and game.implied_points("KC") is None


# -- agreement ------------------------------------------------------------------------------------


def f(approach: Any, pick: Any, error: str | None = None) -> Forecast:
    return Forecast(approach, pick, "r", error=error)


@pytest.mark.parametrize(
    ("picks", "verdict", "confidence", "phrase"),
    [
        (("A", "A", "A"), "favor_a", "high", "3 of 3 forecasters favor: A (high confidence)."),
        (("B", "B", "no_edge"), "favor_b", "medium", "2 of 3 forecasters favor: B (medium"),
        (("no_edge", "A", "no_edge"), "favor_a", "low", "1 of 3 forecasters favor: A (low"),
        (("A", "B", "A"), "coin_flip", None, "Coin flip: the forecasters split."),
        (("A", "B", "no_edge"), "coin_flip", None, "Coin flip"),
        (("no_edge",) * 3, "no_edge", None, "no change from projections"),
    ],
)
def test_agreement_is_the_confidence_and_a_split_is_a_coin_flip(
    picks: tuple[str, ...], verdict: str, confidence: str | None, phrase: str
) -> None:
    result = consensus(
        [f(a, p) for a, p in zip(("usage", "matchup", "game_script"), picks, strict=True)]
    )
    assert (result.verdict, result.confidence) == (verdict, confidence)
    assert phrase in result.phrase("A", "B")


def test_a_failed_forecaster_is_left_out_not_counted() -> None:
    result = consensus([f("usage", "A"), f("matchup", "B", error="down"), f("game_script", "A")])
    assert (result.verdict, result.confidence) == ("favor_a", "medium")


FACTS = [ForecastFact("G0", "KC is favored by 11.5", "https://schedule")]


@pytest.mark.parametrize(
    ("answer", "problem"),
    [
        ({"pick": "A", "reason": "x", "fact_ids": []}, "must cite"),
        ({"pick": "B", "reason": "x", "fact_ids": ["U0"]}, "not in your facts"),
        ({"pick": "A", "reason": " ", "fact_ids": ["G0"]}, "one sentence"),
    ],
)
def test_a_pick_must_cite_its_own_facts(answer: dict[str, Any], problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        check_answer(ForecastAnswer.model_validate(answer), FACTS)
    check_answer(
        ForecastAnswer.model_validate({"pick": "no_edge", "reason": "", "fact_ids": []}), FACTS
    )


# -- independence ---------------------------------------------------------------------------------


QUESTION = Question(2, "toss-up", "start One (WR, KC)", "start Two (WR, MIA) instead")
SHEETS: dict[Approach, list[ForecastFact]] = {
    "usage": [ForecastFact("U0", "One: targets + carries up", "https://stats")],
    "matchup": [ForecastFact("M0", "MIA allows the most to WRs", "https://stats")],
    "game_script": [ForecastFact("G0", "KC favored by 11.5", "https://schedule")],
}


def test_each_forecaster_sees_only_its_own_facts_and_they_run_at_once() -> None:
    messages = Forecasters({"usage": "A", "matchup": "B", "game_script": "A"}, pause=0.05)
    results = run_forecasters(client(messages), "claude-sonnet-5", [(QUESTION, SHEETS)])
    assert messages.peak == 3  # concurrent: none can see another's answer first
    for call in messages.calls:
        prompt = call["messages"][0]["content"]
        own = {"usage": "U0", "matchup": "M0", "game_script": "G0"}[approach_of(call) or ""]
        assert [fid for fid in ("U0", "M0", "G0") if f"{fid}:" in prompt] == [own]
    forecasts = results[2]
    assert [x.pick for x in forecasts] == ["A", "B", "A"]
    assert forecasts[2].sources == ("https://schedule",)
    assert consensus(forecasts).verdict == "coin_flip"


def test_a_forecaster_with_no_facts_abstains_without_a_call() -> None:
    messages = Forecasters({"usage": "A", "matchup": "A", "game_script": "A"})
    sheets: dict[Approach, list[ForecastFact]] = {**SHEETS, "matchup": []}
    [usage_f, matchup_f, script_f] = run_forecasters(
        client(messages), "claude-sonnet-5", [(QUESTION, sheets)]
    )[2]
    assert len(messages.calls) == 2
    assert (matchup_f.pick, matchup_f.called) == ("no_edge", False)
    assert consensus([usage_f, matchup_f, script_f]).confidence == "medium"


# -- fact sheets ----------------------------------------------------------------------------------


def test_each_sheet_is_built_from_its_own_data() -> None:
    players = {
        "one": Player(player_id="one", full_name="Player One", position="WR", team="KC"),
        "two": Player(player_id="two", full_name="Player Two", position="WR", team="MIA"),
    }
    actuals = [
        WeeklyActual("one", 2026, w, "WR", StatLine(rec_tgt=t), team="KC", opponent="X")
        for w, t in ((1, 3.0), (2, 9.0), (3, 10.0))
    ]
    weather = [
        Evidence(
            kind="weather", text="Wind 25 mph.", source="Open-Meteo", url="https://w", team="MIA"
        )
    ]
    sheets = fact_sheets(
        ["one", "two"],
        players,
        week=3,
        games=GAMES,
        actuals=actuals,
        scoring={"rec": 1.0},
        weather=weather,
    )
    [u] = sheets["usage"]
    assert (
        u.fact_id == "U0"
        and "Player One (WR, KC): targets + carries" in u.text
        and "(up)" in u.text
    )
    [m] = sheets["matchup"]  # no points-allowed ranks from one week of data: only the weather
    assert m.text == "Player Two (WR, MIA)'s game: Wind 25 mph." and m.source == "https://w"
    g0, g1 = sheets["game_script"]
    assert "KC is favored by 11.5 away at MIA; over/under 46.5" in g0.text
    assert "implies 29.0 points for KC" in g0.text
    assert "MIA is a 11.5-point underdog at home vs KC" in g1.text


# -- the lineup step ------------------------------------------------------------------------------


def test_a_close_call_becomes_an_item_with_the_forecasters_agreement(
    lineup_scenario: LineupScenario, tmp_path: Any
) -> None:
    store, run_id = store_with_run(tmp_path, lineup_scenario.league.league_id)
    messages = Forecasters({"usage": "A", "matchup": "A", "game_script": "B"})
    base = inputs(lineup_scenario, store, messages)
    wide = ScoutConfig(n_candidates=3, toss_up_gap=0.4, close_call_gap=0.9)  # everything is close
    step_inputs = replace(
        base,
        config=wide,
        forecasters=ForecasterConfig(base.agent_client, "claude-sonnet-5", store),
    )
    ctx = LeagueContext(**{**vars(context(lineup_scenario)), "run_id": run_id})
    extras = lineup_step(ctx, step_inputs)
    calls = [i for i in extras.fyi if i.headline.startswith("Close call")]
    assert calls and len(calls) <= 2
    first = calls[0]
    assert re.match(r"Close call \(toss-up\): A start .*, or B start .*\?", first.headline)
    # no nflverse stats or weather here: only the betting line gives a forecaster facts
    assert {approach_of(c) for c in messages.calls} == {"game_script"}
    assert first.detail.startswith("1 of 3 forecasters favor: B (low confidence).")
    assert "Usage: no edge. No usage data for these players." in first.detail
    assert first.sources == ("https://github.com/nflverse/nflverse-data/releases/tag/schedules",)
    saved = [r for r in store.recommendations_for_run(run_id) if r.agent == "forecasters"]
    assert saved and saved[0].payload[0]["verdict"] == "favor_b"


def test_off_means_no_forecasters(lineup_scenario: LineupScenario, tmp_path: Any) -> None:
    store, run_id = store_with_run(tmp_path, lineup_scenario.league.league_id)
    messages = Forecasters({"usage": "A", "matchup": "A", "game_script": "A"})
    wide = ScoutConfig(n_candidates=3, toss_up_gap=0.4, close_call_gap=0.9)
    ctx = LeagueContext(**{**vars(context(lineup_scenario)), "run_id": run_id})
    extras = lineup_step(ctx, replace(inputs(lineup_scenario, store, messages), config=wide))
    assert messages.calls == []
    assert not any(i.headline.startswith("Close call") for i in extras.fyi)
