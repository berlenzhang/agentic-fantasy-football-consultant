"""The backtest harness: look-ahead guards, the as-of view of a past week, a full replay of all
four variants through fake models, the report, and loading a past season."""

import csv
import dataclasses
import re
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from conftest import LineupScenario, load_games
from ffa.agents import lineup_agent, researcher, single_agent, skeptic
from ffa.agents.base import AgentClient
from ffa.backtest.data import (
    NoReplay,
    SeasonData,
    WeekInputs,
    _lineup_then,
    _roster_then,
    as_of,
    blind_name,
    decision_time,
    outcome,
)
from ffa.backtest.fetch import BacktestError, default_weeks, load_season, parse_weeks, past_league
from ffa.backtest.guard import Ledger, LookAheadError, require_before, require_prior_weeks
from ffa.backtest.replay import (
    BacktestResult,
    CloseCallCheck,
    Played,
    ReplayConfig,
    WeekResult,
    replay_season,
)
from ffa.backtest.report import Paired, findings, render_markdown, summarize, to_json
from ffa.data.nflverse_stats import WeeklyActual
from ffa.data.projections import StatLine
from ffa.sim.scout import ScoutConfig
from ffa.sleeper.models import Matchup, Transaction
from ffa.store.state import StateStore

GAMES = load_games()
WEEK = 3
DECISION = decision_time(GAMES, WEEK)


# -- the guards -----------------------------------------------------------------------------------


def test_the_guards_refuse_anything_from_after_the_decision() -> None:
    require_before(DECISION - timedelta(hours=1), DECISION, "x")
    with pytest.raises(LookAheadError, match="after the simulated decision time"):
        require_before(DECISION + timedelta(seconds=1), DECISION, "the injury report")
    require_prior_weeks([1, 2], 3, "stats")
    with pytest.raises(LookAheadError, match=r"week\(s\) \[3\]"):
        require_prior_weeks([1, 3], 3, "stats")


def test_the_ledger_counts_and_orders_by_how_little_is_guaranteed() -> None:
    ledger = Ledger()
    ledger.note("a", "s", "guaranteed", "fine")
    ledger.note("b", "s", "not_guaranteed", "risky", count=2)
    ledger.note("b", "s", "not_guaranteed", "risky")
    ledger.note("c", "s", "missing", "gap")
    ledger.note("d", "s", "assumed", "maybe", count=0)  # applied to nothing: not listed
    assert [(f.key, f.count) for f in ledger.flags()] == [("b", 3), ("c", 1), ("a", 1)]


def test_decision_time_is_ninety_minutes_before_the_first_sunday_kickoff() -> None:
    sundays = [g.kickoff for g in GAMES if g.week == WEEK and g.kickoff.weekday() == 6]
    assert min(sundays) - timedelta(minutes=90) == DECISION


# -- rosters and lineups at the decision time -----------------------------------------------------


def txn(tid: str, created: datetime, adds: dict[str, int], drops: dict[str, int]) -> Transaction:
    return Transaction.model_validate(
        {
            "transaction_id": tid,
            "type": "free_agent",
            "status": "complete",
            "leg": WEEK,
            "created": int(created.timestamp() * 1000),
            "adds": adds,
            "drops": drops,
        }
    )


def test_moves_after_the_decision_are_undone_and_earlier_ones_kept() -> None:
    txns = [
        txn("early", DECISION - timedelta(days=2), {"kept": 1}, {"gone": 1}),
        txn("late", DECISION + timedelta(hours=5), {"late_add": 1}, {"late_drop": 1}),
        txn("theirs", DECISION + timedelta(hours=5), {"x": 2}, {}),
    ]
    roster, undone = _roster_then(["a", "kept", "late_add"], 1, txns, DECISION)
    assert sorted(roster) == ["a", "kept", "late_drop"] and undone == 2


def test_the_lineup_then_carries_last_week_over_with_locks_where_they_were() -> None:
    lineup = _lineup_then(
        previous=["qb", "gone", "rb", "thu"],
        actual=["qb2", "rb", "thu", "wr"],
        roster={"qb", "rb", "thu", "wr", "qb2"},
        locked={"thu"},
        slots=4,
    )
    # gone: dropped; thu: moved to where he was really started before his Thursday kickoff
    assert lineup == ["qb", "0", "thu", "0"]


# -- a season built from the lineup fixture -------------------------------------------------------


def write_projections(root: Path, s: LineupScenario, week: int = WEEK) -> Path:
    folder = root / f"week{week:02d}"
    folder.mkdir(parents=True)
    with (folder / "consensus.csv").open("w", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(["player", "team", "pos", "rec_yd"])
        for pid, pts in s.points.items():
            p = s.players[pid]
            out.writerow([p.full_name, p.team, p.position, pts * 10])
    return root


def actual(pid: str, week: int, yards: float, team: str, season: int = 2026) -> WeeklyActual:
    return WeeklyActual(pid, season, week, "WR", StatLine(rec_yd=yards), team=team, opponent="X")


def season(s: LineupScenario, root: Path, **changes: Any) -> SeasonData:
    finals = []
    for m in s.matchups:
        points = {p: (s.points.get(p, 0.0) + (5.0 if p == "m_wr4" else 0.0)) for p in m.players}
        points["SF"] = 7.0
        total = sum(points.get(p, 0.0) for p in m.starters)
        finals.append(m.model_copy(update={"players_points": points, "points": round(total, 2)}))
    players = {
        pid: p.model_copy(update={"injury_status": "IR"}) if pid == "m_wr1" else p
        for pid, p in s.players.items()
    }
    data = SeasonData(
        league=s.league,
        my_roster_id=s.my_roster_id,
        team_names={1: "Mine", 2: "Rival"},
        players=players,  # m_wr1 is "IR" today: the replay must not see that
        games=GAMES,
        actuals=[
            actual("m_wr3", 1, 40, "DAL"),
            actual("m_wr3", 2, 50, "DAL"),  # his team back then; Sleeper says otherwise today
            actual("m_wr3", 3, 999, "DAL"),  # week 3 itself: must never be seen
        ],
        prior_actuals=[],
        injury_rows=[
            {
                "season": "2026",
                "week": "3",
                "team": s.players["m_wr2"].team or "",
                "position": "WR",
                "full_name": "Mine WR Two",
                "gsis_id": "",
                "report_status": "Out",
                "report_primary_injury": "Hamstring",
                "report_secondary_injury": "",
                "practice_primary_injury": "Hamstring",
                "practice_secondary_injury": "",
                "practice_status": "Did Not Participate In Practice",
            }
        ],
        matchups={2: list(s.matchups), 3: finals},
        transactions={3: []},
        projections_dir=write_projections(root, s),
    )
    return dataclasses.replace(data, **changes)


def test_a_week_as_of_its_decision_time(lineup_scenario: LineupScenario, tmp_path: Path) -> None:
    ledger = Ledger()
    wk = as_of(season(lineup_scenario, tmp_path), WEEK, ledger, blind=True)
    assert wk.decision_time == DECISION
    assert {a.week for a in wk.actuals} == {1, 2}  # week 3's own stats are never seen
    assert wk.players["m_wr1"].injury_status is None  # today's "IR" is discarded
    assert wk.players["m_wr2"].injury_status == "Out"  # the week's report is used
    assert wk.players["m_wr3"].team == "DAL"  # his team then, from the stats before the week
    assert wk.players["m_wr2"].full_name == blind_name("m_wr2")  # pseudonyms in every prompt
    assert wk.players["SF"].display_name == lineup_scenario.players["SF"].display_name
    [item] = wk.injury_items
    assert item.player_id == "m_wr2" and "Mine WR Two" not in item.headline
    assert blind_name("m_wr2") in item.headline and "game status Out" in item.headline
    assert item.published_at == DECISION
    keys = {f.key: f.guarantee for f in ledger.flags()}
    assert keys["projections"] == "not_guaranteed" and keys["injury_report"] == "assumed"
    assert keys["rosters"] == "guaranteed" and keys["betting_lines"] == "assumed"


def test_results_are_structurally_out_of_reach_of_the_deciders() -> None:
    fields = {f.name for f in dataclasses.fields(WeekInputs)}
    assert not fields & {"points", "players_points", "my_points", "opponent_points"}


def test_a_week_without_projections_is_skipped(
    lineup_scenario: LineupScenario, tmp_path: Path
) -> None:
    data = season(lineup_scenario, tmp_path / "a", projections_dir=tmp_path / "empty")
    with pytest.raises(NoReplay, match="no projections for week 3"):
        as_of(data, WEEK, Ledger(), blind=True)


def test_the_outcome_is_the_real_score(lineup_scenario: LineupScenario, tmp_path: Path) -> None:
    result = outcome(season(lineup_scenario, tmp_path), WEEK)
    assert result.my_starters[0] == "m_qb1" and result.points["SF"] == 7.0
    assert result.opponent_points > 0


# -- a full replay --------------------------------------------------------------------------------


def usage() -> SimpleNamespace:
    return SimpleNamespace(
        input_tokens=20, output_tokens=10, cache_creation_input_tokens=0, cache_read_input_tokens=0
    )


def reply(answer: dict[str, Any]) -> SimpleNamespace:
    block = SimpleNamespace(type="tool_use", id="t", name="respond", input=answer)
    return SimpleNamespace(content=[block], usage=usage(), stop_reason="tool_use")


class Agents:
    """Answers as whichever agent is asking, and keeps every prompt it was shown."""

    def __init__(self, single_pick: int = 1) -> None:
        self.single_pick = single_pick
        self.prompts: list[tuple[str, str]] = []

    def create(self, **kwargs: Any) -> Any:
        system = kwargs["system"][0]["text"]
        prompt = kwargs["messages"][0]["content"]
        if system == researcher.SYSTEM_PROMPT:
            self.prompts.append(("researcher", prompt))
            items = sorted({int(i) for i in re.findall(r"\bN(\d+)\b", prompt)})
            if not items:
                return reply(
                    {
                        "status": "no_change",
                        "summary": researcher.NO_CHANGE,
                        "summary_sources": [],
                        "item_ids": [],
                        "item_actions": [],
                        "item_reasons": [],
                    }
                )
            return reply(
                {
                    "status": "act_now",
                    "summary": "Ruled out.",
                    "summary_sources": ["N0"],
                    "item_ids": items,
                    "item_actions": ["act_now"] * len(items),
                    "item_reasons": ["out"] * len(items),
                }
            )
        if system == lineup_agent.SYSTEM_PROMPT:
            self.prompts.append(("lineup", prompt))
            ids = re.findall(r"starter_player_ids: (\[.*?\])", prompt)
            return reply(
                {
                    "candidate_id": 0,
                    "starter_player_ids": eval(ids[0]),
                    "verdict": "no_change_from_projections",
                    "evidence_ids": [],
                    "evidence_claims": [],
                    "rationale": "",
                    "confidence": "high",
                }
            )
        if system == single_agent.SYSTEM_PROMPT:
            self.prompts.append(("single", prompt))
            candidates = [int(c) for c in re.findall(r"^Candidate (\d+):", prompt, re.M)]
            facts = re.findall(r"^(\w+\d+):", prompt, re.M)
            pick = self.single_pick if self.single_pick in candidates else 0
            return reply(
                {
                    "candidate_id": pick,
                    "reason": "Per the facts.",
                    "fact_ids": facts[:1] if pick else [],
                    "confidence": "medium",
                }
            )
        if system == skeptic.SYSTEM_PROMPT:
            self.prompts.append(("skeptic", prompt))
            ids = [int(i) for i in re.findall(r"^Subject (\d+) ", prompt, re.M)]
            return reply(
                {
                    "subject_ids": ids,
                    "verdicts": ["agree"] * len(ids),
                    "severities": ["none"] * len(ids),
                    "concerns": [""] * len(ids),
                    "evidence": [""] * len(ids),
                }
            )
        if "independent forecasters" in system:
            self.prompts.append(("forecaster", prompt))
            return reply({"pick": "no_edge", "reason": "", "fact_ids": []})
        raise AssertionError(f"unexpected agent: {system[:60]}")


def config(tmp_path: Path, messages: Any, **changes: Any) -> ReplayConfig:
    base = ReplayConfig(
        client=AgentClient(client=SimpleNamespace(messages=messages), daily_cap_usd=5.0),
        store=StateStore(tmp_path / "backtest.sqlite"),
        lineup_model="claude-sonnet-5",
        single_agent_model="claude-sonnet-5",
        researcher_model="claude-haiku-4-5",
        skeptic_model="claude-opus-5",
        forecaster_model="claude-sonnet-5",
        scout=ScoutConfig(n_candidates=3),
        n=2_000,
        concurrency=2,
    )
    return dataclasses.replace(base, **changes)


def test_all_four_variants_replay_and_score(
    lineup_scenario: LineupScenario, tmp_path: Path
) -> None:
    messages = Agents()
    data = season(lineup_scenario, tmp_path / "p")
    result = replay_season(data, [WEEK, 4], config(tmp_path, messages), league_name="Test")
    assert result.skipped == {
        4: f"no projections for week 4 (expected CSVs in {tmp_path / 'p' / 'week04'})"
    }
    [week] = result.weeks
    assert set(week.played) == {"actual", "baseline", "single_agent", "multi_agent"}
    base, mine = week.played["baseline"], week.played["actual"]
    # the report said Out: the projections-only baseline doesn't start him; you did
    assert "m_wr2" not in {p for _s, p in base.lineup} and "m_wr2" in {p for _s, p in mine.lineup}
    assert all(p.win_probability is not None for p in week.played.values())
    # DEF is unmodeled: every variant scores it as you set it (SF, 7 points)
    for p in week.played.values():
        assert dict(p.lineup).get("DEF") in (None, "SF")
    assert mine.points == pytest.approx(
        sum(lineup_scenario.points.get(p, 0.0) for p in lineup_scenario.matchups[0].starters) + 7.0
    )
    agents = {name for name, _ in messages.prompts}
    assert {"researcher", "single"} <= agents
    for _name, prompt in messages.prompts:  # blind: no real player name reaches a model
        assert not re.search(r"Mine (QB|RB|WR|TE) (One|Two|Three|Four|Five)", prompt)
    single_prompt = next(p for n, p in messages.prompts if n == "single")
    assert "N0: " + blind_name("m_wr2") in single_prompt  # the week's injury report
    assert "999" not in "".join(p for _n, p in messages.prompts)  # week 3's stats never leak
    keys = {f.key for f in result.ledger.flags()}
    assert {"model_knowledge", "no_web_search", "no_news_feeds", "no_inactives"} <= keys


def test_the_free_variants_make_no_model_call(
    lineup_scenario: LineupScenario, tmp_path: Path
) -> None:
    class NoModel:
        def create(self, **_kwargs: Any) -> Any:
            raise AssertionError("no model call allowed")

    data = season(lineup_scenario, tmp_path / "p")
    cfg = config(tmp_path, NoModel(), variants=frozenset({"actual", "baseline"}))
    [week] = replay_season(data, [WEEK], cfg, league_name="Test").weeks
    assert set(week.played) == {"actual", "baseline"}


# -- the report -----------------------------------------------------------------------------------


def played(v: Any, points: float, wp: float, opp: float, lineup: Any = (("WR", "a"),)) -> Played:
    return Played(v, lineup, wp, points, won=points > opp, tie=points == opp)


def fake_result(n: int = 6, gain: float = 5.0) -> BacktestResult:
    result = BacktestResult("Test League", 2025)
    for w in range(1, n + 1):
        opp = 100.0
        result.weeks.append(
            WeekResult(
                week=w,
                decision_time=DECISION,
                opponent_points=opp,
                played={
                    "actual": played("actual", 95.0, 0.4, opp),
                    "baseline": played("baseline", 98.0 + w, 0.5, opp),
                    "single_agent": played("single_agent", 98.0 + w, 0.5, opp),
                    "multi_agent": played("multi_agent", 98.0 + w + gain, 0.6, opp, (("WR", "b"),)),
                },
                close_calls=(
                    CloseCallCheck("toss-up", ("a",), ("b",), "favor_b", "medium", 10.0, 12.0),
                ),
                skeptic={"verdict": "agree", "severity": "none", "flagged": "False", "concern": ""},
                deviation=f"{blind_name('b')} was ruled in.",
            )
        )
    result.ledger.note("projections", "your CSVs", "not_guaranteed", "unverifiable")
    result.ledger.note("no_inactives", "Sleeper", "missing", "no inactives")
    return result


def test_paired_differences_say_when_they_are_noise() -> None:
    steady = Paired("multi_agent", "baseline", (5.0, 5.1, 4.9, 5.0, 5.2))
    assert steady.real and "a real difference" in steady.phrase()
    noisy = Paired("multi_agent", "baseline", (20.0, -18.0, 15.0, -12.0, 3.0))
    assert not noisy.real and "within noise" in noisy.phrase()
    assert not Paired("multi_agent", "baseline", (9.0, 9.0, 9.0)).real  # under 5 weeks: never


def test_findings_sort_into_helps_hurts_and_cant_tell() -> None:
    names = {"a": "Alpha Player (WR)", "b": "Beta Player (WR)"}
    found = findings(fake_result(gain=5.0), names)
    assert any("Against the projections-only baseline" in t for t in found["helps"])
    assert any("changed the lineup from the baseline in 6 of 6" in t for t in found["helps"])
    assert any(
        "medium confidence picked the higher-scoring side 6 of 6" in t for t in found["unclear"]
    )  # 6 < 10 close calls: too few to judge
    assert any("never flagged" in t for t in found["unclear"])
    worse = findings(fake_result(gain=-5.0), names)
    assert any("Against the projections-only baseline" in t for t in worse["hurts"])


def test_the_report_has_every_section_and_real_names(tmp_path: Path) -> None:
    names = {"a": "Alpha Player (WR)", "b": "Beta Player (WR)"}
    result = fake_result()
    text = render_markdown(
        result, names, cost={"usd": 1.23, "calls": 9, "tokens": 900, "by_label": {"lineup": 6}}
    )
    for heading in (
        "## Where the multi-agent version helps, and where it doesn't",
        "## Results",
        "## Calibration of win probabilities",
        "## Weeks the multi-agent lineup differed from the baseline",
        "## Close calls",
        "## Skeptic",
        "## Week by week",
        "## Look-ahead",
        "## Cost",
    ):
        assert heading in text
    assert "Beta Player (WR) was ruled in." in text  # pseudonyms turned back into names
    assert blind_name("b") not in text
    assert "**Read with care:** look-ahead could not be ruled out for: `projections`" in text
    assert "| (d) Multi-agent system | 6 |" in text
    assert "$1.23 over 9 model call(s)" in text
    summary = summarize(result)
    assert summary["multi_agent"].wins == 6 and summary["actual"].wins == 0
    assert '"guarantee": "not_guaranteed"' in to_json(result)


# -- loading a past season ------------------------------------------------------------------------


def test_weeks_parse_and_default_to_the_regular_season(lineup_scenario: LineupScenario) -> None:
    assert parse_weeks("1-3,5, 9-10") == [1, 2, 3, 5, 9, 10]
    for bad in ("0-3", "5-2", "19", ""):
        with pytest.raises(ValueError):
            parse_weeks(bad)
    league = lineup_scenario.league.model_copy(
        update={
            "settings": lineup_scenario.league.settings.model_copy(
                update={"playoff_week_start": 15}
            )
        }
    )
    assert default_weeks(league) == list(range(1, 15))


class FakeSleeper:
    def __init__(
        self, s: LineupScenario, previous: str | None = "old", listed: bool = True
    ) -> None:
        self.s, self.listed = s, listed
        self.current = s.league.model_copy(
            update={"league_id": "new", "previous_league_id": previous}
        )
        self.old = s.league.model_copy(update={"league_id": "old", "season": "2025"})
        self.matchup_weeks: list[int] = []

    def get_league(self, league_id: str) -> Any:
        return {"new": self.current, "old": self.old}[league_id]

    def get_user(self, name: str) -> Any:
        return SimpleNamespace(user_id="u1")

    def get_rosters(self, league_id: str) -> Any:
        from ffa.sleeper.models import Roster

        return [
            Roster(
                roster_id=m.roster_id,
                league_id=league_id,
                owner_id=f"u{m.roster_id}",
                players=m.players,
                starters=m.starters,
            )
            for m in self.s.matchups
        ]

    def get_league_users(self, league_id: str) -> Any:
        from ffa.sleeper.models import LeagueUser

        return [LeagueUser(user_id="u1", display_name="me"), LeagueUser(user_id="u2")]

    def get_matchups(self, league_id: str, week: int) -> list[Matchup]:
        self.matchup_weeks.append(week)
        return list(self.s.matchups)

    def get_transactions(self, league_id: str, week: int) -> list[Transaction]:
        return []

    def get_user_leagues(self, user_id: str, season: str | int) -> list[Any]:
        return [self.old] if self.listed else []


def test_the_past_league_comes_from_previous_league_id(lineup_scenario: LineupScenario) -> None:
    sleeper = FakeSleeper(lineup_scenario)
    assert past_league(sleeper, "new", None).league_id == "old"
    assert past_league(sleeper, "ignored", "old").league_id == "old"
    with pytest.raises(BacktestError, match="in Sleeper; pass --past-league-id"):
        past_league(FakeSleeper(lineup_scenario, previous=None), "new", None)
    unlinked = FakeSleeper(lineup_scenario, previous=None)
    with pytest.raises(BacktestError, match=r"Your 2025 leagues: .* \(old\)"):
        past_league(unlinked, "new", None, user_id="u1")
    with pytest.raises(BacktestError, match="no Sleeper leagues in 2025"):
        past_league(FakeSleeper(lineup_scenario, None, listed=False), "new", None, user_id="u1")


def test_load_season_fetches_last_weeks_lineups_too(
    lineup_scenario: LineupScenario, tmp_path: Path
) -> None:
    sleeper = FakeSleeper(lineup_scenario)
    seasons: list[int] = []
    data = load_season(
        sleeper,
        sleeper.old,
        username="me",
        players=dict(lineup_scenario.players),
        weeks=[3, 4],
        schedule=lambda y: GAMES,
        stats=lambda y: seasons.append(y) or [],  # type: ignore[func-returns-value]
        injury_rows=lambda y: [],
        projections_dir=tmp_path,
    )
    assert data.season == 2025 and data.my_roster_id == 1
    assert sorted(set(sleeper.matchup_weeks)) == [2, 3, 4] and seasons == [2025, 2024]
    assert data.team_names[1] == "me" and data.team_names[2] == "Team 2"


def test_a_past_season_players_team_matches_old_projections(
    lineup_scenario: LineupScenario, tmp_path: Path
) -> None:
    """A player who changed teams since: matched to last season's projections by his team then."""
    moved = dict(lineup_scenario.players)
    moved["m_wr3"] = moved["m_wr3"].model_copy(update={"team": "NYJ"})  # today's team
    data = season(lineup_scenario, tmp_path / "p", players=moved)
    wk = as_of(data, WEEK, Ledger(), blind=False)
    assert wk.players["m_wr3"].team == "DAL"
    assert wk.players["m_wr3"].full_name == "Mine WR Three"  # --no-blind: real names
