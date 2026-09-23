"""The Lineup agent against a fake Anthropic client, over the week3 lineup fixture.

The three cases it exists for: (a) nothing new means the optimizer's pick, verdict
no_change_from_projections; (b) a late scratch is a valid, cited deviation to a candidate that
benches him; (c) an answer that isn't exactly one of the candidates is rejected, retried once,
then raised.
"""

from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from conftest import LineupScenario
from ffa.agents.base import AgentClient, AgentError
from ffa.agents.evidence import Evidence, players_concerned
from ffa.agents.lineup_agent import (
    NO_CHANGE_RATIONALE,
    LineupRecommendation,
    recommend_lineup,
)
from ffa.agents.news_agent import Action, ClassifiedNews
from ffa.data.news import NewsItem
from ffa.sim.scout import (
    EvaluatedLineup,
    ScoutConfig,
    ScoutReport,
    close_calls,
    scout_matchup,
)

MODEL = "claude-sonnet-5"
NOW = datetime(2026, 9, 27, 16, 5, tzinfo=UTC)
SCRATCH_URL = "https://example.com/news/wr2-scratched"


def usage() -> SimpleNamespace:
    return SimpleNamespace(
        input_tokens=10, output_tokens=5, cache_creation_input_tokens=0, cache_read_input_tokens=0
    )


def tool_response(input_dict: dict[str, Any]) -> SimpleNamespace:
    block = SimpleNamespace(type="tool_use", id="t1", name="respond", input=input_dict)
    return SimpleNamespace(content=[block], usage=usage(), stop_reason="tool_use", model=MODEL)


class FakeMessages:
    def __init__(self, replies: list[Any]) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.replies.pop(0)


def client_with(replies: list[Any]) -> tuple[AgentClient, FakeMessages]:
    messages = FakeMessages(replies)
    return AgentClient(client=SimpleNamespace(messages=messages), daily_cap_usd=10.0), messages


def news(
    player_id: str, headline: str, action: Action, *, url: str = SCRATCH_URL
) -> ClassifiedNews:
    item = NewsItem(
        player_id=player_id,
        source="rss:Test Feed",
        url=url,
        published_at=NOW,
        headline=headline,
        summary="",
        fetched_at=NOW,
        confidence=0.95,
        match="exact",
    )
    return ClassifiedNews(item=item, action=action, reason="classifier's reason")


def scout(s: LineupScenario, *, cover: set[str] | frozenset[str] = frozenset()) -> ScoutReport:
    return scout_matchup(
        league=s.league,
        week=s.week,
        matchups=s.matchups,
        my_roster_id=s.my_roster_id,
        players=s.players,
        points=s.points,
        residuals=s.residuals,
        unavailable={"o_rb2"},
        cover=cover,
        config=ScoutConfig(n_candidates=3),
        n=5_000,
        rng=np.random.default_rng(11),
    )


def answer(
    candidate: EvaluatedLineup,
    verdict: str,
    *,
    evidence_ids: list[int] | None = None,
    claims: list[str] | None = None,
    starters: list[str] | None = None,
    candidate_id: int | None = None,
    confidence: str = "high",
) -> dict[str, Any]:
    return {
        "candidate_id": candidate.candidate_id if candidate_id is None else candidate_id,
        "starter_player_ids": sorted(candidate.starters) if starters is None else starters,
        "verdict": verdict,
        "evidence_ids": evidence_ids or [],
        "evidence_claims": claims or [],
        "rationale": "model's rationale",
        "confidence": confidence,
    }


def benching(report: ScoutReport, player_id: str) -> EvaluatedLineup:
    return next(c for c in report.candidates if player_id not in c.starters)


# -- (a) no new information: the optimizer's pick ---------------------------------------------


def test_no_new_information_means_no_call_and_the_optimizers_pick(
    lineup_scenario: LineupScenario,
) -> None:
    report = scout(lineup_scenario)
    client, messages = client_with([])
    rec = recommend_lineup(client, MODEL, report, lineup_scenario.league, lineup_scenario.players)
    assert messages.calls == []
    assert rec.verdict == "no_change_from_projections"
    assert rec.recommended_candidate_id == 0
    assert {p.player_id for p in rec.recommended_lineup} == report.top.starters
    assert rec.rationale.startswith(NO_CHANGE_RATIONALE)
    assert rec.evidence == [] and rec.agent_called is False
    assert rec.current_win_probability == report.current.win_probability
    assert rec.recommended_win_probability == rec.optimizer_win_probability


def test_ignored_news_is_not_new_information(lineup_scenario: LineupScenario) -> None:
    report = scout(lineup_scenario, cover={"m_wr2"})
    client, messages = client_with([])
    rec = recommend_lineup(
        client,
        MODEL,
        report,
        lineup_scenario.league,
        lineup_scenario.players,
        news=[news("m_wr2", "Mine WR Two practiced in full", "ignore")],
    )
    assert messages.calls == [] and rec.verdict == "no_change_from_projections"


def test_news_no_candidate_could_act_on_means_no_call(lineup_scenario: LineupScenario) -> None:
    report = scout(lineup_scenario)
    assert all("m_qb1" in c.starters for c in report.candidates)  # the premise
    client, messages = client_with([])
    rec = recommend_lineup(
        client,
        MODEL,
        report,
        lineup_scenario.league,
        lineup_scenario.players,
        news=[news("m_qb1", "Mine QB One questionable with an ankle", "monitor")],
    )
    assert messages.calls == [] and rec.recommended_candidate_id == 0


def test_the_agent_can_see_news_and_still_keep_the_optimizers_pick(
    lineup_scenario: LineupScenario,
) -> None:
    report = scout(lineup_scenario, cover={"m_wr2"})
    client, messages = client_with(
        [tool_response(answer(report.top, "no_change_from_projections"))]
    )
    rec = recommend_lineup(
        client,
        MODEL,
        report,
        lineup_scenario.league,
        lineup_scenario.players,
        news=[news("m_wr2", "Mine WR Two limited in Thursday practice", "monitor")],
    )
    assert len(messages.calls) == 1 and rec.agent_called is True
    assert rec.verdict == "no_change_from_projections" and rec.recommended_candidate_id == 0
    # the model's own words are dropped: keeping the pick needs no narrative
    assert rec.rationale.startswith(NO_CHANGE_RATIONALE) and "model's" not in rec.rationale


def test_a_toss_up_is_said_plainly_and_lowers_confidence(lineup_scenario: LineupScenario) -> None:
    report = scout(lineup_scenario)
    loose = ScoutConfig(n_candidates=3, toss_up_gap=0.5, close_call_gap=0.6)
    report = replace(report, close_calls=close_calls(report.candidates, loose))
    client, _ = client_with([])
    rec = recommend_lineup(client, MODEL, report, lineup_scenario.league, lineup_scenario.players)
    assert rec.toss_up is True and rec.confidence == "low"
    assert "Toss-up:" in rec.rationale
    assert all(c.confidence == "toss_up" for c in rec.close_calls)


# -- (b) a late scratch: a valid, cited deviation ----------------------------------------------


def test_a_late_scratch_leads_to_a_cited_deviation(lineup_scenario: LineupScenario) -> None:
    scratch = news("m_wr2", "Mine WR Two scratched after pregame warmups", "act_now")
    evidence = [Evidence.from_news(scratch)]
    teams = {p: pl.team for p, pl in lineup_scenario.players.items()}
    cover = players_concerned(evidence, lineup_scenario.players, teams)
    assert cover == {"m_wr2"}
    report = scout(lineup_scenario, cover=cover)
    assert "m_wr2" in report.top.starters  # the projections don't know yet
    target = benching(report, "m_wr2")

    client, messages = client_with(
        [
            tool_response(
                answer(
                    target,
                    "deviates_from_optimizer",
                    evidence_ids=[0],
                    claims=["Evidence 0 reports Mine WR Two was scratched after warmups."],
                )
            )
        ]
    )
    rec = recommend_lineup(
        client, MODEL, report, lineup_scenario.league, lineup_scenario.players, news=[scratch]
    )
    assert rec.verdict == "deviates_from_optimizer"
    assert rec.recommended_candidate_id == target.candidate_id
    assert "m_wr2" not in {p.player_id for p in rec.recommended_lineup}
    assert [(e.url, e.source, e.player_id) for e in rec.evidence] == [
        (SCRATCH_URL, "rss:Test Feed", "m_wr2")
    ]
    assert rec.confidence == "high"
    assert rec.recommended_win_probability == target.win_probability
    assert rec.optimizer_win_probability == report.top.win_probability
    assert rec.current_win_probability == report.current.win_probability

    prompt = messages.calls[0]["messages"][0]["content"]
    assert "Mine WR Two scratched after pregame warmups" in prompt
    assert "News agent: act_now" in prompt
    assert f"Candidate {target.candidate_id}" in prompt and "benches Mine WR Two" in prompt


def test_weather_is_cited_through_the_players_team(lineup_scenario: LineupScenario) -> None:
    report = scout(lineup_scenario, cover={"m_wr2"})
    target = benching(report, "m_wr2")
    storm = Evidence(
        kind="weather",
        text="Sustained 35 mph winds forecast for Cincinnati's 1 p.m. kickoff.",
        source="weather:Test Service",
        url="https://example.com/weather/cin",
        team="CIN",
    )
    client, _ = client_with(
        [
            tool_response(
                answer(
                    target,
                    "deviates_from_optimizer",
                    evidence_ids=[0],
                    claims=["Evidence 0 forecasts 35 mph winds for the CIN game."],
                    confidence="medium",
                )
            )
        ]
    )
    rec = recommend_lineup(
        client, MODEL, report, lineup_scenario.league, lineup_scenario.players, weather=[storm]
    )
    assert rec.evidence[0].kind == "weather" and rec.evidence[0].url == storm.url
    assert rec.confidence == "medium"


# -- (c) not one of the candidates: rejected ------------------------------------------------


def _scratch_setup(s: LineupScenario) -> tuple[ScoutReport, list[ClassifiedNews]]:
    items = [news("m_wr2", "Mine WR Two scratched after pregame warmups", "act_now")]
    return scout(s, cover={"m_wr2"}), items


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (lambda a, r: {**a, "candidate_id": 9}, "is not one of the"),
        # the right candidate number, but with a player the optimizer never offered swapped in
        (
            lambda a, r: {
                **a,
                "starter_player_ids": sorted({*a["starter_player_ids"], "m_wr5"} - {"m_wr3"}),
            },
            "introduces ['m_wr5']",
        ),
        # an edit that uses only offered players still isn't the candidate it claims to be
        (
            lambda a, r: {**a, "starter_player_ids": sorted(r.top.starters)},
            "does not match candidate",
        ),
        (lambda a, r: {**a, "evidence_ids": [], "evidence_claims": []}, "must cite at least one"),
        (
            lambda a, r: {**a, "candidate_id": 0, "starter_player_ids": sorted(r.top.starters)},
            "cannot choose candidate 0",
        ),
    ],
)
def test_an_answer_that_isnt_exactly_a_candidate_is_rejected(
    lineup_scenario: LineupScenario, mutate: Any, reason: str
) -> None:
    report, items = _scratch_setup(lineup_scenario)
    valid = answer(
        benching(report, "m_wr2"),
        "deviates_from_optimizer",
        evidence_ids=[0],
        claims=["Evidence 0 says he was scratched."],
    )
    bad = mutate(valid, report)
    client, messages = client_with([tool_response(bad), tool_response(bad)])
    with pytest.raises(AgentError, match="could not produce a valid") as raised:
        recommend_lineup(
            client, MODEL, report, lineup_scenario.league, lineup_scenario.players, news=items
        )
    assert reason in str(raised.value)
    assert len(messages.calls) == 2  # one repair attempt, then it gives up


def test_a_rejected_answer_gets_one_repair_attempt(lineup_scenario: LineupScenario) -> None:
    report, items = _scratch_setup(lineup_scenario)
    target = benching(report, "m_wr2")
    good = answer(target, "deviates_from_optimizer", evidence_ids=[0], claims=["He was scratched."])
    client, messages = client_with(
        [tool_response({**good, "candidate_id": 42}), tool_response(good)]
    )
    rec = recommend_lineup(
        client, MODEL, report, lineup_scenario.league, lineup_scenario.players, news=items
    )
    assert rec.recommended_candidate_id == target.candidate_id
    repair = messages.calls[1]["messages"][-1]["content"][0]
    assert repair["is_error"] is True and "candidate_id 42 is not one of" in repair["content"]


def test_a_recommendation_cannot_claim_a_deviation_without_evidence(
    lineup_scenario: LineupScenario,
) -> None:
    report = scout(lineup_scenario)
    rec = recommend_lineup(
        client_with([])[0], MODEL, report, lineup_scenario.league, lineup_scenario.players
    )
    with pytest.raises(ValidationError, match="cites evidence"):
        LineupRecommendation.model_validate(
            {
                **rec.model_dump(),
                "verdict": "deviates_from_optimizer",
                "recommended_candidate_id": 1,
            }
        )


def test_evidence_without_a_source_url_cannot_exist() -> None:
    with pytest.raises(ValueError, match="rule 4"):
        Evidence(kind="inactive", text="Inactive.", source="x", url=" ", player_id="1")


def test_output_validator_feedback_reaches_the_model(lineup_scenario: LineupScenario) -> None:
    report = scout(lineup_scenario, cover={"m_wr2"})
    client, messages = client_with(
        [tool_response(answer(report.top, "no_change_from_projections"))]
    )
    recommend_lineup(
        client,
        MODEL,
        report,
        lineup_scenario.league,
        lineup_scenario.players,
        news=[news("m_wr2", "Mine WR Two limited in practice", "monitor")],
        feedback="- [on_bye] Mine WR One's team (LAR) is on bye",
    )
    prompt = messages.calls[0]["messages"][0]["content"]
    assert "rejected by the output validator" in prompt and "[on_bye]" in prompt
