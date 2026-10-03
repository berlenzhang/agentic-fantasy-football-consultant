"""The Skeptic: its answer checks, what a finding does to confidence, and the lineup and waiver
steps with it on, off, and failing."""

import re
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from conftest import LineupScenario
from ffa.agents.base import AgentClient, AgentError
from ffa.agents.skeptic import (
    SkepticFact,
    SkepticFinding,
    Subject,
    adjust_confidence,
    review,
)
from ffa.config import Settings
from ffa.email.digest import sample_digest
from ffa.email.render import render_digest
from ffa.jobs.daily import LeagueContext
from ffa.jobs.runner import _skeptic
from ffa.jobs.skeptic_step import SkepticConfig
from ffa.jobs.steps import lineup_step, waiver_step
from test_job_steps import (
    BenchTheScratch,
    RankAsGiven,
    context,
    inputs,
    scratch,
    store_with_run,
    usage,
    waiver_context,
    waiver_inputs,
)


def reply(answer: dict[str, Any]) -> SimpleNamespace:
    block = SimpleNamespace(type="tool_use", id="t", name="respond", input=answer)
    return SimpleNamespace(content=[block], usage=usage(), stop_reason="tool_use")


def is_skeptic(kwargs: dict[str, Any]) -> bool:
    return "You are a skeptic" in str(kwargs.get("system"))


class Skeptic:
    """Answers every subject in the prompt with ``verdict``, citing its first fact; anything
    that isn't the Skeptic goes to ``other`` (the recommending agent's fake)."""

    def __init__(
        self,
        other: Any,
        verdict: str = "veto",
        severity: str = "serious",
        only: str | None = None,  # apply the verdict only to subjects of this kind
    ) -> None:
        self.other, self.verdict, self.severity, self.only = other, verdict, severity, only
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        if not is_skeptic(kwargs):
            return self.other.create(**kwargs)
        self.calls.append(kwargs)
        prompt = kwargs["messages"][0]["content"]
        subjects = re.findall(r"Subject (\d+) \[(.*?)\]: .*\n  Facts about it: (.*)", prompt)
        answer: dict[str, list[Any]] = {
            k: [] for k in ("subject_ids", "verdicts", "severities", "concerns", "evidence")
        }
        for sid, kind, facts in subjects:
            hit = self.only is None or kind == self.only
            answer["subject_ids"].append(int(sid))
            answer["verdicts"].append(self.verdict if hit else "agree")
            answer["severities"].append(self.severity if hit else "none")
            answer["concerns"].append("It ignores the injury designation." if hit else "")
            answer["evidence"].append(facts.split(", ")[0] if hit else "")
        return reply(answer)


def client(messages: Any) -> AgentClient:
    return AgentClient(client=SimpleNamespace(messages=messages), daily_cap_usd=5.0)


# -- the agent ------------------------------------------------------------------------------------


FACTS = [
    SkepticFact("F0", "Starts at WR: A (WR, CIN), projected 12.0; injury designation: Out", "u0"),
    SkepticFact("F1", "Win probability 55%", "u1"),
    SkepticFact("F2", "About someone else", "u2"),
]
SUBJECT = Subject(0, "lineup", "Start A at WR", ("F0", "F1"))


class Answers:
    def __init__(self, *answers: dict[str, Any]) -> None:
        self.answers = list(answers)
        self.calls = 0

    def create(self, **kwargs: Any) -> Any:
        self.calls += 1
        return reply(self.answers.pop(0))


def answer(verdict: str, severity: str, evidence: str, concern: str = "x") -> dict[str, Any]:
    return {
        "subject_ids": [0],
        "verdicts": [verdict],
        "severities": [severity],
        "concerns": [concern],
        "evidence": [evidence],
    }


def test_a_veto_cites_facts_and_maps_them_to_their_sources() -> None:
    messages = Answers(answer("veto", "serious", "F0, F1", "He is listed Out."))
    [finding] = review(client(messages), "claude-opus-5", [SUBJECT], FACTS)
    assert (finding.verdict, finding.fact_ids, finding.evidence) == (
        "veto",
        ("F0", "F1"),
        ("u0", "u1"),
    )
    assert finding.flagged and finding.concern == "He is listed Out."


def test_an_agree_cites_nothing() -> None:
    [finding] = review(
        client(Answers(answer("agree", "none", ""))), "claude-opus-5", [SUBJECT], FACTS
    )
    assert finding.verdict == "agree" and not finding.flagged and finding.evidence == ()


def test_no_subjects_no_call() -> None:
    messages = Answers()
    assert review(client(messages), "claude-opus-5", [], FACTS) == []
    assert messages.calls == 0


@pytest.mark.parametrize(
    "bad",
    [
        answer("veto", "serious", ""),  # uncited
        answer("concern", "serious", "F2"),  # a fact about another subject
        answer("concern", "serious", "F9"),  # no such fact
        answer("veto", "minor", "F0"),  # a veto is serious
        answer("concern", "none", "F0"),
        answer("agree", "serious", ""),
        answer("concern", "minor", "F0", concern="  "),
        {**answer("agree", "none", ""), "subject_ids": [3]},
    ],
)
def test_malformed_findings_are_retried_once_then_refused(bad: dict[str, Any]) -> None:
    messages = Answers(bad, bad)
    with pytest.raises(AgentError):
        review(client(messages), "claude-opus-5", [SUBJECT], FACTS)
    assert messages.calls == 2


def finding(verdict: str, severity: str) -> SkepticFinding:
    return SkepticFinding(0, verdict, severity, "It ignores F0.", ("F0",), ("u0",))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("verdict", "severity", "before", "after"),
    [
        ("veto", "serious", "high", "low"),
        ("concern", "serious", "high", "medium"),
        ("concern", "serious", "low", "low"),
        ("concern", "minor", "high", "high"),  # recorded, not acted on
        ("agree", "none", "medium", "medium"),
    ],
)
def test_what_a_finding_does_to_confidence(
    verdict: str, severity: str, before: Any, after: str
) -> None:
    assert adjust_confidence(before, finding(verdict, severity)) == after
    assert adjust_confidence(before, None) == before  # a failed review changes nothing


def test_only_flagged_findings_make_a_caveat() -> None:
    assert finding("veto", "serious").caveat("high", "low") == (
        "Skeptic veto: It ignores F0. Confidence high → low."
    )
    assert finding("concern", "serious").caveat("low", "low") == "Skeptic concern: It ignores F0."
    assert finding("concern", "minor").caveat("high", "high") is None


def test_the_caveat_is_flagged_in_both_email_formats() -> None:
    digest = sample_digest(datetime(2026, 9, 24, tzinfo=UTC))
    first = digest.leagues[0]
    item = replace(first.action_needed[0], caveat="Skeptic veto: x")
    league = replace(first, action_needed=(item, *first.action_needed[1:]))
    html, text = render_digest(replace(digest, leagues=(league, *digest.leagues[1:])))
    assert '<p class="item-caveat">&#9888; Skeptic veto: x</p>' in html
    assert "  !! Skeptic veto: x" in text
    assert html.count("item-caveat") == 2  # the CSS rule and this one item


# -- the lineup step ------------------------------------------------------------------------------


def skeptic_inputs(s: LineupScenario, store: Any, messages: Any) -> Any:
    base = inputs(s, store, messages)
    return replace(base, skeptic=SkepticConfig(base.agent_client, "claude-opus-5", store))


def scratched_ctx(s: LineupScenario, run_id: str) -> LeagueContext:
    ctx = context(s, classified=[scratch()])
    return LeagueContext(**{**vars(ctx), "run_id": run_id, "news_items": [scratch().item]})


def test_a_lineup_veto_lowers_confidence_and_flags_a_caveat(
    lineup_scenario: LineupScenario, tmp_path: Any
) -> None:
    store, run_id = store_with_run(tmp_path, lineup_scenario.league.league_id)
    messages = Skeptic(BenchTheScratch("m_wr2"))
    extras = lineup_step(
        scratched_ctx(lineup_scenario, run_id), skeptic_inputs(lineup_scenario, store, messages)
    )
    [call] = messages.calls
    prompt = call["messages"][0]["content"]
    assert "He was scratched after warmups" not in prompt  # never the agent's reasoning
    assert "Mine WR Two scratched" in prompt  # the publisher's headline, unlabelled
    assert "act_now" not in prompt
    [item] = extras.action_needed
    assert item.caveat == (
        "Skeptic veto: It ignores the injury designation. Confidence high → low."
    )
    lineup, skeptic = store.recommendations_for_run(run_id)
    assert lineup.agent == "lineup" and skeptic.agent == "skeptic"
    assert skeptic.payload["verdict"] == "veto" and skeptic.payload["kind"] == "lineup"
    assert (skeptic.payload["confidence_before"], skeptic.payload["confidence_after"]) == (
        "high",
        "low",
    )


def test_a_quiet_lineup_is_agreed_by_code_without_a_call(
    lineup_scenario: LineupScenario, tmp_path: Any
) -> None:
    store, run_id = store_with_run(tmp_path, lineup_scenario.league.league_id)
    messages = Skeptic(BenchTheScratch("m_wr2"))
    ctx = LeagueContext(**{**vars(context(lineup_scenario)), "run_id": run_id})
    extras = lineup_step(ctx, skeptic_inputs(lineup_scenario, store, messages))
    assert messages.calls == []
    [item] = extras.fyi
    assert item.caveat is None
    [_, skeptic] = store.recommendations_for_run(run_id)
    assert skeptic.payload["verdict"] == "agree"


def test_off_means_no_review_and_no_caveat(lineup_scenario: LineupScenario, tmp_path: Any) -> None:
    store, run_id = store_with_run(tmp_path, lineup_scenario.league.league_id)
    messages = Skeptic(BenchTheScratch("m_wr2"))
    extras = lineup_step(
        scratched_ctx(lineup_scenario, run_id), inputs(lineup_scenario, store, messages)
    )
    assert messages.calls == []
    assert extras.action_needed[0].caveat is None
    assert [r.agent for r in store.recommendations_for_run(run_id)] == ["lineup"]


def test_the_setting_and_the_flag_decide_whether_it_runs() -> None:
    services: Any = SimpleNamespace(agent_client=object(), store=object())
    assert _skeptic(Settings(skeptic_enabled=False), services) is None
    config = _skeptic(Settings(skeptic_enabled=True, skeptic_model="claude-sonnet-5"), services)
    assert config is not None and config.model == "claude-sonnet-5"


# -- the waiver step ------------------------------------------------------------------------------


def skeptic_waivers(s: LineupScenario, store: Any, messages: Any) -> Any:
    base = waiver_inputs(s, store, messages)
    return replace(base, skeptic=SkepticConfig(base.agent_client, "claude-opus-5", store))


def test_a_serious_concern_on_a_claim_is_flagged_and_the_stream_is_left_alone(
    lineup_scenario: LineupScenario, tmp_path: Any
) -> None:
    store, run_id = store_with_run(tmp_path, lineup_scenario.league.league_id)
    messages = Skeptic(RankAsGiven(), "concern", "serious", only="waiver claim")
    extras = waiver_step(
        waiver_context(lineup_scenario, run_id), skeptic_waivers(lineup_scenario, store, messages)
    )
    [call] = messages.calls  # one call for every shown option
    prompt = call["messages"][0]["content"]
    assert "Grounded in the option's reasons" not in prompt  # the agent's rationale stays out
    assert "Claim Free Receiver (WR, TEN)" in prompt and "FAAB: $100 of $100 left" in prompt
    [claim] = extras.action_needed
    assert claim.caveat == (
        "Skeptic concern: It ignores the injury designation. Confidence medium → low."
    )
    [stream] = extras.watch
    assert stream.caveat is None
    reviews = [r for r in store.recommendations_for_run(run_id) if r.agent == "skeptic"]
    assert sorted(r.payload["verdict"] for r in reviews) == ["agree", "concern"]


def test_a_failed_skeptic_changes_nothing_and_says_so(
    lineup_scenario: LineupScenario, tmp_path: Any
) -> None:
    class BrokenSkeptic(Skeptic):
        def create(self, **kwargs: Any) -> Any:
            if is_skeptic(kwargs):
                return reply({"nope": 1})
            return self.other.create(**kwargs)

    store, run_id = store_with_run(tmp_path, lineup_scenario.league.league_id)
    extras = waiver_step(
        waiver_context(lineup_scenario, run_id),
        skeptic_waivers(lineup_scenario, store, BrokenSkeptic(RankAsGiven())),
    )
    assert all(i.caveat is None for i in (*extras.action_needed, *extras.watch))
    assert any("skeptic couldn't review the waiver claims" in n for n in extras.notes)
