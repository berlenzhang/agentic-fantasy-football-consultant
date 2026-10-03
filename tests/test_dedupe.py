"""Tighter alert dedupe: each rule in jobs/dedupe.py, and the daily job end to end."""

from datetime import UTC, datetime
from typing import Any

import pytest

import test_jobs_daily as daily
from ffa.data.news import NewsItem
from ffa.data.nflverse_injuries import REPORT_URL
from ffa.jobs.daily import JobOptions, LeagueContext, LeagueExtras
from ffa.jobs.dedupe import canonical_url, lineup_push_key, news_keys, research_key
from ffa.push.provider import PushMessage, PushResult
from ffa.store.state import StateStore
from ffa.validate.gate import SLEEPER_INJURIES

NOW = datetime(2026, 9, 22, 12, tzinfo=UTC)


def item(headline: str, url: str, pid: str = "1") -> NewsItem:
    return NewsItem(
        player_id=pid,
        source="rss:Feed",
        url=url,
        published_at=NOW,
        headline=headline,
        summary="",
        fetched_at=NOW,
        confidence=0.9,
        match="exact",
    )


@pytest.mark.parametrize(
    ("raw", "canonical"),
    [
        ("https://www.x.com/a/", "x.com/a"),
        ("http://x.com/a?utm_source=rss&utm_medium=feed#comments", "x.com/a"),
        ("https://X.com/a?id=7&fbclid=abc", "x.com/a?id=7"),
        ("https://x.com/a?b=2&a=1", "x.com/a?a=1&b=2"),
    ],
)
def test_urls_are_canonical(raw: str, canonical: str) -> None:
    assert canonical_url(raw) == canonical


def test_an_article_is_named_by_its_url_and_its_headline() -> None:
    first = news_keys(item("Nacua ruled out!", "https://x.com/a?utm_source=rss"))
    same_link = news_keys(item("Nacua ruled out", "https://www.x.com/a/"))
    syndicated = news_keys(item("NACUA RULED OUT", "https://other.com/story/9"))
    assert first == same_link  # tracking parameters and punctuation don't make it new
    assert set(first) & set(syndicated)  # another outlet's copy shares the headline key


def test_a_status_page_is_named_by_what_it_says_now() -> None:
    questionable = news_keys(item("Nacua - Week 3: game status Questionable", REPORT_URL))
    out = news_keys(item("Nacua - Week 3: game status Out", REPORT_URL))
    assert len(questionable) == 1 and not set(questionable) & set(out)


def test_research_is_keyed_on_its_conclusion_not_its_wording() -> None:
    a = research_key("1", "act_now", ["https://x.com/a?utm_source=x", "https://u"], 3)
    b = research_key("1", "act_now", ["https://u", "https://www.x.com/a"], 3)
    assert a == b
    assert research_key("1", "monitor", ["https://u"], 3) != research_key(
        "1", "act_now", ["https://u"], 3
    )
    assert research_key("1", "act_now", ["https://u"], 4) != research_key(
        "1", "act_now", ["https://u"], 3
    )


def test_a_lineup_change_is_one_key_per_week() -> None:
    assert lineup_push_key(3, ["a", "b"], ["c"]) == lineup_push_key(3, ["b", "a"], ["c"])
    assert lineup_push_key(3, ["a"], ["c"]) != lineup_push_key(4, ["a"], ["c"])
    assert lineup_push_key(3, [], []) == "lineup:3:set"


# -- end to end ------------------------------------------------------------------------------------


@pytest.fixture
def sleeper(server: Any, tmp_path: Any, sleeper_factory: Any) -> Any:
    daily.install_league(server)
    return sleeper_factory(tmp_path / "sleeper-cache")


def act_now(n: int = 1) -> list[Any]:
    reply = daily.tool_reply(
        {
            "status": "act_now",
            "summary": "Ruled out.",
            "summary_sources": ["N0"],
            "item_ids": list(range(n)),
            "item_actions": ["act_now"] * n,
            "item_reasons": ["out"] * n,
        }
    )
    editor = daily.tool_reply(
        {
            "item_ids": [0],
            "headlines": ["Bench Nacua"],
            "details": ["He's out."],
            "ranks": [1],
        }
    )
    return [reply, editor]


def test_a_re_shared_or_syndicated_article_isnt_sent_again(sleeper: Any) -> None:
    store = StateStore()
    daily.run(
        sleeper,
        news_items=[item("Nacua ruled out", "https://x.com/a")],
        agent_replies=act_now(),
        store=store,
    )
    for again in (
        item("Nacua ruled out", "https://www.x.com/a/?utm_source=twitter"),
        item("Nacua ruled out.", "https://syndicator.com/nfl/77"),
    ):
        _r, _s, email, _a = daily.run(
            sleeper, news_items=[again], agent_replies=act_now(), store=store
        )
        assert "Bench Nacua" not in (email.sent.html if email.sent else "")


def test_a_new_injury_status_is_sent_even_on_the_same_report_page(sleeper: Any) -> None:
    store = StateStore()
    daily.run(
        sleeper,
        news_items=[item("Nacua: game status Questionable", REPORT_URL)],
        agent_replies=act_now(),
        store=store,
    )
    _r, _s, email, _a = daily.run(
        sleeper,
        news_items=[item("Nacua: game status Out", REPORT_URL)],
        agent_replies=act_now(),
        store=store,
    )
    assert email.sent is not None and "Bench Nacua" in email.sent.html  # the old key hid this


def test_the_same_digest_is_sent_once_but_a_changed_one_goes_out(sleeper: Any) -> None:
    store = StateStore()
    _first, _s, email1, _a = daily.run(
        sleeper, news_items=[], store=store, news_ok=[SLEEPER_INJURIES]
    )
    assert email1.sent is not None
    again, _s, email2, _a = daily.run(
        sleeper, news_items=[], store=store, news_ok=[SLEEPER_INJURIES]
    )
    assert email2.sent is None and again.sent.provider == "already_sent"
    _changed, _s, email3, _a = daily.run(
        sleeper,
        news_items=[item("Nacua ruled out", "https://x.com/new")],
        agent_replies=act_now(),
        store=store,
    )
    assert email3.sent is not None  # new content is never swallowed as a duplicate
    assert email1.sent.idempotency_key != email3.sent.idempotency_key


class Push:
    name = "push"

    def __init__(self) -> None:
        self.sent: list[PushMessage] = []

    def send(self, message: PushMessage) -> PushResult:
        self.sent.append(message)
        return PushResult(self.name, "p")

    def close(self) -> None:
        pass


def test_the_same_lineup_change_is_pushed_once_across_slates(sleeper: Any) -> None:
    store, push = StateStore(), Push()

    def lineup(line: str, key: str) -> Any:
        def extras(ctx: LeagueContext) -> LeagueExtras:
            return LeagueExtras(push_lines=(line,), push_keys=(key,), urgent=True)

        return extras

    for slate, line in (
        ("13", "Start A; bench B (win 55% → 61%)"),
        ("16", "Start A; bench B (win 56% → 60%)"),
    ):
        options = JobOptions(
            run_key=f"pregame@{slate}", extras=lineup(line, "lineup:3:ab"), push=push
        )
        daily.run(sleeper, news_items=[], news_ok=[SLEEPER_INJURIES], store=store, options=options)
    assert len(push.sent) == 1  # the 4pm slate's run repeats the same change: not re-pushed
    options = JobOptions(
        run_key="pregame@20", extras=lineup("Start C; bench A", "lineup:3:ca"), push=push
    )
    daily.run(sleeper, news_items=[], news_ok=[SLEEPER_INJURIES], store=store, options=options)
    assert len(push.sent) == 2 and "Start C" in push.sent[1].body


def test_merging_a_jobs_steps_keeps_each_push_key_with_its_line() -> None:
    from ffa.jobs.runner import _merge

    merged = _merge(
        [
            LeagueExtras(push_lines=("weather",)),  # an unkeyed line
            LeagueExtras(push_lines=("Start A; bench B",), push_keys=("lineup:3:ab",)),
            LeagueExtras(push_lines=("x", "y"), push_keys=("kx",)),  # keys only its first line
        ]
    )
    assert merged.push_lines == ("weather", "Start A; bench B", "x", "y")
    assert merged.push_keys == (None, "lineup:3:ab", "kx", None)
