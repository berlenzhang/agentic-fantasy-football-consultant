"""Thumbs up/down: the links, recording clicks, link scanners, and polling ntfy."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from ffa.config import Settings
from ffa.email.content import Digest, DigestItem, LeagueSection
from ffa.email.render import render_digest
from ffa.http import HttpClient
from ffa.jobs.feedback import (
    FeedbackError,
    FeedbackSource,
    attach_links,
    collect,
    parse_vote,
    vote_url,
)
from ffa.store.state import StateStore
from ffa.validate.gate import HealthReport

NOW = datetime(2026, 9, 24, 12, tzinfo=UTC)


def section(lid: str = "L1") -> LeagueSection:
    return LeagueSection(
        league_id=lid,
        league_name=f"League {lid}",
        team_name="Mine",
        health=HealthReport(lid, NOW, (), ()),
        action_needed=(DigestItem("Start A", "because", ("https://a",)),),
        watch=(DigestItem("Watch B", "because", ("https://b",)),),
    )


def store_with_run(tmp_path: Path, lid: str = "L1") -> tuple[StateStore, str]:
    store = StateStore(tmp_path / "s.sqlite")
    return store, store.start_run(lid, "daily")


def test_a_vote_link_is_a_one_click_ntfy_publish() -> None:
    url = vote_url("https://ntfy.sh/", "my-votes", "tok_1", "up")
    assert url == "https://ntfy.sh/my-votes/publish?m=fb%3Atok_1%3Aup"
    assert parse_vote("fb:tok_1:up") == ("tok_1", "up")
    assert parse_vote("fb:tok:with:colons:down") == ("tok:with:colons", "down")
    for junk in ("hello", "fb:tok:maybe", "xx:tok:up", "fb::up"):
        assert parse_vote(junk) is None


def test_every_item_gets_its_own_token_under_its_league_and_run(tmp_path: Path) -> None:
    store, run_id = store_with_run(tmp_path)
    linked = attach_links(section(), run_id, store, server="https://ntfy.sh", topic="t")
    [start], [watch] = linked.action_needed, linked.watch
    assert start.feedback_up and start.feedback_down and watch.feedback_up
    assert start.feedback_up != watch.feedback_up
    rows = store.connection.execute("SELECT * FROM feedback_links ORDER BY section").fetchall()
    assert [(r["section"], r["headline"], r["league_id"], r["run_id"]) for r in rows] == [
        ("action_needed", "Start A", "L1", run_id),
        ("watch", "Watch B", "L1", run_id),
    ]


def test_the_links_render_in_both_formats_and_only_when_set(tmp_path: Path) -> None:
    store, run_id = store_with_run(tmp_path)
    linked = attach_links(section(), run_id, store, server="https://ntfy.sh", topic="t")
    html, text = render_digest(Digest(generated_at=NOW, leagues=(linked,)))
    assert html.count('class="item-feedback"') == 2 and "&#128077; Yes" in html
    assert "Useful? Yes: https://ntfy.sh/t/publish?m=fb%3A" in text
    plain_html, plain_text = render_digest(Digest(generated_at=NOW, leagues=(section(),)))
    assert 'class="item-feedback"' not in plain_html and "Useful?" not in plain_text


def token(store: StateStore, run_id: str, headline: str = "Start A") -> str:
    return store.issue_feedback_token("L1", run_id, section="action_needed", headline=headline)


def test_a_click_is_recorded_once_and_unknown_tokens_are_refused(tmp_path: Path) -> None:
    store, run_id = store_with_run(tmp_path)
    t = token(store, run_id)
    assert store.record_feedback(t, "up", clicked_at=NOW, message_id="m1") == "recorded"
    assert store.record_feedback(t, "up", clicked_at=NOW, message_id="m1") == "duplicate"
    assert store.record_feedback("forged", "up", clicked_at=NOW, message_id="m2") == (
        "unknown_token"
    )
    [result] = store.feedback("L1")
    assert (result.vote, result.clicks, result.suspect) == ("up", 1, False)
    assert store.feedback("L2") == []  # per league


def test_a_changed_mind_counts_the_latest_but_a_link_scanner_counts_nothing(
    tmp_path: Path,
) -> None:
    store, run_id = store_with_run(tmp_path)
    changed, scanned = token(store, run_id, "Changed"), token(store, run_id, "Scanned")
    store.record_feedback(changed, "up", clicked_at=NOW, message_id="a1")
    store.record_feedback(changed, "down", clicked_at=NOW + timedelta(hours=2), message_id="a2")
    store.record_feedback(scanned, "up", clicked_at=NOW, message_id="b1")
    store.record_feedback(scanned, "down", clicked_at=NOW + timedelta(seconds=3), message_id="b2")
    by_headline = {r.headline: r for r in store.feedback("L1")}
    assert (by_headline["Changed"].vote, by_headline["Changed"].suspect) == ("down", False)
    assert (by_headline["Scanned"].vote, by_headline["Scanned"].suspect) == (None, True)


def poller(lines: list[dict[str, Any]], seen: list[httpx.Request]) -> FeedbackSource:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body = "\n".join(json.dumps(line) for line in lines) + "\n"
        return httpx.Response(200, content=body.encode())

    http = HttpClient(
        "https://ntfy.sh",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=lambda _s: None,
    )
    return FeedbackSource(http, topic="my-votes", token="tk_secret")


def test_collection_polls_the_last_12_hours_and_records_each_vote(tmp_path: Path) -> None:
    store, run_id = store_with_run(tmp_path)
    t = token(store, run_id)
    stamp = int(NOW.timestamp())
    lines = [
        {"id": "open", "event": "open", "time": stamp, "topic": "my-votes"},
        {"id": "v1", "event": "message", "time": stamp, "message": f"fb:{t}:up"},
        {"id": "v2", "event": "message", "time": stamp, "message": "fb:someone-else:down"},
        {"id": "v3", "event": "message", "time": stamp, "message": "hello"},
    ]
    seen: list[httpx.Request] = []
    source = poller(lines, seen)
    first = collect(source, store)
    assert (first.recorded, first.unknown, first.malformed) == (1, 1, 1)
    again = collect(source, store)
    assert (again.recorded, again.duplicate) == (0, 1)  # a re-poll never records twice
    [request] = seen[:1]
    assert request.url.path == "/my-votes/json"
    assert dict(request.url.params) == {"poll": "1", "since": "12h"}
    assert request.headers["Authorization"] == "Bearer tk_secret"


def test_the_feedback_topic_must_be_set_and_separate_from_pushes() -> None:
    base: dict[str, Any] = {"_env_file": None}
    with pytest.raises(FeedbackError, match="not set"):
        FeedbackSource.from_settings(Settings(**base))
    with pytest.raises(FeedbackError, match="must differ"):
        FeedbackSource.from_settings(
            Settings(**base, ntfy_topic="same-topic", feedback_ntfy_topic="same-topic")
        )


def test_collection_never_stops_a_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ffa import cli

    store, run_id = store_with_run(tmp_path)
    t = token(store, run_id)
    seen: list[httpx.Request] = []
    stamp = int(NOW.timestamp())
    good = poller(
        [{"id": "v1", "event": "message", "time": stamp, "message": f"fb:{t}:down"}], seen
    )
    monkeypatch.setattr(cli, "feedback_source", lambda _settings: good)
    settings = Settings(_env_file=None, feedback_ntfy_topic="votes")  # type: ignore[call-arg]
    cli._collect_feedback(settings, store)
    assert [r.vote for r in store.feedback("L1")] == ["down"]

    def down(_settings: Any) -> FeedbackSource:
        raise FeedbackError("ntfy is down")

    monkeypatch.setattr(cli, "feedback_source", down)
    cli._collect_feedback(settings, store)  # a warning, not an exception
