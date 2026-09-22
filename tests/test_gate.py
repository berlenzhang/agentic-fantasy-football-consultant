"""The health gate: each way ingestion can go wrong, simulated, and what the report says."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from conftest import ESPN_FEED, NewsServer, load_fixture
from ffa.data.feeds_config import FeedConfig, NewsConfig, SourceToggles
from ffa.data.news import RawNewsItem
from ffa.data.news_service import NewsReport, NewsService, Unmatched
from ffa.http import HttpClient
from ffa.sleeper.models import League, Player, Roster
from ffa.validate.gate import (
    DEFAULT_POLICY,
    NFL_INJURY_REPORT,
    SLEEPER_INJURIES,
    SLEEPER_LEAGUE,
    SLEEPER_PLAYERS,
    SLEEPER_ROSTERS,
    Freshness,
    GatePolicy,
    HealthReport,
    RosterContext,
    SourceIngest,
    Status,
    news_ingests,
    parse_leniently,
    run_gate,
)

NOW = datetime(2026, 9, 21, 12, 0, tzinfo=UTC)
LEAGUE_ID = "L1"
ESPN = "rss:ESPN NFL"


def hours_ago(hours: float) -> datetime:
    return NOW - timedelta(hours=hours)


# -- a healthy league to break -----------------------------------------------------------------


def player(pid: str, name: str | None, position: str | None, team: str | None) -> Player:
    first, _, last = (name or "").partition(" ")
    return Player.model_validate(
        {
            "player_id": pid,
            "first_name": first or None,
            "last_name": last or None,
            "full_name": name,
            "position": position,
            "team": team,
        }
    )


def make_players() -> dict[str, Player]:
    rows = [
        player("1", "Patrick Mahomes", "QB", "KC"),
        player("2", "Kyren Williams", "RB", "LAR"),
        player("3", "Puka Nacua", "WR", "LAR"),
        player("4", "Travis Kelce", "TE", "KC"),
        # Team defenses have no full_name: their first and last name carry it.
        Player.model_validate(
            {
                "player_id": "CLE",
                "first_name": "Cleveland",
                "last_name": "Browns",
                "position": "DEF",
                "team": "CLE",
            }
        ),
        player("5", "Bench Guy", "RB", "KC"),
        player("6", "Bench Gal", "WR", "KC"),
        player("7", "Injured Ivan", "WR", "KC"),
    ]
    return {p.player_id: p for p in rows}


def make_league(**overrides: Any) -> League:
    data: dict[str, Any] = {
        "league_id": LEAGUE_ID,
        "name": "Test League",
        "season": "2026",
        "status": "in_season",
        "total_rosters": 2,
        "roster_positions": ["QB", "RB", "WR", "TE", "DEF", "BN", "BN"],
        "settings": {"reserve_slots": 1},
    }
    return League.model_validate(data | overrides)


def make_roster(roster_id: int = 1, **overrides: Any) -> Roster:
    data: dict[str, Any] = {
        "roster_id": roster_id,
        "league_id": LEAGUE_ID,
        "owner_id": f"u{roster_id}",
        "starters": ["1", "2", "3", "4", "CLE"],
        "players": ["1", "2", "3", "4", "CLE", "5", "6", "7"],
        "reserve": ["7"],
    }
    return Roster.model_validate(data | overrides)


def make_context(
    *,
    league: League | None = None,
    rosters: list[Roster] | None = None,
    players: dict[str, Player] | None = None,
) -> RosterContext:
    return RosterContext(
        league=league or make_league(),
        rosters=rosters if rosters is not None else [make_roster(1), make_roster(2)],
        players=players if players is not None else make_players(),
        roster_id=1,
    )


def healthy_sources() -> list[SourceIngest]:
    """Every source fresh and clean."""
    base = {
        SLEEPER_LEAGUE: SourceIngest(SLEEPER_LEAGUE, as_of=hours_ago(0.1), parsed=1),
        SLEEPER_ROSTERS: SourceIngest(SLEEPER_ROSTERS, as_of=hours_ago(0.1), parsed=2),
        SLEEPER_PLAYERS: SourceIngest(SLEEPER_PLAYERS, as_of=hours_ago(3), parsed=8),
        SLEEPER_INJURIES: SourceIngest(SLEEPER_INJURIES, as_of=hours_ago(30), parsed=1),
        NFL_INJURY_REPORT: SourceIngest(NFL_INJURY_REPORT, as_of=hours_ago(20), parsed=40),
        ESPN: SourceIngest(ESPN, as_of=hours_ago(2), parsed=30),
    }
    return list(base.values())


def gate(
    sources: list[SourceIngest] | None = None,
    roster: RosterContext | None = None,
    policy: GatePolicy = DEFAULT_POLICY,
) -> HealthReport:
    return run_gate(
        LEAGUE_ID,
        now=NOW,
        sources=healthy_sources() if sources is None else sources,
        roster=make_context() if roster is None else roster,
        policy=policy,
    )


def with_source(replacement: SourceIngest) -> list[SourceIngest]:
    return [replacement if s.name == replacement.name else s for s in healthy_sources()]


# -- the baseline ------------------------------------------------------------------------------


def test_a_clean_ingest_is_healthy_everywhere() -> None:
    report = gate()
    assert report.status is Status.HEALTHY
    assert all(h.status is Status.HEALTHY and h.reason == "ok" for h in report.sources)
    assert (report.blocked, report.news_available) == (False, True)
    assert report.fallbacks == () and report.degraded_flags == []
    assert (report.league_id, report.checked_at) == (LEAGUE_ID, NOW)


def test_empty_starting_slots_and_defenses_without_full_names_are_fine() -> None:
    roster = make_roster(starters=["1", "2", "3", "0", "CLE"])  # Sleeper marks an empty slot "0"
    assert gate(roster=make_context(rosters=[roster, make_roster(2)])).status is Status.HEALTHY


# -- freshness ---------------------------------------------------------------------------------


def test_a_stale_feed_is_degraded_and_says_how_old() -> None:
    report = gate(with_source(SourceIngest(ESPN, as_of=hours_ago(72), parsed=30)))
    health = report.health(ESPN)
    assert health.status is Status.DEGRADED
    assert "3.0d old" in health.reason and "max 2.0d" in health.reason
    assert report.usable_sources.count(ESPN) == 1  # degraded is still usable
    assert report.fallbacks == () and not report.blocked


def test_a_long_dead_feed_is_failed() -> None:
    report = gate(with_source(SourceIngest(ESPN, as_of=NOW - timedelta(days=10), parsed=30)))
    assert report.health(ESPN).status is Status.FAILED
    assert "10.0d old" in report.health(ESPN).reason
    assert ESPN not in report.usable_sources


def test_each_source_has_its_own_max_age() -> None:
    day_old = NOW - timedelta(hours=26)
    report = gate(
        [
            SourceIngest(SLEEPER_LEAGUE, as_of=hours_ago(0.1), parsed=1),
            SourceIngest(SLEEPER_ROSTERS, as_of=hours_ago(3), parsed=2),  # rosters: 1h
            SourceIngest(SLEEPER_PLAYERS, as_of=day_old, parsed=8),  # players: 36h
            SourceIngest(ESPN, as_of=day_old, parsed=5),  # feeds: 2d
        ]
    )
    assert report.health(SLEEPER_ROSTERS).status is Status.DEGRADED
    assert report.health(SLEEPER_PLAYERS).status is Status.HEALTHY
    assert report.health(ESPN).status is Status.HEALTHY


def test_stale_rosters_can_be_tightened_or_loosened_by_policy() -> None:
    old = SourceIngest(SLEEPER_ROSTERS, as_of=hours_ago(3), parsed=2)
    assert gate(with_source(old)).health(SLEEPER_ROSTERS).status is Status.DEGRADED
    loose = GatePolicy(
        freshness={
            **DEFAULT_POLICY.freshness,
            SLEEPER_ROSTERS: Freshness(timedelta(days=1), timedelta(days=2)),
        }
    )
    assert gate(with_source(old), policy=loose).health(SLEEPER_ROSTERS).status is Status.HEALTHY


def test_a_source_that_cannot_be_dated_is_degraded_not_assumed_fresh() -> None:
    report = gate(with_source(SourceIngest(ESPN, as_of=None, parsed=0)))
    assert report.health(ESPN).status is Status.DEGRADED
    assert "no date to judge freshness by" in report.health(ESPN).reason


def test_the_sleeper_injury_view_has_no_age_to_check() -> None:
    old = SourceIngest(SLEEPER_INJURIES, as_of=NOW - timedelta(days=60), parsed=1)
    assert gate(with_source(old)).health(SLEEPER_INJURIES).status is Status.HEALTHY


def test_a_timestamp_in_the_future_is_not_stale() -> None:
    ahead = SourceIngest(ESPN, as_of=NOW + timedelta(hours=1), parsed=3)
    assert gate(with_source(ahead)).health(ESPN).status is Status.HEALTHY


def test_naive_timestamps_are_refused() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        SourceIngest(ESPN, as_of=datetime(2026, 9, 21, 12, 0))
    with pytest.raises(ValueError, match="timezone-aware"):
        run_gate(LEAGUE_ID, now=datetime(2026, 9, 21), sources=healthy_sources())


# -- schema ------------------------------------------------------------------------------------


def corrupt_players(bad: int) -> list[Any]:
    """The recorded players file with ``bad`` entries damaged in different ways."""
    records = list(load_fixture("players__nfl").values())
    for i in range(bad):
        match i % 3:
            case 0:
                records[i] = {**records[i], "position": {"not": "a string"}}
            case 1:
                records[i] = {k: v for k, v in records[i].items() if k != "player_id"}
            case _:
                records[i] = None
    return records


def test_parse_leniently_keeps_the_good_records_and_counts_the_bad() -> None:
    outcome = parse_leniently(Player, corrupt_players(3))
    assert outcome.failures == 3
    assert len(outcome.items) == 66
    assert outcome.sample_error is not None and "position" in outcome.sample_error


def test_a_clean_parse_reports_no_failures() -> None:
    outcome = parse_leniently(Player, load_fixture("players__nfl").values())
    assert (outcome.failures, outcome.sample_error, len(outcome.items)) == (0, None, 69)


def ingest_of(outcome_records: list[Any]) -> SourceIngest:
    outcome = parse_leniently(Player, outcome_records)
    return SourceIngest(
        SLEEPER_PLAYERS,
        as_of=hours_ago(1),
        parsed=len(outcome.items),
        parse_failures=outcome.failures,
        sample_error=outcome.sample_error,
    )


def test_a_few_rejected_records_degrade_the_source() -> None:
    report = gate(with_source(ingest_of(corrupt_players(3))))  # 3 of 69: 4.3%
    health = report.health(SLEEPER_PLAYERS)
    assert health.status is Status.DEGRADED
    assert "3 of 69 records failed schema validation (4.3%)" in health.reason
    assert "e.g. position" in health.reason
    assert not report.blocked


def test_many_rejected_records_fail_the_source_and_block_the_league() -> None:
    report = gate(with_source(ingest_of(corrupt_players(21))))  # 21 of 69: 30%
    assert report.health(SLEEPER_PLAYERS).status is Status.FAILED
    assert report.blocked
    assert "skip this league's run" in report.fallbacks[0].action


def test_a_response_where_nothing_parses_is_failed() -> None:
    src = SourceIngest(SLEEPER_PLAYERS, as_of=hours_ago(1), parsed=0, parse_failures=1)
    assert gate(with_source(src)).health(SLEEPER_PLAYERS).status is Status.FAILED


# -- sanity: roster size -----------------------------------------------------------------------


def test_missing_rosters_are_degraded() -> None:
    report = gate(roster=make_context(rosters=[make_roster(1)]))  # league says 2 teams
    assert report.health(SLEEPER_ROSTERS).status is Status.DEGRADED
    assert "2 teams but 1 rosters came back" in report.health(SLEEPER_ROSTERS).reason


def test_a_roster_that_is_not_in_the_league_is_failed() -> None:
    report = gate(roster=make_context(rosters=[make_roster(2), make_roster(3)]))
    assert report.health(SLEEPER_ROSTERS).status is Status.FAILED
    assert "roster 1 is not among the rosters" in report.health(SLEEPER_ROSTERS).reason
    assert report.blocked


def test_a_roster_from_another_league_is_failed() -> None:
    stray = make_roster(2, league_id="OTHER")
    report = gate(roster=make_context(rosters=[make_roster(1), stray]))
    assert report.health(SLEEPER_ROSTERS).status is Status.FAILED
    assert "different league" in report.health(SLEEPER_ROSTERS).reason


def test_more_players_than_the_league_allows_is_degraded() -> None:
    extra = make_roster(1, players=[*make_roster().players, "8", "9"])  # capacity is 7 + 1 IR
    report = gate(roster=make_context(rosters=[extra, make_roster(2)]))
    assert report.health(SLEEPER_ROSTERS).status is Status.DEGRADED
    assert "holds 10 players but the league allows 8" in report.health(SLEEPER_ROSTERS).reason


def test_a_duplicated_player_id_is_degraded() -> None:
    doubled = make_roster(1, players=["1", "1", "2", "3", "4", "CLE", "5", "6"])
    report = gate(roster=make_context(rosters=[doubled, make_roster(2)]))
    assert "lists 1 player id(s) twice" in report.health(SLEEPER_ROSTERS).reason


def test_starters_that_do_not_fill_the_leagues_slots_are_failed() -> None:
    short = make_roster(1, starters=["1", "2", "3", "4"])  # the league has 5 starting slots
    report = gate(roster=make_context(rosters=[short, make_roster(2)]))
    health = report.health(SLEEPER_ROSTERS)
    assert health.status is Status.FAILED
    assert "4 starter entries but the league has 5 starting slots" in health.reason


# -- sanity: starters --------------------------------------------------------------------------


def starters_report(players: dict[str, Player]) -> HealthReport:
    return gate(roster=make_context(players=players))


def test_a_starter_missing_from_the_players_file_is_degraded() -> None:
    players = make_players()
    del players["2"]
    health = starters_report(players).health(SLEEPER_PLAYERS)
    assert health.status is Status.DEGRADED
    assert "1 of 5 starters unusable" in health.reason
    assert "RB slot: player 2 is not in Sleeper's player list" in health.reason


@pytest.mark.parametrize(
    ("broken", "missing"),
    [
        (player("3", "Puka Nacua", None, "LAR"), "position"),
        (player("3", "Puka Nacua", "WR", None), "team"),
        (player("3", None, "WR", "LAR"), "name"),
        (player("3", None, None, None), "name, position, team"),
    ],
)
def test_a_starter_missing_a_required_field_is_named(broken: Player, missing: str) -> None:
    players = make_players() | {"3": broken}
    health = starters_report(players).health(SLEEPER_PLAYERS)
    assert health.status is Status.DEGRADED
    assert f"WR slot: {broken.display_name} is missing {missing}" in health.reason


def test_a_released_starter_with_no_team_is_flagged() -> None:
    players = make_players() | {"4": player("4", "Travis Kelce", "TE", None)}
    assert "Travis Kelce is missing team" in starters_report(players).health(SLEEPER_PLAYERS).reason


def test_a_bench_player_missing_fields_does_not_matter() -> None:
    players = make_players() | {"5": player("5", "Bench Guy", None, None)}
    assert starters_report(players).status is Status.HEALTHY


def test_a_stale_players_file_that_misses_most_starters_is_failed_and_blocks() -> None:
    players = {"1": make_players()["1"], "CLE": make_players()["CLE"]}  # 3 of 5 starters unknown
    report = starters_report(players)
    assert report.health(SLEEPER_PLAYERS).status is Status.FAILED
    assert report.blocked


def test_long_lists_of_problems_are_cut_short() -> None:
    reason = starters_report({}).health(SLEEPER_PLAYERS).reason
    assert "5 of 5 starters unusable" in reason and "+2 more" in reason


# -- failed sources and their fallbacks --------------------------------------------------------


def test_a_dead_news_feed_falls_back_to_injury_statuses_and_does_not_block() -> None:
    report = gate(with_source(SourceIngest(ESPN, error="HTTP 503 (gave up after 4 attempts)")))
    health = report.health(ESPN)
    assert health.status is Status.FAILED and "HTTP 503" in health.reason
    (fallback,) = report.fallbacks
    assert fallback.source == ESPN and not fallback.blocking
    assert fallback.substitutes == (SLEEPER_INJURIES, NFL_INJURY_REPORT)
    assert "injury statuses only" in fallback.action
    assert not report.blocked and report.news_available
    assert report.degraded_flags == [f"source_failed:{ESPN}"]


def test_a_substitute_that_is_itself_down_is_not_offered() -> None:
    sources = [
        SourceIngest(NFL_INJURY_REPORT, error="nflverse has no injuries_2026.csv yet"),
        SourceIngest(ESPN, error="timeout"),
        *[s for s in healthy_sources() if s.name not in (NFL_INJURY_REPORT, ESPN)],
    ]
    fallbacks = {fb.source: fb for fb in gate(sources).fallbacks}
    assert fallbacks[ESPN].substitutes == (SLEEPER_INJURIES,)
    assert fallbacks[NFL_INJURY_REPORT].substitutes == (SLEEPER_INJURIES,)


def test_with_every_news_source_down_agents_are_told_there_is_no_news() -> None:
    sources = [
        s
        if not s.name.startswith(("rss:", "nfl-", "sleeper-"))
        else SourceIngest(s.name, error="x")
        for s in healthy_sources()
    ]
    report = gate(sources)
    assert not report.news_available and not report.blocked
    assert "news_unavailable" in report.degraded_flags
    assert all(fb.substitutes == () for fb in report.fallbacks)


@pytest.mark.parametrize("name", [SLEEPER_LEAGUE, SLEEPER_ROSTERS, SLEEPER_PLAYERS])
def test_a_failed_sleeper_source_blocks_the_league(name: str) -> None:
    sources = [
        SourceIngest(name, error="HTTP 500") if s.name == name else s for s in healthy_sources()
    ]
    report = run_gate(LEAGUE_ID, now=NOW, sources=sources, roster=None)
    assert report.health(name).status is Status.FAILED
    assert report.blocked and report.fallbacks[0].blocking
    assert report.health(name).reason == "fetch failed: HTTP 500"
    assert report.status is Status.FAILED


def test_a_required_source_that_was_never_ingested_fails_closed() -> None:
    sources = [s for s in healthy_sources() if s.name != SLEEPER_PLAYERS]
    report = gate(sources)
    assert report.health(SLEEPER_PLAYERS).reason == "was not ingested"
    assert report.blocked


def test_roster_data_that_was_not_handed_over_fails_closed() -> None:
    report = run_gate(LEAGUE_ID, now=NOW, sources=healthy_sources(), roster=None)
    assert report.health(SLEEPER_ROSTERS).status is Status.FAILED
    assert "not given to the gate" in report.health(SLEEPER_ROSTERS).reason


def test_a_source_with_no_declared_fallback_is_ignored_not_blocking() -> None:
    report = gate([*healthy_sources(), SourceIngest("projections:consensus", error="boom")])
    (fallback,) = report.fallbacks
    assert "no fallback declared" in fallback.action and not fallback.blocking
    assert not report.blocked


def test_the_same_source_twice_is_a_bug_not_a_guess() -> None:
    with pytest.raises(ValueError, match="more than once"):
        gate([*healthy_sources(), SourceIngest(ESPN, as_of=NOW)])


def test_reasons_accumulate_and_the_worst_status_wins() -> None:
    src = SourceIngest(
        SLEEPER_PLAYERS,
        as_of=NOW - timedelta(days=10),
        parsed=68,
        parse_failures=1,
        sample_error="position: bad",
    )
    health = gate(with_source(src)).health(SLEEPER_PLAYERS)
    assert health.status is Status.FAILED
    assert len(health.reasons) == 2 and "schema" in health.reasons[0] and "old" in health.reasons[1]


def test_the_flags_name_every_unhealthy_source_for_the_run_record() -> None:
    sources = [
        SourceIngest(SLEEPER_PLAYERS, as_of=hours_ago(60), parsed=8),  # stale: degraded
        SourceIngest(ESPN, error="timeout"),  # failed
        *[s for s in healthy_sources() if s.name not in (SLEEPER_PLAYERS, ESPN)],
    ]
    assert gate(sources).degraded_flags == [
        f"source_degraded:{SLEEPER_PLAYERS}",
        f"source_failed:{ESPN}",
    ]


def test_each_league_gets_its_own_report_over_shared_news() -> None:
    other = make_league(league_id="L2")
    stray = make_context(league=other)  # rosters still say L1
    good = run_gate("L1", now=NOW, sources=healthy_sources(), roster=make_context())
    bad = run_gate("L2", now=NOW, sources=healthy_sources(), roster=stray)
    assert (good.league_id, good.status) == ("L1", Status.HEALTHY)
    assert (bad.league_id, bad.status) == ("L2", Status.FAILED)
    assert good.health(ESPN) == bad.health(ESPN)


# -- from the news pipeline --------------------------------------------------------------------


def raw_item(source: str, hours: float) -> RawNewsItem:
    return RawNewsItem(
        source=source,
        url=f"https://x.test/{source}/{hours}",
        published_at=hours_ago(hours),
        headline="h",
        fetched_at=NOW,
    )


def test_news_ingests_dates_a_source_by_its_newest_item_matched_or_not() -> None:
    from ffa.data.news import NewsItem

    matched = NewsItem(
        player_id="1", source=ESPN, url="u", published_at=hours_ago(30), headline="h",
        summary="", fetched_at=NOW, confidence=0.9, match="exact",
    )  # fmt: skip
    report = NewsReport(
        items=[matched],
        unmatched=[Unmatched(raw_item(ESPN, 5), "no player mentioned")],
        sources_ok=[ESPN, "rss:Quiet"],
        sources_failed={"rss:Down": "HTTP 503"},
    )
    by_name = {s.name: s for s in news_ingests(report)}
    assert by_name[ESPN].as_of == hours_ago(5) and by_name[ESPN].parsed == 2
    assert by_name["rss:Quiet"].as_of is None
    assert by_name["rss:Down"].error == "HTTP 503"


def test_a_feed_with_no_items_is_degraded_because_it_cannot_be_dated() -> None:
    report = NewsReport(sources_ok=[ESPN], sources_failed={})
    news = news_ingests(report)
    rest = [s for s in healthy_sources() if s.name != ESPN]
    assert gate([*rest, *news]).health(ESPN).status is Status.DEGRADED


def test_a_stale_feed_from_the_news_pipeline_is_caught() -> None:
    report = NewsReport(unmatched=[Unmatched(raw_item(ESPN, 100), "x")], sources_ok=[ESPN])
    rest = [s for s in healthy_sources() if s.name != ESPN]
    assert gate([*rest, *news_ingests(report)]).health(ESPN).status is Status.DEGRADED


def test_a_feed_that_is_down_end_to_end(
    news_server: NewsServer, news_http_factory: Callable[..., HttpClient]
) -> None:
    """A real HTTP 503 through the real adapters becomes a failed source with a fallback."""
    news_server.fail(ESPN_FEED, 503)
    config = NewsConfig(
        sources=SourceToggles(sleeper_injuries=True, nflverse_injuries=False),
        feeds=[FeedConfig(name="ESPN NFL", url=ESPN_FEED)],
    )
    players = make_players() | {
        "7": player("7", "Injured Ivan", "WR", "KC").model_copy(
            update={"injury_status": "Out", "news_updated": int(hours_ago(2).timestamp() * 1000)}
        )
    }
    news = NewsService(config, news_http_factory()).collect(players, season=2026, now=NOW)

    sources = [
        s for s in healthy_sources() if not s.name.startswith(("rss:", "nfl-", "sleeper-"))
    ] + news_ingests(news)
    report = gate(sources)

    assert report.health(ESPN).status is Status.FAILED
    assert "503" in report.health(ESPN).reason
    assert report.health(SLEEPER_INJURIES).status is Status.HEALTHY
    (fallback,) = report.fallbacks
    assert fallback.substitutes == (SLEEPER_INJURIES,)
    assert report.news_available and not report.blocked
