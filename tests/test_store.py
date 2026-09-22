"""StateStore against real SQLite files. No network, no mocks."""

import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from conftest import LEAGUE_ID, load_fixture
from ffa.config import Settings
from ffa.sleeper.models import League, Roster
from ffa.store import StateStore, StoreError

OTHER_LEAGUE_ID = "555000111"


class Clock:
    """A controllable ``now`` for the store."""

    def __init__(self) -> None:
        self.current = datetime(2026, 9, 21, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.current

    def advance(self, **delta: float) -> None:
        self.current += timedelta(**delta)


@pytest.fixture
def now() -> Clock:
    return Clock()


@pytest.fixture
def store(tmp_path: Path, now: Clock) -> Iterator[StateStore]:
    with StateStore(tmp_path / "state" / "ffa.sqlite", now=now) as opened:
        yield opened


@pytest.fixture
def league() -> League:
    return League.model_validate(load_fixture(f"league__{LEAGUE_ID}"))


@pytest.fixture
def rosters() -> list[Roster]:
    return [Roster.model_validate(r) for r in load_fixture(f"league__{LEAGUE_ID}__rosters")]


def other_league(league: League) -> League:
    return league.model_copy(update={"league_id": OTHER_LEAGUE_ID, "name": "Second League"})


def in_league(rosters: list[Roster], league_id: str) -> list[Roster]:
    return [r.model_copy(update={"league_id": league_id}) for r in rosters]


def scalar(store: StateStore, sql: str, *args: object) -> object:
    return store.connection.execute(sql, args).fetchone()[0]


# -- structure -----------------------------------------------------------------------


def test_every_table_is_keyed_by_a_non_null_league_id(store: StateStore) -> None:
    """CLAUDE.md rule 5, enforced on the schema itself so a new table cannot skip it."""
    names = [
        r["name"]
        for r in store.connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        )
        if r["name"] != "schema_migrations"
    ]
    assert {"leagues", "roster_snapshots", "alerts_sent", "recommendations", "runs"} <= set(names)
    for table in names:
        info = {r["name"]: r for r in store.connection.execute(f"PRAGMA table_info({table})")}
        assert "league_id" in info, f"{table} has no league_id"
        assert info["league_id"]["notnull"] or info["league_id"]["pk"], (
            f"{table}.league_id is nullable"
        )


def test_foreign_keys_are_enforced_and_wal_is_on(store: StateStore) -> None:
    assert scalar(store, "PRAGMA foreign_keys") == 1
    assert scalar(store, "PRAGMA journal_mode") == "wal"


def test_state_survives_reopening_and_migrations_run_once(tmp_path: Path, league: League) -> None:
    path = tmp_path / "ffa.sqlite"
    with StateStore(path) as first:
        first.upsert_league(league)
        first.mark_sent(LEAGUE_ID, "k", "email")
        applied = scalar(first, "SELECT COUNT(*) FROM schema_migrations")
    with StateStore(path) as second:
        assert second.get_league(LEAGUE_ID) == league
        assert second.already_sent(LEAGUE_ID, "k", "email")
        # Reopening re-runs the migration check but must not re-apply anything already recorded.
        assert scalar(second, "SELECT COUNT(*) FROM schema_migrations") == applied


def test_from_settings_puts_the_database_in_data_dir(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path / "share")  # type: ignore[call-arg]
    with StateStore.from_settings(settings) as opened:
        opened.mark_sent("L", "k", "email")
    assert settings.state_db_path == tmp_path / "share" / "ffa.sqlite"
    assert settings.state_db_path.exists()


def test_a_failed_open_does_not_leak_the_connection(tmp_path: Path) -> None:
    from ffa.store import Migration, MigrationError

    with pytest.raises(MigrationError):
        StateStore(tmp_path / "x.sqlite", migrations=[Migration(1, "bad", "SELECT * FROM nope;")])


# -- leagues -------------------------------------------------------------------------


def test_league_roundtrips_with_scoring_and_roster_positions(
    store: StateStore, league: League
) -> None:
    store.upsert_league(league)
    loaded = store.get_league(LEAGUE_ID)
    assert loaded == league
    assert loaded is not None
    assert loaded.scoring_settings["pass_int"] == -2.0
    assert loaded.starter_slots == league.starter_slots


def test_upserting_again_updates_fields_but_keeps_first_seen(
    store: StateStore, now: Clock, league: League
) -> None:
    store.upsert_league(league)
    first_seen = scalar(store, "SELECT first_seen_at FROM leagues")
    now.advance(days=1)
    store.upsert_league(league.model_copy(update={"status": "in_season", "name": "Renamed"}))
    row = store.connection.execute("SELECT * FROM leagues").fetchone()
    assert (row["status"], row["name"]) == ("in_season", "Renamed")
    assert row["first_seen_at"] == first_seen
    assert row["updated_at"] > first_seen
    assert scalar(store, "SELECT COUNT(*) FROM leagues") == 1


def test_unknown_league_is_none_and_ids_are_listed_sorted(
    store: StateStore, league: League
) -> None:
    assert store.get_league("nope") is None
    store.upsert_league(other_league(league))
    store.upsert_league(league)
    assert store.list_league_ids() == sorted([LEAGUE_ID, OTHER_LEAGUE_ID])


# -- roster snapshots ------------------------------------------------------------------


def test_snapshots_store_every_roster_and_read_back_identically(
    store: StateStore, now: Clock, league: League, rosters: list[Roster]
) -> None:
    store.upsert_league(league)
    assert store.save_roster_snapshots(LEAGUE_ID, rosters, season="2018", week=1) == len(rosters)
    latest = store.latest_roster_snapshots(LEAGUE_ID)
    assert [s.roster for s in latest] == sorted(rosters, key=lambda r: r.roster_id)
    assert {(s.season, s.week, s.captured_at) for s in latest} == {("2018", 1, now.current)}


def test_history_is_newest_first_and_latest_tracks_changes(
    store: StateStore, now: Clock, league: League, rosters: list[Roster]
) -> None:
    store.upsert_league(league)
    original = rosters[0]
    store.save_roster_snapshots(LEAGUE_ID, [original], week=1)
    now.advance(days=1)
    moved = original.model_copy(update={"starters": list(reversed(original.starters))})
    store.save_roster_snapshots(LEAGUE_ID, [moved], week=2)

    history = store.roster_history(LEAGUE_ID, original.roster_id)
    assert [s.week for s in history] == [2, 1]
    assert history[0].roster.starters == moved.starters
    latest = store.latest_roster_snapshot(LEAGUE_ID, original.roster_id)
    assert latest is not None and latest.roster == moved
    assert len(store.roster_history(LEAGUE_ID, original.roster_id, limit=1)) == 1


def test_latest_snapshot_of_an_unsnapshotted_roster_is_none(
    store: StateStore, league: League
) -> None:
    store.upsert_league(league)
    assert store.latest_roster_snapshot(LEAGUE_ID, 99) is None
    assert store.latest_roster_snapshots(LEAGUE_ID) == []


def test_snapshots_for_a_league_that_was_never_stored_are_rejected(
    store: StateStore, rosters: list[Roster]
) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        store.save_roster_snapshots(LEAGUE_ID, rosters)
    assert scalar(store, "SELECT COUNT(*) FROM roster_snapshots") == 0


def test_rosters_from_another_league_are_refused(
    store: StateStore, league: League, rosters: list[Roster]
) -> None:
    store.upsert_league(league)
    store.upsert_league(other_league(league))
    with pytest.raises(ValueError, match="belongs to league"):
        store.save_roster_snapshots(OTHER_LEAGUE_ID, rosters)  # these are LEAGUE_ID's rosters
    assert scalar(store, "SELECT COUNT(*) FROM roster_snapshots") == 0


# -- projection variance (ffa.sim.variance) --------------------------------------------------


def test_distribution_params_roundtrip_and_track_the_latest_per_bucket(
    store: StateStore, now: Clock, league: League
) -> None:
    store.upsert_league(league)
    payload_v1 = {"family": "empirical", "mean_residual": 0.0, "std": 4.2, "quantiles": [1.0]}
    store.save_distribution_params(
        LEAGUE_ID,
        position="WR",
        tier="WR1",
        role=None,
        season="2026",
        week_start=1,
        week_end=6,
        sample_size=72,
        payload=payload_v1,
    )
    now.advance(days=7)
    payload_v2 = {"family": "empirical", "mean_residual": 0.1, "std": 4.5, "quantiles": [1.1]}
    store.save_distribution_params(
        LEAGUE_ID,
        position="WR",
        tier="WR1",
        role=None,
        season="2026",
        week_start=2,
        week_end=7,
        sample_size=84,
        payload=payload_v2,
    )

    latest = store.latest_distribution_params(LEAGUE_ID)
    assert len(latest) == 1  # same bucket recomputed: only the newest row shows
    bucket = latest[0]
    assert bucket.position == "WR" and bucket.tier == "WR1" and bucket.role is None
    assert bucket.sample_size == 84
    assert bucket.payload == payload_v2
    assert bucket.computed_at == now.current


def test_distribution_params_are_kept_separate_per_bucket_and_filterable_by_position(
    store: StateStore, league: League
) -> None:
    store.upsert_league(league)
    for position, tier, role in [
        ("WR", "WR1", None),
        ("RB", "RB1", "receiving"),
        ("RB", "RB1", "early_down"),
    ]:
        store.save_distribution_params(
            LEAGUE_ID,
            position=position,
            tier=tier,
            role=role,
            season="2026",
            week_start=1,
            week_end=6,
            sample_size=25,
            payload={"family": "empirical", "mean_residual": 0.0, "std": 1.0, "quantiles": []},
        )
    assert {(b.position, b.tier, b.role) for b in store.latest_distribution_params(LEAGUE_ID)} == {
        ("WR", "WR1", None),
        ("RB", "RB1", "receiving"),
        ("RB", "RB1", "early_down"),
    }
    rb_only = store.latest_distribution_params(LEAGUE_ID, position="RB")
    assert {b.tier for b in rb_only} == {"RB1"}
    assert len(rb_only) == 2


def test_distribution_params_history_is_kept_not_overwritten(
    store: StateStore, league: League
) -> None:
    store.upsert_league(league)
    for _ in range(3):
        store.save_distribution_params(
            LEAGUE_ID,
            position="WR",
            tier="WR1",
            role=None,
            season="2026",
            week_start=1,
            week_end=6,
            sample_size=25,
            payload={"family": "empirical", "mean_residual": 0.0, "std": 1.0, "quantiles": []},
        )
    assert scalar(store, "SELECT COUNT(*) FROM projection_variance") == 3
    assert len(store.latest_distribution_params(LEAGUE_ID)) == 1


def test_a_negative_sample_size_is_rejected(store: StateStore, league: League) -> None:
    store.upsert_league(league)
    with pytest.raises(ValueError, match="sample_size"):
        store.save_distribution_params(
            LEAGUE_ID,
            position="WR",
            tier="WR1",
            role=None,
            season="2026",
            week_start=1,
            week_end=6,
            sample_size=-1,
            payload={},
        )


def test_no_distribution_params_yet_is_an_empty_list(store: StateStore, league: League) -> None:
    store.upsert_league(league)
    assert store.latest_distribution_params(LEAGUE_ID) == []


# -- alerts --------------------------------------------------------------------------------


def test_already_sent_flips_once_the_alert_is_marked(store: StateStore) -> None:
    assert not store.already_sent(LEAGUE_ID, "injury:4035:out:w3")
    assert store.mark_sent(LEAGUE_ID, "injury:4035:out:w3", "email") is True
    assert store.already_sent(LEAGUE_ID, "injury:4035:out:w3")


def test_marking_twice_reports_the_duplicate(store: StateStore) -> None:
    assert store.mark_sent(LEAGUE_ID, "k", "email") is True
    assert store.mark_sent(LEAGUE_ID, "k", "email") is False
    assert scalar(store, "SELECT COUNT(*) FROM alerts_sent") == 1


def test_dedupe_is_per_channel_and_none_means_any_channel(store: StateStore) -> None:
    store.mark_sent(LEAGUE_ID, "k", "email")
    assert store.already_sent(LEAGUE_ID, "k", "email")
    assert not store.already_sent(LEAGUE_ID, "k", "push")
    assert store.already_sent(LEAGUE_ID, "k")
    assert store.mark_sent(LEAGUE_ID, "k", "push") is True  # a different channel is a new send


def test_dedupe_is_per_league(store: StateStore) -> None:
    store.mark_sent(LEAGUE_ID, "waiver:9999", "email")
    assert not store.already_sent(OTHER_LEAGUE_ID, "waiver:9999")
    assert store.mark_sent(OTHER_LEAGUE_ID, "waiver:9999", "email") is True


def test_the_send_time_is_recorded(store: StateStore, now: Clock) -> None:
    store.mark_sent(LEAGUE_ID, "k", "email")
    assert (
        datetime.fromisoformat(str(scalar(store, "SELECT sent_at FROM alerts_sent"))) == now.current
    )


def test_unmark_lets_a_failed_send_be_retried(store: StateStore) -> None:
    assert store.mark_sent(LEAGUE_ID, "k", "email")
    assert store.unmark_sent(LEAGUE_ID, "k", "email") is True
    assert not store.already_sent(LEAGUE_ID, "k")
    assert store.unmark_sent(LEAGUE_ID, "k", "email") is False
    assert store.mark_sent(LEAGUE_ID, "k", "email") is True


def test_keys_with_awkward_characters_work(store: StateStore) -> None:
    key = "note: 'Amon-Ra St. Brown' -- \"questionable\"; DROP TABLE alerts_sent;--é✓"
    store.mark_sent(LEAGUE_ID, key, "email")
    assert store.already_sent(LEAGUE_ID, key, "email")
    assert scalar(store, "SELECT COUNT(*) FROM alerts_sent") == 1


# -- runs ----------------------------------------------------------------------------------


def test_a_new_run_is_open_with_zero_usage(store: StateStore, now: Clock) -> None:
    run_id = store.start_run(LEAGUE_ID, "daily")
    run = store.get_run(run_id)
    assert run is not None
    assert (run.league_id, run.job_type, run.status) == (LEAGUE_ID, "daily", "running")
    assert run.started == now.current and run.finished is None
    assert (run.tokens, run.cost_usd, run.degraded_flags) == (0, 0.0, ())


def test_runs_can_be_logged_for_a_league_that_never_synced(store: StateStore) -> None:
    # so a first-ever failure (Sleeper down) is still recorded
    run_id = store.start_run("never-synced", "daily")
    store.finish_run(run_id, status="failed")
    assert store.get_run(run_id) is not None
    assert store.get_league("never-synced") is None


def test_usage_accumulates_across_calls(store: StateStore) -> None:
    run_id = store.start_run(LEAGUE_ID, "daily")
    store.record_usage(run_id, tokens=1200, cost_usd=0.012)
    store.record_usage(run_id, tokens=800, cost_usd=0.008)
    run = store.get_run(run_id)
    assert run is not None and run.tokens == 2000
    assert run.cost_usd == pytest.approx(0.02)


def test_usage_cannot_be_negative_or_added_to_a_finished_run(store: StateStore) -> None:
    run_id = store.start_run(LEAGUE_ID, "daily")
    with pytest.raises(ValueError, match="negative"):
        store.record_usage(run_id, tokens=-1)
    store.finish_run(run_id)
    with pytest.raises(StoreError, match="already finished"):
        store.record_usage(run_id, tokens=1)
    with pytest.raises(StoreError, match="unknown"):
        store.record_usage("no-such-run", tokens=1)


def test_finishing_without_flags_is_success(store: StateStore, now: Clock) -> None:
    run_id = store.start_run(LEAGUE_ID, "daily")
    now.advance(seconds=90)
    store.finish_run(run_id)
    run = store.get_run(run_id)
    assert run is not None and run.status == "success"
    assert run.finished == now.current and run.degraded_flags == ()


def test_flags_make_a_run_degraded_and_are_deduplicated_in_order(store: StateStore) -> None:
    run_id = store.start_run(LEAGUE_ID, "daily")
    store.finish_run(
        run_id, degraded_flags=["news_unavailable", "projections_stale", "news_unavailable"]
    )
    run = store.get_run(run_id)
    assert run is not None and run.status == "degraded"
    assert run.degraded_flags == ("news_unavailable", "projections_stale")


def test_an_explicit_status_wins(store: StateStore) -> None:
    run_id = store.start_run(LEAGUE_ID, "daily")
    store.finish_run(run_id, status="failed", degraded_flags=["sleeper_down"])
    run = store.get_run(run_id)
    assert run is not None and (run.status, run.degraded_flags) == ("failed", ("sleeper_down",))


def test_spend_since_is_zero_with_no_runs(store: StateStore, now: Clock) -> None:
    assert store.spend_since(now.current) == 0.0


def test_spend_since_sums_across_leagues_and_ignores_older_runs(
    store: StateStore, now: Clock
) -> None:
    old_run = store.start_run(LEAGUE_ID, "daily")
    store.record_usage(old_run, cost_usd=1.0)
    store.finish_run(old_run)

    now.advance(hours=1)
    cutoff = now.current
    run_a = store.start_run(LEAGUE_ID, "daily")
    store.record_usage(run_a, cost_usd=0.25)
    run_b = store.start_run(OTHER_LEAGUE_ID, "daily")
    store.record_usage(run_b, cost_usd=0.10)
    store.finish_run(run_b)
    # run_a is left open (still "running") — spend_since counts it anyway.

    assert store.spend_since(cutoff) == pytest.approx(0.35)
    assert store.spend_since(now.current) == pytest.approx(0.35)  # exactly at the cutoff counts
    assert store.spend_since(now.current + timedelta(seconds=1)) == 0.0


def test_a_run_finishes_only_once_and_never_as_running(store: StateStore) -> None:
    run_id = store.start_run(LEAGUE_ID, "daily")
    with pytest.raises(ValueError, match="cannot finish"):
        store.finish_run(run_id, status="running")
    store.finish_run(run_id)
    with pytest.raises(StoreError, match="already finished"):
        store.finish_run(run_id, status="failed")
    with pytest.raises(StoreError, match="unknown"):
        store.finish_run("no-such-run")


def test_recent_runs_are_newest_first_and_filterable(store: StateStore, now: Clock) -> None:
    ids = []
    for job in ("daily", "waivers", "daily"):
        ids.append(store.start_run(LEAGUE_ID, job))
        now.advance(hours=1)
    store.start_run(OTHER_LEAGUE_ID, "daily")

    assert [r.run_id for r in store.recent_runs(LEAGUE_ID)] == ids[::-1]
    assert [r.run_id for r in store.recent_runs(LEAGUE_ID, job_type="daily")] == [ids[2], ids[0]]
    assert len(store.recent_runs(LEAGUE_ID, limit=2)) == 2
    latest = store.latest_run(LEAGUE_ID, "waivers")
    assert latest is not None and latest.run_id == ids[1]
    assert store.latest_run("nobody") is None


def test_run_ids_are_unique_and_unknown_run_is_none(store: StateStore) -> None:
    assert len({store.start_run(LEAGUE_ID, "daily") for _ in range(20)}) == 20
    assert store.get_run("nope") is None


def test_the_database_itself_rejects_a_bad_run_status(store: StateStore) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        store.connection.execute(
            "INSERT INTO runs (run_id, league_id, job_type, started, status)"
            " VALUES ('r', 'L', 'j', 't', 'bogus')"
        )


# -- recommendations ------------------------------------------------------------------------


def test_a_recommendation_roundtrips_payload_sources_and_confidence(
    store: StateStore, now: Clock
) -> None:
    run_id = store.start_run(LEAGUE_ID, "daily")
    payload = {
        "action": "start",
        "player_id": "4035",
        "why": ["cleared to play", "é✓"],
        "n": {"a": 1},
    }
    rec_id = store.save_recommendation(
        league_id=LEAGUE_ID,
        run_id=run_id,
        agent="news",
        payload=payload,
        sources=["sleeper:injury_status", "https://example.test/report"],
        confidence=0.75,
    )
    (rec,) = store.recommendations_for_run(run_id)
    assert rec.recommendation_id == rec_id
    assert (rec.league_id, rec.run_id, rec.agent) == (LEAGUE_ID, run_id, "news")
    assert rec.payload == payload
    assert rec.sources == ("sleeper:injury_status", "https://example.test/report")
    assert rec.confidence == 0.75
    assert rec.created_at == now.current


def test_no_change_recommendation_with_no_confidence_or_sources_is_storable(
    store: StateStore,
) -> None:
    run_id = store.start_run(LEAGUE_ID, "daily")
    store.save_recommendation(
        league_id=LEAGUE_ID,
        run_id=run_id,
        agent="news",
        payload={"summary": "no change from projections"},
        sources=[],
    )
    (rec,) = store.recommendations_for_run(run_id)
    assert rec.sources == () and rec.confidence is None


@pytest.mark.parametrize("confidence", [0.0, 1.0])
def test_confidence_bounds_are_inclusive(store: StateStore, confidence: float) -> None:
    run_id = store.start_run(LEAGUE_ID, "daily")
    store.save_recommendation(
        league_id=LEAGUE_ID, run_id=run_id, agent="a", payload={}, sources=[], confidence=confidence
    )


@pytest.mark.parametrize("confidence", [-0.01, 1.01, 5.0])
def test_out_of_range_confidence_is_rejected(store: StateStore, confidence: float) -> None:
    run_id = store.start_run(LEAGUE_ID, "daily")
    with pytest.raises(ValueError, match="between 0 and 1"):
        store.save_recommendation(
            league_id=LEAGUE_ID,
            run_id=run_id,
            agent="a",
            payload={},
            sources=[],
            confidence=confidence,
        )
    with pytest.raises(sqlite3.IntegrityError):  # and the schema backs it up
        store.connection.execute(
            "INSERT INTO recommendations (league_id, run_id, agent, payload, sources, confidence,"
            " created_at) VALUES (?, ?, 'a', '{}', '[]', ?, 't')",
            (LEAGUE_ID, run_id, confidence),
        )


def test_a_recommendation_needs_a_real_run(store: StateStore) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        store.save_recommendation(
            league_id=LEAGUE_ID, run_id="no-such-run", agent="a", payload={}, sources=[]
        )


def test_a_recommendation_cannot_claim_a_different_league_than_its_run(
    store: StateStore,
) -> None:
    run_id = store.start_run(LEAGUE_ID, "daily")
    with pytest.raises(sqlite3.IntegrityError):
        store.save_recommendation(
            league_id=OTHER_LEAGUE_ID, run_id=run_id, agent="a", payload={}, sources=[]
        )
    assert scalar(store, "SELECT COUNT(*) FROM recommendations") == 0


def test_unserializable_payloads_fail_loudly(store: StateStore) -> None:
    run_id = store.start_run(LEAGUE_ID, "daily")
    with pytest.raises(TypeError):
        store.save_recommendation(
            league_id=LEAGUE_ID, run_id=run_id, agent="a", payload={"x": object()}, sources=[]
        )


def test_latest_recommendations_are_newest_first_and_filterable(store: StateStore) -> None:
    run_id = store.start_run(LEAGUE_ID, "daily")
    for agent, n in (("news", 1), ("lineup", 2), ("news", 3)):
        store.save_recommendation(
            league_id=LEAGUE_ID, run_id=run_id, agent=agent, payload={"n": n}, sources=["s"]
        )
    assert [r.payload["n"] for r in store.latest_recommendations(LEAGUE_ID)] == [3, 2, 1]
    assert [r.payload["n"] for r in store.latest_recommendations(LEAGUE_ID, agent="news")] == [3, 1]
    assert len(store.latest_recommendations(LEAGUE_ID, limit=2)) == 2


# -- leagues never leak into each other ------------------------------------------------------


def test_nothing_written_for_one_league_is_visible_from_another(
    store: StateStore, league: League, rosters: list[Roster]
) -> None:
    store.upsert_league(league)
    store.upsert_league(other_league(league))
    store.save_roster_snapshots(LEAGUE_ID, rosters, week=1)
    store.mark_sent(LEAGUE_ID, "k", "email")
    run_id = store.start_run(LEAGUE_ID, "daily")
    store.save_recommendation(
        league_id=LEAGUE_ID, run_id=run_id, agent="a", payload={}, sources=["s"]
    )

    assert store.latest_roster_snapshots(OTHER_LEAGUE_ID) == []
    assert store.roster_history(OTHER_LEAGUE_ID, rosters[0].roster_id) == []
    assert not store.already_sent(OTHER_LEAGUE_ID, "k")
    assert store.recent_runs(OTHER_LEAGUE_ID) == []
    assert store.latest_recommendations(OTHER_LEAGUE_ID) == []
    assert store.latest_roster_snapshots(LEAGUE_ID) != []
