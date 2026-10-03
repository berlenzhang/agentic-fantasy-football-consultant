"""The SQLite state store: what ffa remembers between runs.

Every table is keyed by ``league_id`` (CLAUDE.md rule 5), and every league-scoped
method takes ``league_id`` explicitly. There is no "current league".

This is durable state, not a cache: it remembers which alerts were already sent and
what each run did, so it lives in ``Settings.data_dir`` and must not be deleted casually.

Errors: :class:`StoreError` for misuse (unknown or already-finished run), ``ValueError``
for bad arguments, and the raw ``sqlite3.IntegrityError`` when a constraint rejects a
write (for example, a roster snapshot for a league that was never stored).

One store belongs to one thread; open another for a second thread or process.
"""

import itertools
import json
import secrets
import sqlite3
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Self

from ffa.config import Settings
from ffa.sleeper.models import League, Roster, Transaction
from ffa.store.migrations import Migration, migrate

RunStatus = Literal["running", "success", "degraded", "failed"]
_FINISHED_STATUSES: frozenset[str] = frozenset({"success", "degraded", "failed"})


class StoreError(Exception):
    """The store was used incorrectly (unknown run, run already finished, ...)."""


@dataclass(frozen=True)
class RosterSnapshot:
    league_id: str
    roster_id: int
    season: str | None
    week: int | None
    captured_at: datetime
    roster: Roster


@dataclass(frozen=True)
class Run:
    run_id: str
    league_id: str
    job_type: str
    started: datetime
    finished: datetime | None
    status: RunStatus
    degraded_flags: tuple[str, ...]
    tokens: int
    cost_usd: float


@dataclass(frozen=True)
class DistributionParams:
    """One bucket's spread estimate from :mod:`ffa.sim.variance` (CLAUDE.md rule 2: a proxy
    for projection error, never a projection itself)."""

    id: int
    league_id: str
    position: str
    tier: str
    role: str | None
    season: str
    week_start: int | None
    week_end: int | None
    sample_size: int
    payload: Any
    computed_at: datetime


@dataclass(frozen=True)
class Recommendation:
    recommendation_id: int
    league_id: str
    run_id: str
    agent: str
    payload: Any
    sources: tuple[str, ...]
    confidence: float | None
    created_at: datetime


@dataclass(frozen=True)
class OutputRejection:
    """One recommendation ``validate/output.py`` refused, and why."""

    rejection_id: int
    league_id: str
    run_id: str
    agent: str
    attempt: int
    payload: Any
    violations: tuple[Any, ...]
    created_at: datetime


@dataclass(frozen=True)
class ManagerTendency:
    """One roster's activity metrics at one moment (see ``sim/tendencies.py``)."""

    league_id: str
    roster_id: int
    owner_id: str | None
    week: int | None
    metrics: dict[str, Any]
    computed_at: datetime


@dataclass(frozen=True)
class WatchAlert:
    """An alert the transaction watch raised, kept until a morning email has listed it."""

    id: int
    league_id: str
    dedupe_key: str
    kind: str
    headline: str
    detail: str
    sources: tuple[str, ...]
    created_at: datetime
    emailed_at: datetime | None


FeedbackVote = Literal["up", "down"]
FeedbackOutcome = Literal["recorded", "duplicate", "unknown_token"]
# Opposite votes on one item this close together are what a link scanner (a mail filter that
# follows every link) looks like, not a person changing their mind: both are set aside.
SCANNER_WINDOW_SECONDS = 120


@dataclass(frozen=True)
class FeedbackResult:
    """One item's feedback: the vote that counts (the latest), or ``suspect`` when the clicks
    look like a link scanner's."""

    token: str
    league_id: str
    run_id: str
    section: str
    headline: str
    vote: FeedbackVote | None  # None when suspect
    clicks: int
    suspect: bool
    last_clicked: datetime


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat(timespec="microseconds")


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


class StateStore:
    """A migrated SQLite database with typed helpers for ffa's state."""

    def __init__(
        self,
        path: str | Path = ":memory:",
        *,
        now: Callable[[], datetime] = _utcnow,
        migrations: Sequence[Migration] | None = None,
    ) -> None:
        on_disk = str(path) != ":memory:"
        if on_disk:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._now = now
        # isolation_level=None: autocommit, so transactions are the explicit ones below.
        self._conn = sqlite3.connect(str(path), isolation_level=None, timeout=5.0)
        self._conn.row_factory = sqlite3.Row
        try:
            self._conn.execute("PRAGMA foreign_keys = ON")  # off by default in SQLite
            if on_disk:
                self._conn.execute("PRAGMA journal_mode = WAL")
            migrate(self._conn, migrations)
        except BaseException:
            self._conn.close()
            raise

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        return cls(settings.state_db_path)

    @property
    def connection(self) -> sqlite3.Connection:
        """The underlying connection, for introspection and tests. Prefer the helpers."""
        return self._conn

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        self._conn.execute("COMMIT")

    # -- leagues ---------------------------------------------------------------

    def upsert_league(self, league: League) -> None:
        """Insert or refresh a league. ``first_seen_at`` is kept from the first insert."""
        stamp = _iso(self._now())
        self._conn.execute(
            "INSERT INTO leagues (league_id, name, season, status, payload, first_seen_at,"
            " updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT (league_id) DO UPDATE SET name = excluded.name,"
            " season = excluded.season, status = excluded.status, payload = excluded.payload,"
            " updated_at = excluded.updated_at",
            (
                league.league_id,
                league.name,
                league.season,
                league.status,
                league.model_dump_json(),
                stamp,
                stamp,
            ),
        )

    def get_league(self, league_id: str) -> League | None:
        row = self._conn.execute(
            "SELECT payload FROM leagues WHERE league_id = ?", (league_id,)
        ).fetchone()
        return None if row is None else League.model_validate_json(row["payload"])

    def list_league_ids(self) -> list[str]:
        return [
            r["league_id"] for r in self._conn.execute("SELECT league_id FROM leagues ORDER BY 1")
        ]

    # -- roster snapshots ------------------------------------------------------

    def save_roster_snapshots(
        self,
        league_id: str,
        rosters: Sequence[Roster],
        *,
        season: str | None = None,
        week: int | None = None,
    ) -> int:
        """Store one snapshot per roster, all with the same capture time. Returns the count.

        The league must already be stored (:meth:`upsert_league`). Every roster must
        belong to ``league_id``; a mismatch is refused so leagues cannot be mixed up.
        """
        for roster in rosters:
            if roster.league_id != league_id:
                raise ValueError(
                    f"roster {roster.roster_id} belongs to league {roster.league_id}, "
                    f"not {league_id}"
                )
        stamp = _iso(self._now())
        with self._transaction():
            for roster in rosters:
                self._conn.execute(
                    "INSERT INTO roster_snapshots (league_id, roster_id, owner_id, season, week,"
                    " captured_at, payload) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        league_id,
                        roster.roster_id,
                        roster.owner_id,
                        season,
                        week,
                        stamp,
                        roster.model_dump_json(),
                    ),
                )
        return len(rosters)

    def latest_roster_snapshot(self, league_id: str, roster_id: int) -> RosterSnapshot | None:
        history = self.roster_history(league_id, roster_id, limit=1)
        return history[0] if history else None

    def latest_roster_snapshots(self, league_id: str) -> list[RosterSnapshot]:
        """The most recent snapshot of every roster in the league, by roster id."""
        rows = self._conn.execute(
            "SELECT * FROM roster_snapshots WHERE snapshot_id IN"
            " (SELECT MAX(snapshot_id) FROM roster_snapshots WHERE league_id = ?"
            "  GROUP BY roster_id) ORDER BY roster_id",
            (league_id,),
        )
        return [_snapshot(row) for row in rows]

    def roster_history(
        self, league_id: str, roster_id: int, *, limit: int = 30
    ) -> list[RosterSnapshot]:
        """Snapshots of one roster, newest first (by save order, not by clock)."""
        rows = self._conn.execute(
            "SELECT * FROM roster_snapshots WHERE league_id = ? AND roster_id = ?"
            " ORDER BY snapshot_id DESC LIMIT ?",
            (league_id, roster_id, limit),
        )
        return [_snapshot(row) for row in rows]

    # -- projection variance (ffa.sim.variance) ---------------------------------------

    def save_distribution_params(
        self,
        league_id: str,
        *,
        position: str,
        tier: str,
        role: str | None,
        season: str,
        week_start: int | None,
        week_end: int | None,
        sample_size: int,
        payload: Any,
    ) -> int:
        """Store one bucket's spread estimate and return its id. Recomputing appends a new
        row rather than overwriting, same as :meth:`save_roster_snapshots`."""
        if sample_size < 0:
            raise ValueError("sample_size cannot be negative")
        cursor = self._conn.execute(
            "INSERT INTO projection_variance (league_id, position, tier, role, season,"
            " week_start, week_end, sample_size, payload, computed_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                league_id,
                position,
                tier,
                role,
                season,
                week_start,
                week_end,
                sample_size,
                _json(payload),
                _iso(self._now()),
            ),
        )
        assert cursor.lastrowid is not None
        return cursor.lastrowid

    def latest_distribution_params(
        self, league_id: str, *, position: str | None = None
    ) -> list[DistributionParams]:
        """The most recent row per (position, tier, role) bucket, newest first."""
        query = (
            "SELECT * FROM projection_variance WHERE league_id = ? AND id IN"
            " (SELECT MAX(id) FROM projection_variance WHERE league_id = ?"
        )
        args: list[Any] = [league_id, league_id]
        if position is not None:
            query += " AND position = ?"
            args.append(position)
        query += " GROUP BY position, tier, role)"
        query += " ORDER BY position, tier, role"
        return [_distribution(row) for row in self._conn.execute(query, args)]

    # -- alerts (deduplication) --------------------------------------------------

    def already_sent(self, league_id: str, dedupe_key: str, channel: str | None = None) -> bool:
        """Has this alert gone out? ``channel=None`` means on any channel.

        Deduplication is entirely by key, so build keys that say when an alert is
        "the same", e.g. ``f"injury:{player_id}:{status}:{week}"``. The same key on
        another league or channel is a different alert.
        """
        if channel is None:
            row = self._conn.execute(
                "SELECT 1 FROM alerts_sent WHERE league_id = ? AND dedupe_key = ?",
                (league_id, dedupe_key),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT 1 FROM alerts_sent WHERE league_id = ? AND dedupe_key = ? AND channel = ?",
                (league_id, dedupe_key, channel),
            ).fetchone()
        return row is not None

    def mark_sent(self, league_id: str, dedupe_key: str, channel: str) -> bool:
        """Record an alert as sent. True if newly recorded, False if it already was.

        The check-and-insert is one atomic statement, so two processes cannot both
        win. To claim before sending, call this first and :meth:`unmark_sent` if the
        send then fails.
        """
        cursor = self._conn.execute(
            "INSERT INTO alerts_sent (league_id, dedupe_key, channel, sent_at)"
            " VALUES (?, ?, ?, ?) ON CONFLICT (league_id, dedupe_key, channel) DO NOTHING",
            (league_id, dedupe_key, channel, _iso(self._now())),
        )
        return cursor.rowcount == 1

    def unmark_sent(self, league_id: str, dedupe_key: str, channel: str) -> bool:
        """Undo :meth:`mark_sent`, e.g. after a failed send. True if a record was removed."""
        cursor = self._conn.execute(
            "DELETE FROM alerts_sent WHERE league_id = ? AND dedupe_key = ? AND channel = ?",
            (league_id, dedupe_key, channel),
        )
        return cursor.rowcount == 1

    # -- runs ----------------------------------------------------------------------

    def start_run(self, league_id: str, job_type: str) -> str:
        """Open a run for one league and return its id. Status starts as ``running``."""
        run_id = uuid.uuid4().hex
        self._conn.execute(
            "INSERT INTO runs (run_id, league_id, job_type, started, status)"
            " VALUES (?, ?, ?, ?, 'running')",
            (run_id, league_id, job_type, _iso(self._now())),
        )
        return run_id

    def record_usage(self, run_id: str, *, tokens: int = 0, cost_usd: float = 0.0) -> None:
        """Add LLM usage to a run that is still open. Totals accumulate across calls."""
        if tokens < 0 or cost_usd < 0:
            raise ValueError("usage cannot be negative")
        cursor = self._conn.execute(
            "UPDATE runs SET tokens = tokens + ?, cost_usd = cost_usd + ?"
            " WHERE run_id = ? AND finished IS NULL",
            (tokens, cost_usd, run_id),
        )
        if cursor.rowcount == 0:
            raise StoreError(f"run {run_id} is unknown or already finished")

    def finish_run(
        self,
        run_id: str,
        *,
        status: RunStatus | None = None,
        degraded_flags: Sequence[str] = (),
    ) -> None:
        """Close a run. Without an explicit status: ``degraded`` if flags, else ``success``.

        ``degraded_flags`` name what ran without its usual inputs (for example
        ``"news_unavailable"``), and are kept in the order given, without repeats.
        """
        flags = list(dict.fromkeys(degraded_flags))
        if status is None:
            status = "degraded" if flags else "success"
        if status not in _FINISHED_STATUSES:
            raise ValueError(f"cannot finish a run with status {status!r}")
        cursor = self._conn.execute(
            "UPDATE runs SET finished = ?, status = ?, degraded_flags = ?"
            " WHERE run_id = ? AND finished IS NULL",
            (_iso(self._now()), status, _json(flags), run_id),
        )
        if cursor.rowcount == 0:
            raise StoreError(f"run {run_id} is unknown or already finished")

    def get_run(self, run_id: str) -> Run | None:
        row = self._conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return None if row is None else _run(row)

    def recent_runs(
        self, league_id: str, *, job_type: str | None = None, limit: int = 20
    ) -> list[Run]:
        """A league's runs, newest first, optionally of one job type."""
        query = "SELECT * FROM runs WHERE league_id = ?"
        args: list[Any] = [league_id]
        if job_type is not None:
            query += " AND job_type = ?"
            args.append(job_type)
        query += " ORDER BY started DESC, rowid DESC LIMIT ?"
        args.append(limit)
        return [_run(row) for row in self._conn.execute(query, args)]

    def latest_run(self, league_id: str, job_type: str | None = None) -> Run | None:
        runs = self.recent_runs(league_id, job_type=job_type, limit=1)
        return runs[0] if runs else None

    def spend_since(self, cutoff: datetime) -> float:
        """Total ``cost_usd`` recorded on any run (any league, any status) started at or
        after ``cutoff``. A daily cost cap is a whole-account budget, not a per-league one
        (rule 5 keys storage by league; it doesn't require every read to be scoped to one),
        so this is the one deliberately cross-league query in this store."""
        row = self._conn.execute(
            "SELECT COALESCE(SUM(cost_usd), 0) AS total FROM runs WHERE started >= ?",
            (_iso(cutoff),),
        ).fetchone()
        return float(row["total"])

    # -- recommendations -------------------------------------------------------------

    def save_recommendation(
        self,
        *,
        league_id: str,
        run_id: str,
        agent: str,
        payload: Any,
        sources: Sequence[str],
        confidence: float | None = None,
    ) -> int:
        """Store one agent's output for a run and return its id.

        ``payload`` is anything JSON-serializable. ``sources`` are the citations the
        agent gave (rule 4); this layer records them but does not judge them, which
        is ``validate/``'s job. ``confidence`` is 0 to 1, or None when not applicable.
        The run must belong to ``league_id``, or the write is rejected.
        """
        if confidence is not None and not 0.0 <= confidence <= 1.0:
            raise ValueError(f"confidence must be between 0 and 1, got {confidence}")
        cursor = self._conn.execute(
            "INSERT INTO recommendations (league_id, run_id, agent, payload, sources,"
            " confidence, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                league_id,
                run_id,
                agent,
                _json(payload),
                _json(list(sources)),
                confidence,
                _iso(self._now()),
            ),
        )
        assert cursor.lastrowid is not None
        return cursor.lastrowid

    def recommendations_for_run(self, run_id: str) -> list[Recommendation]:
        rows = self._conn.execute(
            "SELECT * FROM recommendations WHERE run_id = ? ORDER BY recommendation_id", (run_id,)
        )
        return [_recommendation(row) for row in rows]

    def latest_recommendations(
        self, league_id: str, *, agent: str | None = None, limit: int = 20
    ) -> list[Recommendation]:
        """A league's most recent recommendations, newest first, optionally from one agent."""
        query = "SELECT * FROM recommendations WHERE league_id = ?"
        args: list[Any] = [league_id]
        if agent is not None:
            query += " AND agent = ?"
            args.append(agent)
        query += " ORDER BY recommendation_id DESC LIMIT ?"
        args.append(limit)
        return [_recommendation(row) for row in self._conn.execute(query, args)]

    # -- output rejections -------------------------------------------------------------

    def log_rejection(
        self,
        *,
        league_id: str,
        run_id: str,
        agent: str,
        attempt: int,
        payload: Any,
        violations: Sequence[Any],
    ) -> int:
        """Record one recommendation that ``validate/output.py`` rejected, and return its id.
        ``violations`` is JSON-serializable (one object per broken rule). The run must belong
        to ``league_id``, or the write is rejected, same as :meth:`save_recommendation`."""
        if attempt < 1:
            raise ValueError(f"attempt must be at least 1, got {attempt}")
        cursor = self._conn.execute(
            "INSERT INTO output_rejections (league_id, run_id, agent, attempt, payload,"
            " violations, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                league_id,
                run_id,
                agent,
                attempt,
                _json(payload),
                _json(list(violations)),
                _iso(self._now()),
            ),
        )
        assert cursor.lastrowid is not None
        return cursor.lastrowid

    def rejections_for_run(self, run_id: str) -> list[OutputRejection]:
        rows = self._conn.execute(
            "SELECT * FROM output_rejections WHERE run_id = ? ORDER BY rejection_id", (run_id,)
        )
        return [_rejection(row) for row in rows]

    # -- agent calls (cost and latency) ----------------------------------------------------

    def record_agent_call(
        self,
        *,
        league_id: str,
        run_id: str,
        agent: str,
        label: str,
        model: str,
        tokens: int,
        cost_usd: float,
        latency_s: float,
    ) -> None:
        self._conn.execute(
            "INSERT INTO agent_calls (league_id, run_id, agent, label, model, tokens, cost_usd,"
            " latency_ms, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                league_id,
                run_id,
                agent,
                label,
                model,
                tokens,
                cost_usd,
                round(latency_s * 1000),
                _iso(self._now()),
            ),
        )

    def agent_calls_for_run(self, run_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT agent, label, model, tokens, cost_usd, latency_ms FROM agent_calls"
            " WHERE run_id = ? ORDER BY id",
            (run_id,),
        )
        return [dict(row) for row in rows]

    # -- transaction watch ---------------------------------------------------------------

    def record_transactions(
        self, league_id: str, transactions: Sequence[Transaction]
    ) -> list[Transaction]:
        """Store every transaction not seen before and return those, in the order given.
        A transaction seen again with a different status is updated, and counts as new."""
        new: list[Transaction] = []
        stamp = _iso(self._now())
        with self._transaction():
            for txn in transactions:
                row = self._conn.execute(
                    "SELECT status FROM transactions WHERE league_id = ? AND transaction_id = ?",
                    (league_id, txn.transaction_id),
                ).fetchone()
                if row is not None and row["status"] == txn.status:
                    continue
                self._conn.execute(
                    "INSERT INTO transactions (league_id, transaction_id, week, type, status,"
                    " created_ms, payload, first_seen_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
                    " ON CONFLICT (league_id, transaction_id) DO UPDATE SET"
                    " status = excluded.status, payload = excluded.payload",
                    (
                        league_id,
                        txn.transaction_id,
                        txn.leg,
                        txn.type,
                        txn.status,
                        txn.created,
                        txn.model_dump_json(),
                        stamp,
                    ),
                )
                new.append(txn)
        return new

    def transactions(self, league_id: str) -> list[Transaction]:
        """Every transaction seen for a league, oldest first."""
        rows = self._conn.execute(
            "SELECT payload FROM transactions WHERE league_id = ?"
            " ORDER BY created_ms, transaction_id",
            (league_id,),
        )
        return [Transaction.model_validate_json(row["payload"]) for row in rows]

    def has_transactions(self, league_id: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM transactions WHERE league_id = ? LIMIT 1", (league_id,)
        ).fetchone()
        return row is not None

    def save_tendency(
        self,
        league_id: str,
        roster_id: int,
        *,
        owner_id: str | None,
        week: int | None,
        metrics: dict[str, Any],
    ) -> bool:
        """Append a roster's metrics if they differ from its latest ones. True if saved."""
        latest = self.tendency_history(league_id, roster_id, limit=1)
        if latest and latest[0].metrics == json.loads(_json(metrics)):
            return False
        self._conn.execute(
            "INSERT INTO manager_tendencies (league_id, roster_id, owner_id, week, metrics,"
            " computed_at) VALUES (?, ?, ?, ?, ?, ?)",
            (league_id, roster_id, owner_id, week, _json(metrics), _iso(self._now())),
        )
        return True

    def latest_tendencies(self, league_id: str) -> list[ManagerTendency]:
        """Every roster's most recent metrics, by roster id."""
        rows = self._conn.execute(
            "SELECT * FROM manager_tendencies WHERE id IN (SELECT MAX(id) FROM"
            " manager_tendencies WHERE league_id = ? GROUP BY roster_id) ORDER BY roster_id",
            (league_id,),
        )
        return [_tendency(row) for row in rows]

    def tendency_history(
        self, league_id: str, roster_id: int, *, limit: int = 100
    ) -> list[ManagerTendency]:
        """One roster's metrics over time, newest first."""
        rows = self._conn.execute(
            "SELECT * FROM manager_tendencies WHERE league_id = ? AND roster_id = ?"
            " ORDER BY id DESC LIMIT ?",
            (league_id, roster_id, limit),
        )
        return [_tendency(row) for row in rows]

    def queue_watch_alert(
        self,
        league_id: str,
        *,
        dedupe_key: str,
        kind: str,
        headline: str,
        detail: str,
        sources: Sequence[str],
    ) -> bool:
        """Keep an alert for the next morning email. False if that key was already queued."""
        cursor = self._conn.execute(
            "INSERT OR IGNORE INTO watch_alerts (league_id, dedupe_key, kind, headline, detail,"
            " sources, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                league_id,
                dedupe_key,
                kind,
                headline,
                detail,
                _json(list(sources)),
                _iso(self._now()),
            ),
        )
        return cursor.rowcount == 1

    def unemailed_watch_alerts(self, league_id: str) -> list[WatchAlert]:
        rows = self._conn.execute(
            "SELECT * FROM watch_alerts WHERE league_id = ? AND emailed_at IS NULL ORDER BY id",
            (league_id,),
        )
        return [_watch_alert(row) for row in rows]

    def mark_watch_alerts_emailed(self, alert_ids: Sequence[int]) -> None:
        stamp = _iso(self._now())
        with self._transaction():
            for alert_id in alert_ids:
                self._conn.execute(
                    "UPDATE watch_alerts SET emailed_at = ? WHERE id = ?", (stamp, alert_id)
                )

    # -- feedback --------------------------------------------------------------------

    def issue_feedback_token(
        self, league_id: str, run_id: str, *, section: str, headline: str
    ) -> str:
        """A new random token naming one digest item, for its thumbs up/down links."""
        token = secrets.token_urlsafe(12)
        self._conn.execute(
            "INSERT INTO feedback_links (token, league_id, run_id, section, headline, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (token, league_id, run_id, section, headline, _iso(self._now())),
        )
        return token

    def record_feedback(
        self, token: str, vote: FeedbackVote, *, clicked_at: datetime, message_id: str
    ) -> FeedbackOutcome:
        """Record one click. A token we never issued is refused (anyone who learns the feedback
        topic could publish to it), and a message already recorded is a duplicate."""
        if vote not in ("up", "down"):
            raise ValueError(f"vote must be up or down, got {vote!r}")
        link = self._conn.execute(
            "SELECT league_id FROM feedback_links WHERE token = ?", (token,)
        ).fetchone()
        if link is None:
            return "unknown_token"
        cursor = self._conn.execute(
            "INSERT INTO feedback (league_id, token, vote, clicked_at, message_id, collected_at)"
            " VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (message_id) DO NOTHING",
            (link["league_id"], token, vote, _iso(clicked_at), message_id, _iso(self._now())),
        )
        return "recorded" if cursor.rowcount == 1 else "duplicate"

    def feedback(self, league_id: str) -> list[FeedbackResult]:
        """Every item in this league that got a click, newest first."""
        rows = self._conn.execute(
            "SELECT l.token, l.league_id, l.run_id, l.section, l.headline, f.vote, f.clicked_at"
            " FROM feedback f JOIN feedback_links l ON l.token = f.token"
            " WHERE l.league_id = ? ORDER BY f.clicked_at, f.feedback_id",
            (league_id,),
        ).fetchall()
        by_token: dict[str, list[sqlite3.Row]] = {}
        for row in rows:
            by_token.setdefault(row["token"], []).append(row)
        results = []
        for token, clicks in by_token.items():
            times = [datetime.fromisoformat(c["clicked_at"]) for c in clicks]
            suspect = any(
                a["vote"] != b["vote"] and abs((tb - ta).total_seconds()) <= SCANNER_WINDOW_SECONDS
                for (a, ta), (b, tb) in itertools.combinations(zip(clicks, times, strict=True), 2)
            )
            last = clicks[-1]
            results.append(
                FeedbackResult(
                    token,
                    last["league_id"],
                    last["run_id"],
                    last["section"],
                    last["headline"],
                    None if suspect else last["vote"],
                    len(clicks),
                    suspect,
                    times[-1],
                )
            )
        return sorted(results, key=lambda r: r.last_clicked, reverse=True)

    # -- status ----------------------------------------------------------------------

    def latest_runs_by_job(self, league_id: str) -> dict[str, Run]:
        """The newest run of each job for a league. Per-slate run keys (``pregame@<kickoff>``)
        count as one job, ``pregame``."""
        latest: dict[str, Run] = {}
        for row in self._conn.execute(
            "SELECT * FROM runs WHERE league_id = ? ORDER BY started DESC, rowid DESC",
            (league_id,),
        ):
            run = _run(row)
            latest.setdefault(run.job_type.split("@")[0], run)
        return latest


def _tendency(row: sqlite3.Row) -> ManagerTendency:
    return ManagerTendency(
        league_id=row["league_id"],
        roster_id=row["roster_id"],
        owner_id=row["owner_id"],
        week=row["week"],
        metrics=json.loads(row["metrics"]),
        computed_at=datetime.fromisoformat(row["computed_at"]),
    )


def _watch_alert(row: sqlite3.Row) -> WatchAlert:
    return WatchAlert(
        id=row["id"],
        league_id=row["league_id"],
        dedupe_key=row["dedupe_key"],
        kind=row["kind"],
        headline=row["headline"],
        detail=row["detail"],
        sources=tuple(json.loads(row["sources"])),
        created_at=datetime.fromisoformat(row["created_at"]),
        emailed_at=datetime.fromisoformat(row["emailed_at"]) if row["emailed_at"] else None,
    )


def _rejection(row: sqlite3.Row) -> OutputRejection:
    return OutputRejection(
        rejection_id=row["rejection_id"],
        league_id=row["league_id"],
        run_id=row["run_id"],
        agent=row["agent"],
        attempt=row["attempt"],
        payload=json.loads(row["payload"]),
        violations=tuple(json.loads(row["violations"])),
        created_at=datetime.fromisoformat(row["created_at"]),
    )


def _snapshot(row: sqlite3.Row) -> RosterSnapshot:
    return RosterSnapshot(
        league_id=row["league_id"],
        roster_id=row["roster_id"],
        season=row["season"],
        week=row["week"],
        captured_at=datetime.fromisoformat(row["captured_at"]),
        roster=Roster.model_validate_json(row["payload"]),
    )


def _distribution(row: sqlite3.Row) -> DistributionParams:
    return DistributionParams(
        id=row["id"],
        league_id=row["league_id"],
        position=row["position"],
        tier=row["tier"],
        role=row["role"],
        season=row["season"],
        week_start=row["week_start"],
        week_end=row["week_end"],
        sample_size=row["sample_size"],
        payload=json.loads(row["payload"]),
        computed_at=datetime.fromisoformat(row["computed_at"]),
    )


def _run(row: sqlite3.Row) -> Run:
    return Run(
        run_id=row["run_id"],
        league_id=row["league_id"],
        job_type=row["job_type"],
        started=datetime.fromisoformat(row["started"]),
        finished=datetime.fromisoformat(row["finished"]) if row["finished"] else None,
        status=row["status"],
        degraded_flags=tuple(json.loads(row["degraded_flags"])),
        tokens=row["tokens"],
        cost_usd=row["cost_usd"],
    )


def _recommendation(row: sqlite3.Row) -> Recommendation:
    return Recommendation(
        recommendation_id=row["recommendation_id"],
        league_id=row["league_id"],
        run_id=row["run_id"],
        agent=row["agent"],
        payload=json.loads(row["payload"]),
        sources=tuple(json.loads(row["sources"])),
        confidence=row["confidence"],
        created_at=datetime.fromisoformat(row["created_at"]),
    )
