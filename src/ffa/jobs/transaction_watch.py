"""The transaction watch: every few hours, what changed in each league that matters to me.

Polls Sleeper's transactions (the current and previous week; the whole season on a league's first
watch), keeps every one in the store's ledger, and raises an alert only for:

* ``notable_drop`` — a rival dropped a notable player and he is now a free agent;
* ``rival_trade`` — a trade between two other teams;
* ``rival_claim`` — a rival added a notable player (a waiver claim, with its bid, or a pickup);
* ``target_claimed`` — a rival added a player my latest waiver advice told me to claim (urgent);
* ``standings`` — my rank or the playoff field changed;
* ``trade_deadline`` — 7, 3, and 1 day(s) before TRADE_DEADLINE (a week-only reminder without it).

**Notable** means he would start for me: adding him to my roster raises my best lineup's projected
points over the rest of the season (``sim/waivers.py``'s season model, from the ROS projections).
With no ROS projections it falls back to Sleeper's own popularity ranking (``search_rank`` within
the top :data:`NOTABLE_SEARCH_RANK`), and says so. My own moves never alert: I made them.

Everything here is code (rule 1); no agent runs. The first watch of a league backfills the season
silently — the ledger, standings, and tendencies start from there, but nothing old is announced.
Every alert has a dedupe key (``alerts_sent``, channel ``watch``); new ones go out as one push
per poll (high priority when a target was claimed or the deadline is a day away) and are queued
(``watch_alerts``) for the next morning's email.

Trade proposals are not watched: nothing found shows Sleeper's public API exposes them (README,
"Sleeper and pending trades"). A transaction whose status is neither ``complete`` nor ``failed``
is logged as a warning, since that is exactly what an exposed proposal would look like.
"""

import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

from ffa.config import Settings
from ffa.data.csv_projections import import_projections_dir
from ffa.data.matching import Matcher
from ffa.data.projections import ProjectedStatLine
from ffa.data.schedule import Game
from ffa.http import HttpError
from ffa.jobs.daily import DailyError
from ffa.logs import log_context
from ffa.push.provider import PushError, PushMessage, PushProvider
from ffa.sim.standings import race_changes, standings
from ffa.sim.tendencies import tendencies
from ffa.sim.waivers import fantasy_points, season_model
from ffa.sleeper import SleeperClient
from ffa.sleeper.models import TX_COMPLETE, TX_FAILED, League, Player, Roster, Transaction
from ffa.store.state import RunStatus, StateStore

log = logging.getLogger(__name__)

SLEEPER_API = "https://api.sleeper.app/v1"
WATCH_CHANNEL = "watch"
NOTABLE_SEARCH_RANK = 150  # fallback "notable": Sleeper's popularity ranking, top 150
DEADLINE_STAGES = (1, 3, 7)  # days before TRADE_DEADLINE
LAST_REGULAR_WEEK = 18  # a trade_deadline week above this means the league has none

AlertKind = Literal[
    "notable_drop", "rival_trade", "rival_claim", "target_claimed", "standings", "trade_deadline"
]


@dataclass(frozen=True)
class Alert:
    key: str  # dedupe key: the same key is never announced twice
    kind: AlertKind
    headline: str
    detail: str
    sources: tuple[str, ...]
    urgent: bool = False


@dataclass(frozen=True)
class LeagueView:
    """One league as the alert rules see it."""

    league: League
    rosters: Sequence[Roster]
    my_roster_id: int
    names: Mapping[int, str]  # roster id -> team name
    players: Mapping[str, Player]
    notable: Callable[[str], bool]
    targets: frozenset[str]  # players my latest waiver advice said to claim

    def name(self, pid: str) -> str:
        player = self.players.get(pid)
        if player is None:
            return pid
        return f"{player.display_name} ({player.position or '?'}, {player.team or 'FA'})"

    def team(self, roster_id: int) -> str:
        return self.names.get(roster_id, f"Team {roster_id}")


# -- the rules ----------------------------------------------------------------------------------


def transaction_alerts(new: Sequence[Transaction], view: LeagueView) -> list[Alert]:
    """Alerts for transactions not seen before. Completed moves by rivals only."""
    lid = view.league.league_id
    rostered = {p for r in view.rosters for p in r.players}
    alerts: list[Alert] = []
    for txn in new:
        if txn.status not in (TX_COMPLETE, TX_FAILED):
            log.warning(
                "%s: transaction %s has status %r — possibly a pending proposal; see README",
                lid,
                txn.transaction_id,
                txn.status,
            )
            continue
        if txn.status != TX_COMPLETE or view.my_roster_id in txn.roster_ids:
            continue
        source = (f"{SLEEPER_API}/league/{lid}/transactions/{txn.leg}",)
        if txn.type == "trade":
            alerts.append(_trade(txn, view, source))
            continue
        for pid, rid in txn.adds.items():
            bid = (txn.settings or {}).get("waiver_bid") if txn.type == "waiver" else None
            verb = "claimed" if txn.type == "waiver" else "picked up"
            how = f"{verb} him" + (f" for a ${bid} bid" if bid is not None else "")
            if pid in view.targets:
                alerts.append(
                    Alert(
                        f"target:{txn.transaction_id}:{pid}",
                        "target_claimed",
                        f"{view.team(rid)} {verb} {view.name(pid)}, a player you targeted",
                        f"{view.team(rid)} {how}. He was in your waiver recommendations.",
                        source,
                        urgent=True,
                    )
                )
            elif view.notable(pid):
                alerts.append(
                    Alert(
                        f"claim:{txn.transaction_id}:{pid}",
                        "rival_claim",
                        f"{view.team(rid)} added {view.name(pid)}",
                        f"{view.team(rid)} {how}.",
                        source,
                    )
                )
        for pid, rid in txn.drops.items():
            if pid not in rostered and view.notable(pid):
                alerts.append(
                    Alert(
                        f"drop:{txn.transaction_id}:{pid}",
                        "notable_drop",
                        f"{view.name(pid)} was dropped — now a free agent",
                        f"{view.team(rid)} dropped him; he'd start for you on projections.",
                        source,
                    )
                )
    return alerts


def _trade(txn: Transaction, view: LeagueView, source: tuple[str, ...]) -> Alert:
    gets: dict[int, list[str]] = {rid: [] for rid in txn.roster_ids}
    for pid, rid in txn.adds.items():
        gets.setdefault(rid, []).append(view.name(pid))
    for pick in txn.draft_picks:
        if pick.owner_id is not None:
            gets.setdefault(pick.owner_id, []).append(f"{pick.season} round {pick.round} pick")
    for move in txn.waiver_budget:
        gets.setdefault(move.receiver, []).append(f"${move.amount} FAAB")
    teams = " and ".join(view.team(rid) for rid in txn.roster_ids)
    detail = " ".join(
        f"{view.team(rid)} gets {', '.join(items) or 'nothing listed'}."
        for rid, items in gets.items()
    )
    return Alert(f"trade:{txn.transaction_id}", "rival_trade", f"Trade: {teams}", detail, source)


def standings_alerts(before: Sequence[Roster], view: LeagueView, *, week: int) -> list[Alert]:
    """My rank or the playoff field moved since the last saved standings."""
    names = dict(view.names)
    lines = race_changes(
        standings(before, names),
        standings(view.rosters, names),
        view.my_roster_id,
        view.league.settings.playoff_teams,
    )
    if not lines:
        return []
    lid = view.league.league_id
    mine = next(s for s in standings(view.rosters, names) if s.roster_id == view.my_roster_id)
    return [
        Alert(
            f"standings:{week}:{mine.rank}:{mine.record}:{_digest(lines)}",
            "standings",
            f"Standings: you're {mine.rank} of {len(view.rosters)} ({mine.record})",
            " ".join(lines),
            (f"{SLEEPER_API}/league/{lid}/rosters",),
        )
    ]


def deadline_alert(
    view: LeagueView, deadline: datetime | None, *, now: datetime, week: int
) -> Alert | None:
    """The countdown alert due now, if any: at 7, 3, and 1 day(s) out, or, with no
    TRADE_DEADLINE set, a reminder in the deadline week and the week before."""
    lid = view.league.league_id
    deadline_week = view.league.settings.trade_deadline
    source = (f"{SLEEPER_API}/league/{lid}",)
    if deadline is None:
        if deadline_week is None or deadline_week > LAST_REGULAR_WEEK:
            return None
        if week not in (deadline_week - 1, deadline_week):
            return None
        return Alert(
            f"deadline-week:{deadline_week}:{week}",
            "trade_deadline",
            f"Trade deadline: week {deadline_week}",
            "Sleeper gives only the week; set TRADE_DEADLINE for a day-by-day countdown.",
            source,
        )
    left = deadline - now
    if left <= timedelta(0):
        return None
    stage = next((d for d in DEADLINE_STAGES if left <= timedelta(days=d)), None)
    if stage is None:
        return None
    when = f"{deadline:%a %b %-d, %-I:%M %p}"
    return Alert(
        f"deadline:{deadline.isoformat()}:{stage}",
        "trade_deadline",
        f"Trade deadline in {stage} day{'s' if stage > 1 else ''}",
        f"Trades lock {when} (TRADE_DEADLINE; Sleeper lists week {deadline_week}).",
        source,
        urgent=stage == 1,
    )


def _digest(lines: Sequence[str]) -> str:
    return re.sub(r"[^a-z0-9]+", "-", " ".join(lines).lower())[:60]


# -- the run ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class WatchOutcome:
    league_id: str
    run_id: str
    status: RunStatus
    alerts: list[Alert]
    seeded: bool = False  # the first watch: backfilled silently
    reason: str | None = None


def notable_rule(
    league: League,
    my_players: Sequence[str],
    players: Mapping[str, Player],
    ros_points: Mapping[str, float],
    games: Sequence[Game],
    week: int,
) -> Callable[[str], bool]:
    """Would he start for me? By rest-of-season lineup points when there are ROS projections,
    else by Sleeper's popularity ranking."""
    if ros_points and games:
        model = season_model(ros_points, players, games, from_week=week, slots=league.starter_slots)
        base = model.points(my_players)
        cache: dict[str, bool] = {}

        def adds_points(pid: str) -> bool:
            if pid not in cache:
                cache[pid] = model.points([*my_players, pid]) - base > 0
            return cache[pid]

        return adds_points

    def popular(pid: str) -> bool:
        player = players.get(pid)
        rank = player.search_rank if player else None
        return rank is not None and rank <= NOTABLE_SEARCH_RANK

    return popular


def waiver_targets(store: StateStore, league_id: str, now: datetime) -> frozenset[str]:
    """Players the latest waiver advice (within a week) said to claim at any tier but pass."""
    for rec in store.latest_recommendations(league_id, agent="waiver", limit=1):
        if now - rec.created_at > timedelta(days=7) or not isinstance(rec.payload, list):
            return frozenset()
        return frozenset(
            o["add"]
            for o in rec.payload
            if isinstance(o, dict) and not str(o.get("tier", "")).startswith("pass")
        )
    return frozenset()


def run_transaction_watch(
    settings: Settings,
    league_ids: Sequence[str],
    *,
    sleeper: SleeperClient,
    store: StateStore,
    push: PushProvider | None,
    games: Sequence[Game],
    week: int,
    season: int,
    now: datetime,
    run_key: str = "transaction_watch",
) -> list[WatchOutcome]:
    user = sleeper.get_user(settings.sleeper_username)
    if user is None:
        raise DailyError(f"Sleeper has no user named {settings.sleeper_username!r}")
    players = sleeper.get_players()
    ros = import_projections_dir(
        settings.ros_projections_dir, Matcher(players), season=season, week=week
    ).items

    outcomes: list[WatchOutcome] = []
    for lid in league_ids:
        run_id = store.start_run(lid, run_key)
        try:
            with log_context(league_id=lid, run_id=run_id):
                outcome = _watch_league(
                    lid,
                    run_id,
                    settings,
                    sleeper,
                    store,
                    user.user_id,
                    players,
                    ros,
                    games,
                    week,
                    now,
                )
        except HttpError as exc:
            store.finish_run(run_id, status="failed", degraded_flags=[f"sleeper:{exc}"])
            outcomes.append(WatchOutcome(lid, run_id, "failed", [], reason=str(exc)))
            continue
        store.finish_run(run_id)
        outcomes.append(outcome)

    fresh = [(o.league_id, a) for o in outcomes for a in o.alerts]
    for lid, alert in fresh:
        store.queue_watch_alert(
            lid,
            dedupe_key=alert.key,
            kind=alert.kind,
            headline=alert.headline,
            detail=alert.detail,
            sources=alert.sources,
        )
    if fresh and push is not None:
        leagues = {lid: store.get_league(lid) for lid, _ in fresh}
        lines = [f"{_league_name(leagues[lid], lid)}: {a.headline}" for lid, a in fresh]
        message = PushMessage(
            title="League activity",
            body="\n".join(lines),
            key=f"watch-{now:%Y%m%d%H%M}",
            priority="high" if any(a.urgent for _, a in fresh) else "default",
        )
        try:
            push.send(message)
        except PushError as exc:
            log.warning("watch push failed: %s", exc)
            for lid, alert in fresh:
                store.unmark_sent(lid, alert.key, WATCH_CHANNEL)  # retry the push next poll
    return outcomes


def _watch_league(
    lid: str,
    run_id: str,
    settings: Settings,
    sleeper: SleeperClient,
    store: StateStore,
    user_id: str,
    players: dict[str, Player],
    ros: Sequence[ProjectedStatLine],
    games: Sequence[Game],
    week: int,
    now: datetime,
) -> WatchOutcome:
    league = sleeper.get_league(lid)
    rosters = sleeper.get_rosters(lid)
    users = {u.user_id: u for u in sleeper.get_league_users(lid)}
    store.upsert_league(league)
    mine = next((r for r in rosters if r.is_owned_by(user_id)), None)
    if mine is None:
        return WatchOutcome(lid, run_id, "success", [], reason="you have no roster here")

    seeding = not store.has_transactions(lid)
    weeks = range(0, week + 1) if seeding else sorted({max(0, week - 1), week})
    fetched = [t for w in weeks for t in sleeper.get_transactions(lid, w)]
    store.record_transactions(lid, fetched)

    for rid, metrics in tendencies(store.transactions(lid), rosters, week=week).items():
        owner = next((r.owner_id for r in rosters if r.roster_id == rid), None)
        store.save_tendency(lid, rid, owner_id=owner, week=week, metrics=metrics)

    names = {
        r.roster_id: (
            (u.team_name or u.display_name) if (u := users.get(r.owner_id or "")) else None
        )
        or f"Team {r.roster_id}"
        for r in rosters
    }
    ros_points = fantasy_points(ros, league.scoring_settings, players)
    view = LeagueView(
        league=league,
        rosters=rosters,
        my_roster_id=mine.roster_id,
        names=names,
        players=players,
        notable=notable_rule(league, mine.players, players, ros_points, games, week),
        targets=waiver_targets(store, lid, now),
    )

    # Alerts come from every transaction in the polled window, not just ones recorded for the
    # first time: the dedupe key decides what's new, so an alert whose push failed (its key
    # released) is raised again on the next poll.
    alerts = transaction_alerts(fetched, view)
    before = [s.roster for s in store.latest_roster_snapshots(lid)]
    changed = [_record(r) for r in before] != [_record(r) for r in sorted(rosters, key=_rid)]
    if before and changed:
        alerts += standings_alerts(before, view, week=week)
    if changed or not before:
        store.save_roster_snapshots(lid, rosters, season=league.season, week=week)
    try:
        deadline = settings.trade_deadline_for(lid)
    except ValueError as exc:
        log.warning("%s: %s", lid, exc)
        deadline = None
    due = deadline_alert(view, deadline, now=now, week=week)
    if due is not None:
        alerts.append(due)

    fresh = [a for a in alerts if store.mark_sent(lid, a.key, WATCH_CHANNEL)]
    if seeding:  # the first watch: everything so far is history, marked seen but not announced
        return WatchOutcome(lid, run_id, "success", [], seeded=True)
    return WatchOutcome(lid, run_id, "success", fresh)


def _league_name(league: League | None, league_id: str) -> str:
    return league.name if league is not None else league_id


def _rid(roster: Roster) -> int:
    return roster.roster_id


def _record(roster: Roster) -> tuple[int, int, int, int, int]:
    s = roster.settings
    return (roster.roster_id, s.wins, s.losses, s.ties, s.fpts * 100 + s.fpts_decimal)
