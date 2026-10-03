"""Loading a past league-season for the backtest, through the product's own clients (rule 6).

Everything is fetched once, up front, before any week is replayed; ``backtest/data.py`` then
decides what each week may see. The past league is found through Sleeper's
``previous_league_id`` (or given directly).
"""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Protocol

from ffa.backtest.data import SeasonData
from ffa.data.nflverse_stats import WeeklyActual
from ffa.data.schedule import Game
from ffa.sleeper.models import League, LeagueUser, Matchup, Player, Roster, SleeperUser, Transaction

DEFAULT_LAST_WEEK = 14


class SleeperReader(Protocol):
    def get_league(self, league_id: str) -> League: ...
    def get_user(self, username_or_id: str) -> SleeperUser | None: ...
    def get_rosters(self, league_id: str) -> list[Roster]: ...
    def get_league_users(self, league_id: str) -> list[LeagueUser]: ...
    def get_matchups(self, league_id: str, week: int) -> list[Matchup]: ...
    def get_transactions(self, league_id: str, week: int) -> list[Transaction]: ...
    def get_user_leagues(self, user_id: str, season: str | int) -> list[League]: ...


class BacktestError(Exception):
    pass


def parse_weeks(raw: str) -> list[int]:
    """``"1-14"``, ``"3,5,9-11"`` -> sorted weeks."""
    weeks: set[int] = set()
    for part in (p.strip() for p in raw.split(",")):
        if not part:
            continue
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-", 1))
            if lo > hi:
                raise ValueError(f"bad week range {part!r}")
            weeks.update(range(lo, hi + 1))
        else:
            weeks.add(int(part))
    if not weeks or min(weeks) < 1 or max(weeks) > 18:
        raise ValueError(f"weeks must be between 1 and 18, got {raw!r}")
    return sorted(weeks)


def default_weeks(league: League) -> list[int]:
    """The regular season: every week before the league's playoffs start."""
    start = league.settings.playoff_week_start
    return list(range(1, (start - 1 if start and start > 1 else DEFAULT_LAST_WEEK) + 1))


def past_league(
    sleeper: SleeperReader,
    league_id: str,
    past_league_id: str | None,
    *,
    user_id: str | None = None,
) -> League:
    """The league to replay. Without a ``previous_league_id`` link, the error lists your
    leagues from the season before (if any), so you can pass one with --past-league-id."""
    if past_league_id:
        return sleeper.get_league(past_league_id)
    league = sleeper.get_league(league_id)
    if league.previous_league_id:
        return sleeper.get_league(league.previous_league_id)
    message = f"{league.name} has no previous_league_id in Sleeper"
    if user_id is not None:
        year = int(league.season) - 1
        earlier = sleeper.get_user_leagues(user_id, year)
        if earlier:
            listed = "; ".join(f"{e.name} ({e.league_id})" for e in earlier)
            message += f". Your {year} leagues: {listed}. Pass one with --past-league-id"
        else:
            message += f", and you had no Sleeper leagues in {year}: there is no season to replay"
    else:
        message += "; pass --past-league-id"
    raise BacktestError(message)


def load_season(
    sleeper: SleeperReader,
    league: League,
    *,
    username: str,
    players: Mapping[str, Player],
    weeks: Sequence[int],
    schedule: Callable[[int], list[Game]],
    stats: Callable[[int], list[WeeklyActual]],
    injury_rows: Callable[[int], list[dict[str, str]]],
    projections_dir: Path,
) -> SeasonData:
    season = int(league.season)
    user = sleeper.get_user(username)
    if user is None:
        raise BacktestError(f"Sleeper user {username!r} not found")
    rosters = sleeper.get_rosters(league.league_id)
    mine = next((r for r in rosters if r.is_owned_by(user.user_id)), None)
    if mine is None:
        raise BacktestError(f"you had no roster in {league.name} ({season})")
    users = {u.user_id: u for u in sleeper.get_league_users(league.league_id)}
    names = {}
    for r in rosters:
        u = users.get(r.owner_id or "")
        names[r.roster_id] = (u.team_name or u.display_name if u else None) or (
            f"Team {r.roster_id}"
        )
    wanted = sorted({*weeks, *(w - 1 for w in weeks if w > 1)})  # last week's lineups carry over
    return SeasonData(
        league=league,
        my_roster_id=mine.roster_id,
        team_names=names,
        players=players,
        games=schedule(season),
        actuals=stats(season),
        prior_actuals=stats(season - 1),
        injury_rows=injury_rows(season),
        matchups={w: sleeper.get_matchups(league.league_id, w) for w in wanted},
        transactions={w: sleeper.get_transactions(league.league_id, w) for w in weeks},
        projections_dir=projections_dir,
    )
