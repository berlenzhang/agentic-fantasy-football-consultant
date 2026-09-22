"""Build the message that goes out: a :class:`~ffa.email.provider.OutboundEmail` ready to send.

:func:`sample_digest` is hand-written example content for ``ffa email-test`` — nothing here
reads the store or calls an agent. Once something produces real :class:`DigestItem`\\ s from
saved recommendations, it hands a real :class:`Digest` to :func:`build_message` the same way.
"""

from datetime import datetime

from ffa.email.content import Digest, DigestItem, LeagueSection, subject_line
from ffa.email.provider import OutboundEmail
from ffa.email.render import render_digest
from ffa.sleeper.models import League, Player, Roster
from ffa.validate.gate import (
    DEFAULT_POLICY,
    NFL_INJURY_REPORT,
    SLEEPER_INJURIES,
    SLEEPER_LEAGUE,
    SLEEPER_PLAYERS,
    SLEEPER_ROSTERS,
    RosterContext,
    SourceIngest,
    run_gate,
)

SAMPLE_NOTE = "This is a sample digest — the content below is made up, to preview the layout."


def sample_digest(now: datetime) -> Digest:
    """Example content spanning all three sections, a healthy league, and a degraded one."""
    healthy_league = _sample_league("SAMPLE1", "Thursday Night Heroes", now=now)
    degraded_league = _sample_league("SAMPLE2", "Dynasty Warriors", now=now)

    heroes = LeagueSection(
        league_id=healthy_league.league_id,
        league_name=healthy_league.name,
        team_name="Team Berlen",
        health=run_gate(
            healthy_league.league_id,
            now=now,
            sources=_sample_sources(now, espn_ok=True),
            roster=_sample_roster_context(healthy_league),
            policy=DEFAULT_POLICY,
        ),
        action_needed=(
            DigestItem(
                headline="Start Puka Nacua over Tyler Lockett",
                detail=(
                    "Lockett is listed Questionable with a hamstring issue and was limited in "
                    "practice all week; Nacua has no injury designation."
                ),
                sources=("https://example.com/nfl-injury-report",),
                player="Tyler Lockett",
                team="SEA",
            ),
        ),
        watch=(
            DigestItem(
                headline="Monitor Christian McCaffrey's practice status Friday",
                detail=(
                    "Listed Limited on Wednesday and Thursday; Friday's report decides "
                    "Sunday's active status."
                ),
                sources=("https://example.com/nfl-injury-report",),
                player="Christian McCaffrey",
                team="SF",
            ),
        ),
        fyi=(
            DigestItem(
                headline="Bijan Robinson getting more first-team reps this week",
                detail=(
                    "A beat writer reported an increased first-team snap share in practice, "
                    "per the team's own site."
                ),
                sources=("https://example.com/team-site/practice-notes",),
                player="Bijan Robinson",
                team="ATL",
            ),
        ),
    )
    warriors = LeagueSection(
        league_id=degraded_league.league_id,
        league_name=degraded_league.name,
        team_name="The Algorithm",
        health=run_gate(
            degraded_league.league_id,
            now=now,
            sources=_sample_sources(now, espn_ok=False),
            roster=_sample_roster_context(degraded_league),
            policy=DEFAULT_POLICY,
        ),
        # No news source was down for this league; nothing to say beyond projections.
    )
    return Digest(generated_at=now, leagues=(heroes, warriors), note=SAMPLE_NOTE)


def build_message(digest: Digest, *, sender: str, to: str, idempotency_key: str) -> OutboundEmail:
    """Render ``digest`` and wrap it as a message ready for an :class:`EmailProvider`."""
    html, text = render_digest(digest)
    return OutboundEmail(
        sender=sender,
        to=to,
        subject=subject_line(digest),
        html=html,
        text=text,
        idempotency_key=idempotency_key,
    )


# -- sample data -------------------------------------------------------------------------------


def _sample_league(league_id: str, name: str, *, now: datetime) -> League:
    return League(
        league_id=league_id,
        name=name,
        season=str(now.year),
        status="in_season",
        total_rosters=1,
        roster_positions=["QB", "RB", "WR", "TE", "FLEX", "DEF", "BN", "BN"],
    )


def _sample_roster_context(league: League) -> RosterContext:
    players = {
        "1": Player(player_id="1", full_name="Puka Nacua", position="WR", team="LAR"),
        "2": Player(player_id="2", full_name="Christian McCaffrey", position="RB", team="SF"),
        "3": Player(player_id="3", full_name="Bijan Robinson", position="RB", team="ATL"),
        "4": Player(player_id="4", full_name="Tyler Lockett", position="WR", team="SEA"),
        "5": Player(player_id="5", full_name="Sam LaPorta", position="TE", team="DET"),
        "6": Player(player_id="6", full_name="Justin Herbert", position="QB", team="LAC"),
        "SF": Player(
            player_id="SF", first_name="San Francisco", last_name="49ers", position="DEF", team="SF"
        ),
    }
    roster = Roster(
        roster_id=1,
        league_id=league.league_id,
        owner_id="sample-owner",
        starters=["6", "2", "3", "1", "5", "SF"],
        players=list(players),
    )
    return RosterContext(league=league, rosters=[roster], players=players, roster_id=1)


def _sample_sources(now: datetime, *, espn_ok: bool) -> list[SourceIngest]:
    fresh = now
    sources = [
        SourceIngest(SLEEPER_LEAGUE, as_of=fresh, parsed=1),
        SourceIngest(SLEEPER_ROSTERS, as_of=fresh, parsed=1),
        SourceIngest(SLEEPER_PLAYERS, as_of=fresh, parsed=7),
        SourceIngest(SLEEPER_INJURIES, as_of=fresh, parsed=0),
        SourceIngest(NFL_INJURY_REPORT, as_of=fresh, parsed=12),
    ]
    if espn_ok:
        sources.append(SourceIngest("rss:ESPN NFL", as_of=fresh, parsed=8))
    else:
        sources.append(SourceIngest("rss:ESPN NFL", error="HTTP 503 (gave up after 4 attempts)"))
    return sources
