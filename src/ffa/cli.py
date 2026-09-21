"""The ``ffa`` command line interface.

Every subcommand is a placeholder: the scaffold defines the surface area, not
the behaviour. Commands that operate on a league take ``--league-id`` and
default to every league in ``SLEEPER_LEAGUE_IDS``.
"""

from typing import Annotated

import typer

from ffa.config import get_settings
from ffa.http import HttpError
from ffa.sleeper import SleeperClient
from ffa.sleeper.roster_view import build_roster_view, render_roster

app = typer.Typer(
    name="ffa",
    help="Fantasy football advisor for Sleeper. Advisory only: it never takes actions for you.",
    no_args_is_help=True,
)

LeagueOption = Annotated[
    list[str] | None,
    typer.Option("--league-id", help="League to act on; repeatable. Defaults to all configured."),
]


def _resolve_leagues(league_id: list[str] | None) -> list[str]:
    """Return the leagues to operate on, falling back to the configured set."""
    if league_id:
        return list(league_id)
    leagues = get_settings().league_ids
    if not leagues:
        raise typer.BadParameter(
            "No leagues configured. Set SLEEPER_LEAGUE_IDS or pass --league-id."
        )
    return leagues


def sleeper_client(*, refresh: bool = False) -> SleeperClient:
    """The live Sleeper client. A seam so tests can swap in a fixture-backed one."""
    return SleeperClient.from_settings(get_settings(), refresh=refresh)


def _todo(command: str, leagues: list[str]) -> None:
    """Report what a command would do once implemented."""
    typer.echo(f"[not implemented] {command} for league(s): {', '.join(leagues)}")


@app.command()
def config() -> None:
    """Show the resolved configuration, with secrets redacted."""
    settings = get_settings()
    typer.echo(f"sleeper_username: {settings.sleeper_username or '(unset)'}")
    typer.echo(f"league_ids:       {', '.join(settings.league_ids) or '(none)'}")
    typer.echo(f"email_to:         {settings.email_to or '(unset)'}")
    typer.echo(f"timezone:         {settings.timezone}")
    for name in ("anthropic_api_key", "resend_api_key", "healthcheck_url"):
        typer.echo(f"{name + ':':<18} {'set' if getattr(settings, name) else '(unset)'}")


@app.command()
def roster(
    league_id: LeagueOption = None,
    refresh: Annotated[
        bool, typer.Option("--refresh", help="Ignore cached responses and re-fetch.")
    ] = False,
) -> None:
    """Print your roster: position, team, injury status, and starter or bench."""
    username = get_settings().sleeper_username
    if not username:
        raise typer.BadParameter("SLEEPER_USERNAME is not set.")
    leagues = _resolve_leagues(league_id)

    failed = False
    try:
        with sleeper_client(refresh=refresh) as sleeper:
            user = sleeper.get_user(username)
            if user is None:
                typer.echo(f"error: Sleeper has no user named {username!r}.", err=True)
                raise typer.Exit(1)
            players = sleeper.get_players()
            for lid in leagues:
                league = sleeper.get_league(lid)
                mine = next(
                    (r for r in sleeper.get_rosters(lid) if r.is_owned_by(user.user_id)), None
                )
                if mine is None:
                    typer.echo(f"error: {username} has no roster in league {lid}.", err=True)
                    failed = True
                    continue
                members = {m.user_id: m for m in sleeper.get_league_users(lid)}
                me = members.get(user.user_id)
                team = (me.team_name if me else None) or user.display_name or username
                typer.echo(f"{league.name} [{lid}] · {league.season} · {team}")
                typer.echo(render_roster(build_roster_view(league, mine, players)))
                typer.echo("")
    except HttpError as exc:
        typer.echo(f"error: Sleeper request failed: {exc} ({exc.url})", err=True)
        raise typer.Exit(1) from exc
    if failed:
        raise typer.Exit(1)


@app.command()
def sync(league_id: LeagueOption = None) -> None:
    """Pull fresh league state from Sleeper into the local store."""
    _todo("sync", _resolve_leagues(league_id))


@app.command(name="import-projections")
def import_projections(
    source: Annotated[str, typer.Option(help="Path to a consensus projections CSV.")],
    week: Annotated[
        int | None, typer.Option(help="NFL week; defaults to the current week.")
    ] = None,
) -> None:
    """Import weekly consensus projections from an external source."""
    typer.echo(f"[not implemented] import-projections from {source} (week={week or 'current'})")


@app.command()
def simulate(league_id: LeagueOption = None) -> None:
    """Run the deterministic lineup and matchup simulation."""
    _todo("simulate", _resolve_leagues(league_id))


@app.command()
def advise(league_id: LeagueOption = None) -> None:
    """Generate advice: code builds the options, agents interpret and prioritize."""
    _todo("advise", _resolve_leagues(league_id))


@app.command(name="send-email")
def send_email(
    dry_run: Annotated[bool, typer.Option(help="Render the digest without sending it.")] = False,
) -> None:
    """Render and send the daily digest."""
    typer.echo(f"[not implemented] send-email (dry_run={dry_run})")


@app.command()
def daily(league_id: LeagueOption = None) -> None:
    """Run the full daily job: sync, simulate, advise, email, healthcheck ping."""
    _todo("daily", _resolve_leagues(league_id))


if __name__ == "__main__":  # pragma: no cover
    app()
