"""Application settings, loaded from the environment and a local ``.env``.

``.env`` is gitignored; ``.env.example`` documents every key.
"""

from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration.

    ``sleeper_league_ids`` is stored as the raw comma-separated string so the
    value stays readable in ``.env``; use :attr:`league_ids` to iterate.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        # A blank `KEY=` line in .env (as in .env.example) means "use the default".
        env_ignore_empty=True,
    )

    sleeper_username: str = ""
    sleeper_league_ids: str = ""

    anthropic_api_key: str = ""
    # Agents that interpret new information (CLAUDE.md agents/): a cheap model for the
    # News & Injury agent's classification, and a stronger one for the Editor agent's
    # ranking and payload writing. Both must be priced in agents/base.py's MODEL_PRICING.
    news_agent_model: str = "claude-haiku-4-5"  # also every researcher in the research fan-out
    # The research fan-out (jobs/research.py): how many researchers may call the model at once,
    # and how many top waiver targets per league get one besides my rostered players.
    research_concurrency: int = 4
    research_waiver_targets: int = 5
    editor_agent_model: str = "claude-opus-5"
    # The Lineup agent, which only picks among optimizer-generated lineups (agents/
    # lineup_agent.py). Must be priced in MODEL_PRICING like the others.
    lineup_agent_model: str = "claude-sonnet-5"
    # The Waiver agent (agents/waiver_agent.py): ranks code-valued waiver options and picks
    # a FAAB bid tier for each from code-computed dollar ranges.
    waiver_agent_model: str = "claude-sonnet-5"
    # The Roster Planner (agents/bye_agent.py): picks fixes for bye/injury weeks in the grid.
    roster_planner_model: str = "claude-sonnet-5"
    # The Skeptic (agents/skeptic.py): reviews lineup and waiver recommendations from the data
    # alone and can lower their confidence and flag a caveat. Off for backtesting without it
    # (`ffa orchestrate --no-skeptic` does the same for one run). Priced like the others.
    skeptic_enabled: bool = True
    skeptic_model: str = "claude-opus-5"
    # Close start/sit calls (jobs/close_calls.py): three independent forecasters (usage, matchup,
    # game script) on each of the Scout's close calls, agreement reported as confidence.
    forecasters_enabled: bool = True
    forecaster_model: str = "claude-sonnet-5"
    # The trade negotiation simulator (jobs/negotiation.py), a prototype and off by default: AI
    # stand-ins for each trade partner, TRADE_SIM_RUNS negotiations per Trade Analyst pick.
    trade_sim_enabled: bool = False
    trade_sim_runs: int = 5
    trade_sim_model: str = "claude-haiku-4-5"
    # The Roster Auditor (agents/auditor_agent.py): prioritizes the weekly weakness report.
    roster_auditor_model: str = "claude-sonnet-5"
    # The Trade Analyst (agents/trade_agent.py): picks and pitches code-scored trade proposals.
    trade_analyst_model: str = "claude-sonnet-5"
    # Players the Trade Analyst must never offer: comma-separated Sleeper player ids or full
    # names ("4046, Puka Nacua"). A name matching several players protects all of them.
    untouchable_players: str = ""
    # When waivers process, as the Sleeper app shows it — the API's waiver_day_of_week isn't
    # documented well enough to trust. "Wed 03:00" (in TIMEZONE) for every league, or per
    # league: "123=Wed 03:00,456=Thu 00:00". Blank: shown as "not set".
    waiver_run_time: str = ""
    # When trades lock, as the Sleeper app shows it (the API gives only a week number): a
    # "YYYY-MM-DD HH:MM" in TIMEZONE for every league, or per league "123=2026-11-18 20:00".
    # Drives the 7/3/1-day countdowns; blank means a week-only reminder.
    trade_deadline: str = ""
    # The Matchup Scout's risk posture (sim/scout.py): my win probability strictly above the
    # favorite threshold ranks lineups floor-first, strictly below the underdog threshold
    # ceiling-first, anything between by expected points.
    scout_favorite_threshold: float = 0.65
    scout_underdog_threshold: float = 0.40
    # How many ranked lineups the Lineup agent may choose among, and the win-probability gaps
    # (as fractions: 0.02 is 2 percentage points) under which two lineups are called a
    # toss-up, or a close call.
    lineup_candidates: int = 5
    lineup_toss_up_gap: float = 0.02
    lineup_close_call_gap: float = 0.05
    # Total Anthropic spend allowed per calendar day, across every league's run. Once
    # today's recorded spend reaches this, agents/base.py aborts rather than call further.
    daily_cost_cap_usd: float = 2.00
    resend_api_key: str = ""
    email_to: str = ""
    # Resend's shared test sender only delivers to the account owner's own address, which is
    # this system's case; use a verified domain to send from your own.
    email_from: str = "ffa <onboarding@resend.dev>"
    # A second provider, tried automatically when Resend fails (email/fallback.py). Postmark
    # only sends from a verified sender signature: POSTMARK_FROM, else EMAIL_FROM.
    postmark_server_token: str = ""
    postmark_from: str = ""
    healthcheck_url: str = ""
    # Thumbs up/down links in the digest publish to this ntfy topic (on NTFY_SERVER); every
    # orchestrate run collects the clicks into the store (jobs/feedback.py). Must differ from
    # NTFY_TOPIC. Empty: no feedback links.
    feedback_ntfy_topic: str = ""
    # Logs: "text" for a terminal, "json" (one object a line, with league_id/run_id/job) for
    # GitHub Actions or a log collector.
    log_format: Literal["text", "json"] = "text"
    log_level: str = "WARNING"

    # Urgent pushes (Sunday pre-kickoff, live leverage) via ntfy. On public ntfy.sh anyone who
    # knows the topic can read it: pick a long random one, or use a token on a reserved topic.
    ntfy_server: str = "https://ntfy.sh"
    ntfy_topic: str = ""
    ntfy_token: str = ""
    # Sunday/Monday: while games are on, recommend which not-yet-started starter to swap for a
    # bench player to chase a deficit (sim/leverage.py). Off unless turned on.
    live_leverage: bool = False

    timezone: str = Field(default="America/New_York")

    # Where HTTP response caches live; safe to delete at any time.
    cache_dir: Path = Field(default_factory=lambda: Path.home() / ".cache" / "ffa")

    # The YAML file choosing news sources and RSS feeds (see config/news_feeds.yaml).
    news_feeds_file: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[2] / "config" / "news_feeds.yaml"
    )

    # Where hand-dropped consensus projection CSVs live (see data/projections/README.md).
    # Repo-relative like news_feeds_file, and distinct from data_dir: that one is the SQLite
    # state store's home, unrelated to this repo-local content directory.
    projections_dir: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[2] / "data" / "projections"
    )

    # Where durable state lives (the SQLite store). Unlike the cache this is NOT safe
    # to delete: it remembers which alerts were sent and what each run did.
    data_dir: Path = Field(default_factory=lambda: Path.home() / ".local" / "share" / "ffa")

    # Rest-of-season consensus projection CSVs (stat totals from this week through the end of
    # the season), for waiver values. Same columns as the weekly ones.
    ros_projections_dir: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[2] / "data" / "projections" / "ros"
    )

    # Risk tolerance and untouchable players, per league (see config/preferences.yaml).
    preferences_file: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[2] / "config" / "preferences.yaml"
    )

    @field_validator(
        "cache_dir",
        "data_dir",
        "news_feeds_file",
        "projections_dir",
        "ros_projections_dir",
        "preferences_file",
    )
    @classmethod
    def _expand_home(cls, value: Path) -> Path:
        return value.expanduser()

    @property
    def state_db_path(self) -> Path:
        return self.data_dir / "ffa.sqlite"

    def waiver_run_time_for(self, league_id: str) -> str | None:
        """This league's WAIVER_RUN_TIME: its own entry, else the unkeyed one, else None."""
        return _per_league(self.waiver_run_time, league_id)

    def trade_deadline_for(self, league_id: str) -> datetime | None:
        """This league's TRADE_DEADLINE as a timezone-aware moment, or None when unset.
        Raises ``ValueError`` for a value that isn't "YYYY-MM-DD HH:MM"."""
        raw = _per_league(self.trade_deadline, league_id)
        if raw is None:
            return None
        try:
            moment = datetime.strptime(raw, "%Y-%m-%d %H:%M")
        except ValueError as exc:
            raise ValueError(f"TRADE_DEADLINE {raw!r} is not YYYY-MM-DD HH:MM") from exc
        return moment.replace(tzinfo=ZoneInfo(self.timezone))

    @property
    def league_ids(self) -> list[str]:
        """Configured league ids, in the order they were listed."""
        return [part.strip() for part in self.sleeper_league_ids.split(",") if part.strip()]


def _per_league(raw: str, league_id: str) -> str | None:
    """A setting that is one value for every league, or ``id=value`` pairs (comma-separated),
    or both: the league's own entry wins over the unkeyed one."""
    default = None
    for part in raw.split(","):
        key, sep, value = part.partition("=")
        if not sep:
            default = key.strip() or default
        elif key.strip() == league_id:
            return value.strip() or None
    return default


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings, read once."""
    return Settings()
