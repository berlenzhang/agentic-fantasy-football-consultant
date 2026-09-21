# ffa

A multi-agent fantasy football advisor for [Sleeper](https://sleeper.com) leagues.
It emails a daily digest of recommendations — start/sit, waivers, trades to
consider. It is **advisory only**: Sleeper's API is used read-only and every
action is taken by hand.

## How it works

Deterministic code does the math (scoring, lineup legality, roster rules, and
simulation) on top of externally sourced consensus projections. Agents layer on
the things projections don't know yet — injury news, inactives, weather, role
changes — and prioritize the options that code generated. See `CLAUDE.md` for
the full rules.

## Setup

```bash
uv sync
cp .env.example .env   # then fill it in
uv run ffa config      # verify what's loaded
```

## Commands

```bash
uv run ffa sync                              # pull league state from Sleeper
uv run ffa import-projections --source f.csv # import external consensus projections
uv run ffa simulate                          # deterministic lineup/matchup simulation
uv run ffa advise                            # generate recommendations
uv run ffa send-email --dry-run              # render the digest
uv run ffa daily                             # the full scheduled run
```

All league-scoped commands accept repeatable `--league-id` and otherwise run
against every league in `SLEEPER_LEAGUE_IDS`.

## Development

```bash
uv run pytest
uv run ruff check .
uv run mypy
```

Status: scaffold. The subcommands are placeholders.
