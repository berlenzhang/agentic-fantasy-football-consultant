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
uv run ffa roster                            # your roster: slot, position, team, injury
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

## Sleeper and pending trades

Nothing found so far shows that Sleeper's public API exposes trade proposals sent to
you, but it has not been ruled out:

- The official docs never mention proposals or pending transactions.
- 11 plausible endpoint paths, under both `/league/` and `/user/`, all return 404.
- Across 808 transactions in one finished league, the only statuses were `complete`
  and `failed`. A finished league has no open proposals, so this is weak evidence.
- It has not been checked against a live league with an open proposal.

To settle it for your own league, have a league mate send you a proposal, then:

```bash
curl -s https://api.sleeper.app/v1/league/<league_id>/transactions/<week> \
  | jq '[.[] | {type, status, roster_ids}]'
```

If a proposal shows up with a status other than `complete` or `failed`, it is
exposed (and `Transaction.status` already accepts any string). If not, treat
trade proposals as invisible to this system and keep checking them by hand.

## Status

Scaffold plus a Sleeper client and `ffa roster`. The other subcommands are placeholders.
