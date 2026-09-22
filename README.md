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
uv run ffa news                              # last 24h of news about your roster
uv run ffa sync                              # pull league state from Sleeper
uv run ffa import-projections --source f.csv # import external consensus projections
uv run ffa simulate                          # deterministic lineup/matchup simulation
uv run ffa advise                            # generate recommendations
uv run ffa send-email --dry-run              # render the digest (not yet wired to real recommendations)
uv run ffa email-test --dry-run              # send a sample digest, to preview the templates
uv run ffa daily --dry-run                   # ingest, gate, News + Editor agents, email (real, wired)
```

All league-scoped commands accept repeatable `--league-id` and otherwise run
against every league in `SLEEPER_LEAGUE_IDS`.

## Development

```bash
uv run pytest
uv run ruff check .
uv run mypy
```

## News

`ffa news` shows what was published in the last 24 hours about players on your roster: injury
fields from Sleeper, the official NFL injury report, and team, beat-writer, and league-wide RSS
feeds. Each item names its source, links to it, and shows how confident the player match is.

```bash
uv run ffa news                         # last 24h
uv run ffa news --hours 72 --summaries  # wider window, with each item's summary
uv run ffa news --show-unmatched        # items that could not be tied to a player
uv run ffa news -v                      # log sources, failures, and unmatched items
```

Sources and feeds are set in `config/news_feeds.yaml`; add your team's beat writers there.
The NFL injury report comes from a third-party copy (nflverse), because NFL.com's terms forbid
scraping: read `docs/news_sources.md` for what was checked and what to decide for yourself.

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

Sleeper client, news ingestion, the ingest health gate, the News & Injury and Editor agents,
email delivery, and `ffa daily` are wired end to end. `sync`, `import-projections`, `simulate`,
`advise`, and `send-email` are still placeholders — `daily` runs the real pipeline directly
rather than through them (see CLAUDE.md's "Daily job" section) until those commands exist too.
