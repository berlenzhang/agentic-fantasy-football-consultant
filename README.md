# ffa

A multi-agent fantasy football advisor for [Sleeper](https://sleeper.com) leagues. It emails a
daily digest (start/sit, waivers, trades) and pushes urgent alerts. **Advisory only:** Sleeper is
read-only, and every move is made by hand. Code does the math on external consensus projections;
agents add news, inactives, and weather. Rules and design: `CLAUDE.md`.

## Setup

```bash
uv sync
cp .env.example .env   # fill it in
uv run ffa config      # check what's loaded
```

## Commands

League commands take repeatable `--league-id`; otherwise they run every league in
`SLEEPER_LEAGUE_IDS`. Add `--dry-run` to write the email to `out/` instead of sending it.

```bash
uv run ffa roster                           # your roster
uv run ffa news [--hours 72] [-v]           # recent news about your players
uv run ffa import-projections                # import the CSVs in data/projections/
uv run ffa compute-variance                  # outcome spread from nflverse actuals
uv run ffa bye-grid                          # byes and injuries, week by week
uv run ffa orchestrate --trigger morning     # today's job (what Actions runs)
uv run ffa orchestrate --trigger poll        # transaction watch, Sunday pre-kickoff
uv run ffa status                            # last runs, health, today's spend
uv run ffa backtest --weeks 1-14             # replay last season
uv run ffa email-test --dry-run              # preview the email templates
uv run ffa healthcheck-test --fail           # test Healthchecks.io alerting
```

`sync`, `simulate`, `advise`, and `send-email` are placeholders.

## Weekly chore: projections

Each week, export consensus projections to `data/projections/` (rest-of-season to
`data/projections/ros/`), delete last week's, and commit: every CSV there is read as the current
week's. Columns: `data/projections/README.md`.

## GitHub Actions

- `daily.yml` (7am local, two UTC crons for DST, gated by `TIMEZONE`), `daily-backup.yml` (two
  hours later, only for leagues that didn't succeed), `poll.yml` (transaction watch, Sunday
  pre-kickoff). Changing `TIMEZONE` means updating the `cron:` lines.
- Secrets: `SLEEPER_USERNAME`, `SLEEPER_LEAGUE_IDS`, `ANTHROPIC_API_KEY`, `RESEND_API_KEY`,
  `EMAIL_TO`, `HEALTHCHECK_URL`, `TIMEZONE`, `STATE_ENCRYPTION_KEY`; optionally `NTFY_TOPIC`, `NTFY_TOKEN`,
  `LIVE_LEVERAGE`.
- State (`ffa.sqlite`: alerts sent, run history, league mates' moves) lives on the `state`
  branch as `ffa.sqlite.gpg`, encrypted with `STATE_ENCRYPTION_KEY`, decrypted and pushed back
  on every run. Losing it (or the key) re-sends old alerts.

## Pending trade proposals

No Sleeper endpoint for them has been found: none in the docs, 11 guessed paths all 404, and only
`complete`/`failed` statuses in a finished league. The transaction watch logs any other status
as a possible proposal; until one shows up, check proposals by hand.

## Development

```bash
uv run pytest && uv run ruff check . && uv run ruff format --check . && uv run mypy
```
