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
uv run ffa import-projections                # import consensus CSVs dropped in data/projections/
uv run ffa compute-variance                  # estimate outcome spread from nflverse actuals
uv run ffa simulate                          # deterministic lineup/matchup simulation
uv run ffa advise                            # generate recommendations
uv run ffa send-email --dry-run              # render the digest (not yet wired to real recommendations)
uv run ffa email-test --dry-run              # send a sample digest, to preview the templates
uv run ffa daily --dry-run                   # ingest, gate, research fan-out + Editor, email
uv run ffa bye-grid                          # your roster week by week: byes, injuries, points short
uv run ffa orchestrate --trigger morning --dry-run  # today's job: daily/waiver prep/lock reminder/recap
uv run ffa orchestrate --trigger poll --dry-run     # game day: T-90 pre-kickoff (+backup), live leverage
uv run ffa orchestrate --no-skeptic --dry-run       # the same, without the Skeptic's review (backtesting)
uv run ffa orchestrate --trade-sim --dry-run        # Thursday: add simulated acceptance odds (prototype)
uv run ffa status                                   # last run per job, health, today's spend (no network)
uv run ffa backtest --weeks 1-14                    # replay last season: you vs baseline vs agents
uv run ffa backtest --variants actual,baseline      # the free half (no model calls)
uv run ffa healthcheck-test --fail           # ping Healthchecks.io directly, to test alerting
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

## Projections, scoring, and spread

Weekly projections always come from an external consensus source — never built in-house
(CLAUDE.md rule 2). Drop a consensus export in `data/projections/` (columns documented in
`data/projections/README.md`) and import it:

```bash
uv run ffa import-projections                  # scans PROJECTIONS_DIR, matches to Sleeper players
uv run ffa import-projections --source f.csv   # import one specific file instead
uv run ffa import-projections --show-unmatched # rows that couldn't be tied to a player
```

Fantasy points are always computed in code from a league's real `scoring_settings`
(`ffa.sim.scoring`), never estimated by an agent. `ffa compute-variance` estimates how much a
player's actual weekly output tends to swing around his own recent average, from nflverse's
real historical stats, pooled by position and role and stored per league:

```bash
uv run ffa compute-variance --league-id 123456789012345678
```

This is a proxy for how wrong a projection tends to be, not a projection itself: it only
widens or narrows the range a simulator samples around an externally-sourced mean, and never
predicts what a player will do (CLAUDE.md rule 2, and `ffa.sim.variance`'s own docstring).

## Simulation

`ffa.sim` (numpy-vectorized: a full `n=10,000` matchup simulation runs in milliseconds, not
seconds) models each player as a distribution — an external projection's mean, widened by an
empirical bootstrap of `ffa.sim.variance`'s pooled residuals — and simulates from there:

```python
from ffa.sim.distributions import PlayerOutcome
from ffa.sim.simulate import simulate_matchup
from ffa.sim.lineup import RosterCandidate, optimize_lineup

result = simulate_matchup(my_lineup, opp_lineup, n=10_000)
print(result.win_probability, result.my_percentiles)

lineup = optimize_lineup(roster, league.starter_slots, objective="win_prob", opponent=opp_lineup)
```

See CLAUDE.md's "Simulation" section for why an empirical bootstrap over a parametric family,
how live (mid-week) conditioning works, why `objective="ev"` is exact but `"win_prob"` is a
documented local search, and where correlation (QB/WR stacks) would need to plug in — none of
it is built in-house here (rule 2), and none of it is wired into a CLI command yet.

## Automation (GitHub Actions)

`.github/workflows/daily.yml` runs `ffa orchestrate --trigger morning` on a schedule, which
picks the day's job (daily; Tuesday waiver prep with ranked claims, FAAB bids, QB/DEF/K
streams, and bye-week heads-ups three weeks out and reminders the week before; Wednesday roster
audit, a prioritized weakness report with a fix for each; Thursday trade ideas scored on
FantasyCalc values with ready-to-send message drafts, never offering anyone in
`UNTOUCHABLE_PLAYERS`; a lock reminder Wednesday through Friday; Monday recap);
`daily-backup.yml` runs it again two hours later, but only for a league whose primary run today
didn't record success (see `--skip-if-succeeded-today` below). `poll.yml` runs
`ffa orchestrate --trigger poll` every 3 hours (the transaction watch: notable drops, rival trades
and claims, a rival claiming your waiver target, standings moves, trade deadline countdowns — pushed,
then listed in the next morning email) and every 15 minutes through Sunday and Monday night: the Sunday
pre-kickoff run at T-90 for each kickoff slate (ntfy push plus email), its backup 30 minutes
later if it didn't succeed, and live leverage when `LIVE_LEVERAGE=true`. All are ordinary GitHub
Actions cron jobs — no server to run yourself. Add `NTFY_TOPIC` (and optionally `NTFY_TOKEN`,
`LIVE_LEVERAGE`) as repository secrets for pushes.

**Projections on Actions.** The lineup steps read `PROJECTIONS_DIR` (default
`data/projections/`) from the checkout, so commit each week's CSVs there and delete last
week's: every CSV in the directory is read as the current week's. Without them, each league's
section says the lineup wasn't checked.

**Daylight saving.** GitHub Actions cron is UTC-only, so each workflow schedules *two* UTC
times a DST-shift apart (e.g. 11:00 and 12:00 UTC for a 7:00am `America/New_York` target) and
fires every day at both. `ffa daily --if-local-time 07:00` (`src/ffa/jobs/schedule_gate.py`)
checks the real local time against `TIMEZONE` at run time and exits immediately — no Sleeper
call, no email, no Healthchecks.io ping — on whichever firing isn't the actual target today. If
you change `TIMEZONE`, update the `cron:` lines in both workflow files to match.

**State persistence.** GitHub Actions runners are ephemeral: nothing on disk survives between
runs, but `ffa`'s SQLite store (`StateStore`) remembers which alerts were already sent and each
run's history — losing it means alerts get re-sent, not just a lost log. Each workflow run
checks out `ffa.sqlite` from a dedicated `state` branch before running and commits the updated
file back to that branch afterward (`peaceiris/actions-gh-pages`), even if the run failed. Both
workflows share one `concurrency` group so they never race to push state at the same time. This
is git-as-a-database: fine for one user's daily file, but if you ever see push conflicts on the
`state` branch, that's the concurrency group not being enough — check for overlapping manual
(`workflow_dispatch`) runs. The `state` branch will accumulate a commit a day; that's expected,
and safe to squash or delete-and-recreate at any time (it holds no history you need — only the
current `ffa.sqlite`).

**Healthchecks.io.** Set `HEALTHCHECK_URL` (a [Healthchecks.io](https://healthchecks.io) check's
ping URL) as a repo secret. `ffa daily` pings it on success and pings `<url>/fail` on failure
(including an unhandled error); configure the check's schedule and grace period in
Healthchecks.io itself so it alerts you if a ping doesn't arrive at all — that's what catches a
GitHub Actions outage or a crash the code never gets to handle.

**Required repo secrets** (Settings → Secrets and variables → Actions): everything in
`.env.example` that isn't optional — `SLEEPER_USERNAME`, `SLEEPER_LEAGUE_IDS`,
`ANTHROPIC_API_KEY`, `RESEND_API_KEY`, `EMAIL_TO` — plus `HEALTHCHECK_URL` and, if you don't
want the `America/New_York` default, `TIMEZONE`. The workflow needs `contents: write` to push
to the `state` branch, which the default `GITHUB_TOKEN` already has unless your org has
restricted workflow permissions repo-wide.

**Testing the alert path.** To confirm a failure actually reaches you, without touching
Sleeper, email, or real state:

```bash
uv run ffa healthcheck-test --fail     # pings <HEALTHCHECK_URL>/fail directly
```

Then check Healthchecks.io shows the check as down and that you get notified. You can also run
either workflow by hand from the Actions tab (`workflow_dispatch`, defaults to `--dry-run`) to
exercise the full pipeline, or temporarily break a secret (e.g. `ANTHROPIC_API_KEY`) and trigger
`daily.yml` to confirm a real pipeline failure also pings `/fail` and alerts you end to end.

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

The transaction watch logs a warning for any transaction whose status is neither
`complete` nor `failed` ("possibly a pending proposal"), so a live league can surface
the answer on its own. If a proposal shows up with a status other than `complete` or `failed`, it is
exposed (and `Transaction.status` already accepts any string). If not, treat
trade proposals as invisible to this system and keep checking them by hand.

## Status

Sleeper client, news ingestion, the ingest health gate, the News & Injury and Editor agents,
email delivery, and `ffa daily` are wired end to end. `import-projections` (CSV, matched to
Sleeper players) and `compute-variance` (spread estimation from nflverse actuals) are wired
too, but standalone — neither feeds `daily` yet. `ffa.sim.simulate`/`ffa.sim.lineup` (Monte
Carlo matchup simulation and lineup optimization) are built and tested as a library but have no
CLI command yet. `sync`, `simulate`, `advise`, and `send-email` are still placeholders;
`simulate` is what will eventually call `ffa.sim.simulate`/`ffa.sim.lineup` on real
league/roster data. `orchestrate` (see CLAUDE.md's "Orchestrator" section) runs the digest
pipeline plus each day's job — including the Matchup Scout and Lineup agent on lock-reminder and
pre-kickoff runs — and is what GitHub Actions runs, with a DST-safe gate, backup runs, and
Healthchecks.io alerting — see "Automation" above.

The discrepancy check originally planned alongside the scoring calculator (comparing an
imported projection's points against Sleeper's own) is on hold: no verified source of
Sleeper's own projected points exists in this codebase today (see the "Projections and
scoring" implementation plan/notes) — Player carries no points fields, and CLAUDE.md's own
verified Sleeper API facts never mention a projections endpoint.
