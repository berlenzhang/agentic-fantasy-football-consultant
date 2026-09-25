# ffa — multi-agent fantasy football advisor

A daily email advisor for my Sleeper leagues. Sleeper's API is read-only here:
the system **only recommends**. Every roster move, waiver claim, and trade is
executed by me, by hand. Nothing in this repo should ever try to act on a league.

## Layout

```
src/ffa/
  sleeper/   read-only Sleeper API client
  data/      external ingest: news adapters and matching (projections, weather to come)
  store/     SQLite state (runs, alerts sent, snapshots, recommendations), keyed by league_id
  sim/       deterministic math: scoring, roster rules, lineup legality, simulation
  agents/    agents that interpret information and prioritize
  validate/  guardrails on agent output
  email/     digest rendering and delivery
  push/      urgent phone notifications (ntfy)
  jobs/      scheduled pipelines and healthchecks
```

Outside the package: `config/` (user-edited settings, e.g. `news_feeds.yaml`), `docs/` (what
was checked about external sources: `news_sources.md`), `scripts/` (manual fixture recorders),
and `tests/`.

## Rules

These are not style preferences. They define what the system is.

### 1. Division of labor

Deterministic code does **all** the math — scoring, simulation, roster rules,
lineup legality — on top of externally sourced projections.

Agents only interpret new information and prioritize. Agents never:
- do arithmetic,
- apply scoring or roster rules,
- choose from anything other than code-generated options.

If an agent needs a number, code computes it and passes it in. If an agent needs
a set of choices, code enumerates the legal ones first and the agent picks among
them.

### 2. Projections are never built in-house

Weekly projections always come from an external consensus source — a CSV import
or a licensed/permitted provider. **Do not build a custom projection model.**

Code may model uncertainty *around* a projection (variance, distributions,
correlation, simulation), but it never replaces the projection itself.

### 3. Agents add value only where they have information the projections lack

That means: news, inactives, weather, role changes, beat-writer reports.

If an agent has nothing new, it must say **"no change from projections"** rather
than invent a reason to deviate. A confident-sounding rationale built out of
nothing is worse than silence.

### 4. Every claim is sourced

Agents never state a stat or fact that didn't come from a tool result, and every
claim cites its source. Unsourced claims are a validation failure, not a
stylistic nit — `validate/` enforces this.

### 5. Everything is keyed by `league_id`

Multi-league is the default, not a later feature. Storage, caches, config,
simulation output, agent runs, and digest sections are all per-league. No
module-level "current league" state.

### 6. Every external call goes through a client

Timeouts, retries, and caching — no bare `httpx.get`, no exceptions. This covers
Sleeper, projections, news, weather, Anthropic, and Resend.

New clients wrap `ffa.http.HttpClient`, which supplies timeouts, retry with
backoff, a request throttle, and a disk cache (`ffa.cache.DiskCache`). Give each
endpoint an explicit `ttl`; pass `stale_if_error=True` only for data that changes
slowly enough that an old copy beats a failed run (never rosters or news).

### 7. Run tests and ruff before finishing any task

```
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy      # also expected to pass
```

## Sleeper API facts

Verified against the live API, not just the docs (`src/ffa/sleeper/`):

- Read-only. Limit is ~1000 requests/minute; `SleeperClient` throttles itself to 2/second.
- `/players/nfl` is ~2.5MB gzipped (~12k entries) and should be fetched at most once
  a day; it is cached for 24h and served stale if Sleeper is down. The one exception: the Sunday
  pre-kickoff run re-pulls it (a few times a Sunday), so an inactive reads as Out.
- An unknown *user* is HTTP 200 with a JSON `null`; an unknown *league* is a 404.
  404 bodies are HTML or `null`: never parse an error body.
- Responses are wider and nullier than the docs show: list/dict fields arrive as
  `null` (models normalize them), and `/user` includes many extra fields (ignored,
  and never stored). The docs' `username` on league users is absent in practice.
- Team defenses are players whose id is the team code (`"CLE"`); they have no `full_name`.
- The transactions `round` path parameter is the NFL week.
- `gsis_id` (the NFL's id) is filled in for only about 20% of active fantasy players, so it
  cannot be the way to join another source's players to Sleeper's; match on name and team.
- `news_updated` is a per-player timestamp in epoch milliseconds: when Sleeper last touched
  that player's news, not necessarily when an injury changed.
- `active` and `status` mean nothing for a player with no `team` (a retired quarterback is
  still "Active"). Index players that have a team, plus your own roster.
- Other sources spell teams differently: nflverse says `LA` where Sleeper says `LAR`, and
  Sleeper itself still carries `OAK` on old players. Normalize with `data/teams.py`.
- `injury_status` includes values beyond Out/Doubtful/Questionable (`IR`, `PUP`, `Sus`, `NA`).
  Show them as given; the meaning of `NA` is not documented.
- No endpoint for pending trade proposals has been found. See the README before
  building anything that assumes one exists.

## State store

`ffa.store.StateStore` is durable state in SQLite at `Settings.state_db_path`
(`DATA_DIR`, default `~/.local/share/ffa/ffa.sqlite`). It is **not** the cache: deleting it
forgets which alerts were sent, so the next run re-sends them.

- Schema changes are new files in `src/ffa/store/migrations/`, named `NNNN_name.sql`, with
  no gaps. **Never edit a migration that has been applied anywhere**; the runner refuses
  it (checksum) and refuses databases written by newer code. There are no downgrades.
- Every table needs a `NOT NULL league_id` (rule 5). A test inspects the schema and fails
  if one is missing. Runs are per league: a daily job over three leagues records three runs.
- Dedupe alerts with `already_sent` / `mark_sent`, using a key that says when two alerts
  are "the same" (`f"injury:{player_id}:{status}:{week}"`). To claim before sending, call
  `mark_sent` first and `unmark_sent` if the send fails.
- The transaction watch's tables (migration 0004): `transactions` (every Sleeper transaction seen,
  keyed by its id), `manager_tendencies` (per-roster metrics, appended only when they change; the
  Trade Analyst's input), and `watch_alerts` (pushed alerts the next morning email still owes a
  mention). Standings history reuses `roster_snapshots`, saved when a record changes.
- `save_recommendation` records an agent's sources and confidence but does not judge them;
  citation checks belong in `validate/` (rule 4).
- `log_rejection` / `rejections_for_run` (`output_rejections`, migration 0003) record every
  recommendation `validate/output.py` refused: one row per rejected attempt, with the payload and
  the broken rules.

## News

`ffa.data` turns injuries and articles into `NewsItem`s (`player_id, source, url, published_at,
headline, summary, fetched_at`, plus the match confidence). Sources: Sleeper's injury fields, the
NFL injury report via nflverse, and RSS feeds listed in `config/news_feeds.yaml`.

- A `NewsItem` is the only thing an agent may cite for a news claim (rule 4). Agents do not match
  names to players; `data/matching.py` does, deterministically.
- **Check before adding a source.** Read its `robots.txt` and its terms of use, record both in
  `docs/news_sources.md`, and never fetch a site whose terms forbid it. **nfl.com is off limits**
  (terms section 1.3 forbids systematic retrieval), robots.txt is only the first check.
- Fetch web pages and feeds only through a client with `guard=RobotsGate(...).check`, redirects
  included. A `robots.txt` that cannot be read means "do not fetch".
- Keep publishers' headlines, summaries, and URLs as published, and always show the source and link.
- Items the matcher cannot place are logged on `ffa.news.unmatched` and kept in the report; never
  drop them silently. One failing source must never stop the others (`collect_news` isolates it and
  reports it as a degraded flag).
- News is the one thing not stored per league (rule 5): items describe players and teams, so they
  are collected once and filtered to each league's roster only when shown. Anything that persists
  news for later, or hands it to an agent, must attach the `league_id` at that point.
- `ffa news` shows items from the last 24h about your roster; `--show-unmatched` and `-v` show the rest.

## Projections and scoring

`ffa.data.projections` defines the shared shapes: `ProjectionSource` (a `Protocol`,
`fetch(*, season, week) -> ProjectionBatch`), `StatLine` (raw offensive skill-position stat
categories — never a fantasy-point total; rule 2 needs the full line, not just a number, so
`sim.scoring` can apply any league's own rules to it), and `ProjectedStatLine`.

- `ffa.data.csv_projections` is the only source so far: it scans `PROJECTIONS_DIR`
  (`data/projections/`; see that directory's `README.md` for the expected columns) for
  hand-dropped consensus CSVs. No scraper or paid API — CSV only, ask before adding either.
- Column-validated with `validate.gate.parse_leniently`; a row matched to a Sleeper player via
  `Matcher.match_hints` (`data/matching.py`) that can't be placed is kept and logged on
  `ffa.projections.unmatched`, never dropped, same as news.
- `ffa.sim.scoring.score(stats, scoring_settings, *, position=None)` is the deterministic
  scorer (rule 1): it applies a league's real `scoring_settings` to a stat line. Sleeper
  documents none of those keys anywhere; the ones this module knows were confirmed live
  against Sleeper's own public demo league, not guessed. A key it doesn't know is never
  silently ignored — `unsupported_keys()` names it.
- `ffa.data.nflverse_stats` fetches actual (never projected) weekly stat lines from
  nflverse's `stats_player` GitHub release (`stats_player_week_<season>.csv`; the old
  `player_stats` release stopped before 2025), the same route `nflverse_injuries.py` uses (same
  repo, same avoidance of the robots-disallowed `/releases/download/` URL). Each row keeps its
  `team` and `opponent` (for schedule strength).
- `ffa.sim.variance` estimates outcome spread from those actuals: dispersion of a player's own
  weekly points around his own trailing average, pooled by position/tier/RB-role (a documented
  heuristic, not a derived fact) and stored per league (`store/migrations/0002_...sql`,
  `StateStore.save_distribution_params`/`latest_distribution_params`) because spread of
  *fantasy points* depends on the league's own scoring. A proxy for projection error, not a
  measurement of it — it never touches a projection's mean, only how wide a range a simulator
  should sample around one (rule 2).
- Weekly CSVs may also carry `K` and `DEF` rows with only `proj_pts` (matched by team for DEF,
  `Matcher.match_defense`); those totals are the source's own, never re-scored.
  Rest-of-season CSVs live in `ROS_PROJECTIONS_DIR` (`data/projections/ros/`): stat totals from
  this week on, for waiver values only.
- `ffa import-projections` and `ffa compute-variance` are the CLI entry points. Neither is
  wired into `jobs/daily.py` yet; `simulate` (what will consume scored projections and spread
  together) is still `[not implemented]`.

## Simulation

`ffa.sim` models each player as a distribution, not a point estimate, and simulates matchups
and lineups over it — numpy underneath, vectorized per player so `simulate_matchup` runs in
well under a second for `n=10,000`, not per simulation.

- `ffa.sim.distributions.PlayerOutcome(player_id, mean, residuals, actual_points)`: `mean`
  always comes from an external projection (rule 2, restated in this module's own docstring,
  which also justifies the choice below and says exactly where correlation — QB/WR stacks —
  would need to plug in). `residuals` is an empirical bootstrap pool, not a parametric family
  (Normal/Log-Normal): fantasy scoring is right-skewed in a way that varies by position/tier/
  role, which `sim.variance` already pools separately rather than assuming one shape. Empty
  `residuals` degenerates to a zero-variance point estimate — a safe fallback, not a claim of
  certainty. `actual_points`, when set, means the player already played: used exactly, with no
  sampling — this is what makes live (mid-week) conditioning and pre-game projection the same
  code path, not two.
- `sim.variance`'s stored `payload` carries the raw pooled `residuals` list (not just the
  summary stats described above), specifically so this module can bootstrap from it directly.
- `ffa.sim.simulate.simulate_matchup(my_lineup, opp_lineup, *, n=10_000,
  points_already_scored=PointsAlreadyScored(mine=, opponent=))` returns win/tie/lose
  probabilities and each side's score percentiles. Live conditioning is `points_already_scored`
  (a flat amount for anything not modeled per player, e.g. DEF/K) plus passing only the
  players still left to play — the same function serves both a full-week projection and a
  Sunday-afternoon in-progress one.
- `ffa.sim.lineup.optimize_lineup(roster, slots, *, objective, opponent=None)` picks starters
  under real Sleeper `roster_positions` (`FLEX`/`SUPER_FLEX`/`WRRB_FLEX`/`REC_FLEX`
  eligibility, extend `_FLEX_ELIGIBILITY` for others), respecting `available` (byes/inactives —
  sourced by the caller, not this module, per rule 1) and `locked` (already-started) players.
  `objective="ev"` is exact: it's matroid greedy plus augmenting-path bipartite matching
  (Kuhn's algorithm), not a naive per-slot greedy, because overlapping flex eligibility
  (`WRRB_FLEX`/`REC_FLEX` competing for the same players) can make a naive greedy's immediate
  slot commitment provably suboptimal — see `_max_value_assignment`'s docstring and
  `tests/test_lineup.py`'s hand-checked case. `objective="win_prob"` is **not** exact — win
  probability isn't separable per slot — and is a documented local search (hill-climb from the
  EV-optimal seed, swapping starters for eligible bench alternatives while it keeps improving).
- `ffa.sim.calibration.calibration_curve(predicted_win_probability, won)` is for backtesting,
  not today's pipeline: a reliability curve plus Brier score, to check later whether real
  completed weeks' outcomes actually landed the way `simulate_matchup` said they would.
- `ffa.sim.scout.scout_matchup` is the **Matchup Scout** — deterministic code, not an agent
  (prediction, simulation, and thresholds are all rule 1 math). It predicts the opponent's lineup
  from their Sleeper `Matchup` (their set starters, with empty/unavailable/unprojected slots
  filled from their bench — an assumption of an attentive opponent, reported in
  `opponent_substitutions`), and picks the risk posture from *my EV-optimal* lineup's win
  probability: above `SCOUT_FAVORITE_THRESHOLD` (0.65) `floor`, below `SCOUT_UNDERDOG_THRESHOLD`
  (0.40) `ceiling`, else `ev`. It ranks legal lineups (`sim.lineup.enumerate_lineups`: up to two
  swaps from the EV optimum) by the posture's metric (p10 / p90 / expected points), every one
  scored on the **same** draws (`sample_columns`, common random numbers) so small win-probability
  gaps are real; `close_calls` labels gaps under `LINEUP_TOSS_UP_GAP`/`LINEUP_CLOSE_CALL_GAP`.
  `cover=` guarantees a candidate that flips each named player's status (a late scratch's
  replacement lineup can rank below the top `LINEUP_CANDIDATES` on projections alone).
  Positions outside `StatLine` (DEF, K) are kept as set and count zero on both sides
  (`unmodeled`); a skill player with no projection counts zero (`unprojected`).
- None of this is wired into a CLI command or `jobs/daily.py` yet — `simulate`/`advise` are the
  eventual callers, still `[not implemented]`.

## Health gate

`validate/gate.py` runs after ingestion and before any agent. Ingestion describes each source
(`SourceIngest`: when the data was current, fetch error, parsed and rejected record counts) and hands
over the Sleeper data (`RosterContext`); `run_gate` returns a per-league `HealthReport` marking each
source healthy, degraded, or failed, with reasons.

- Checks: freshness (per-source max age in `DEFAULT_POLICY`), schema (rejected records; count them
  with `parse_leniently` rather than letting one bad record raise), sanity (roster sizes against the
  league, every starter has a name, position, and team).
- Degraded sources are still usable; failed ones are not, and `FALLBACKS` says what replaces them. A
  dead feed falls back to injury statuses; a failed Sleeper source is `blocking`: no agent runs for
  that league. `report.news_available` false means agents say "no change from projections" (rule 3).
- The gate fails closed: a required Sleeper source that was never ingested is failed, not absent.
- Any new source needs an entry in `FALLBACKS` and, if it can go stale, in `DEFAULT_POLICY`.

## Email

`email/provider.py` defines `EmailProvider` (`send`, `close`) and the `OutboundEmail` it takes,
so delivery can be swapped or backed up by a second provider later without touching the digest
itself. `email/resend.py` is the live provider, over `HttpClient` like every other integration
(rule 6); `email/dryrun.py` (`FileProvider`) writes the same message to `.html`/`.txt` files
under `out/` instead, so "don't send it" is a provider swap, not a different code path.

- `email/content.py` holds the digest itself (`Digest`, `LeagueSection`, `DigestItem`) and the
  pure functions that phrase it: `headline` (the one-line "Do this" / "No action needed",
  counted from `action_needed` items across leagues), `status_line` (from a league's
  `HealthReport`), `subject_line`. This is code choosing wording from a count, per rule 1 — not
  an agent's job. `DigestItem` refuses to exist without a source (rule 4).
- `email/templates/` (Jinja2) renders `Digest` to HTML and text; `email/render.py` is the one
  environment both go through. Autoescaping is on for the HTML templates and off for the text
  ones, decided by filename (`*.html.jinja` vs `*.txt.jinja`) — never escape by hand in a
  template. `keep_trailing_newline=True` is required: Jinja's default silently drops the last
  line of every included partial, which glues list items together.
- `email/digest.py` has `build_message` (renders a `Digest` into an `OutboundEmail`) and
  `sample_digest`, hand-written example content used only by `ffa email-test` to prove the
  templates and providers work end to end, independent of any agent or the store.
- `jobs/daily.py` builds the real `Digest` the Editor agent produces (see below); `send-email`
  and `advise` stay `[not implemented]` — `ffa daily` is the one wired path to a real send.

## Agents

`agents/base.py` is the only thing in this package that talks to Anthropic. `AgentClient.
structured()` sends one request, forces it through a single tool call shaped like the caller's
pydantic model (`strict: true`, `tool_choice` pinned to it), and validates the tool's `input`
against that model itself — this is what "tool use" and "pydantic-validated structured output"
mean here: one mechanism, not two. No multi-turn tool loop: nothing in this package fetches live
data (code fetches, agents interpret — rule 1), so every call is one request, one validated
answer, one repair retry on a validation failure before it raises `AgentError`.

- Every schema an agent sends is flat, parallel arrays (`item_ids`, `actions`, `reasons`, ...),
  never a nested list of objects — deliberately, so the JSON schema Anthropic sees is exactly
  the flat shape their docs demonstrate. An `extra_check` callback on `structured()` catches
  what pydantic alone can't (e.g. "every item id was covered exactly once") through the same
  retry path.
- Cost: `MODEL_PRICING` prices every model an agent is allowed to use; pointing `NEWS_AGENT_MODEL`
  / `EDITOR_AGENT_MODEL` at an unpriced model is refused before any call. `CostCapExceeded` (an
  `AgentError`) fires before a call once `AgentClient.spent_usd` — seeded from
  `StateStore.spend_since` at construction — reaches `DAILY_COST_CAP_USD`; because the cap is a
  property of the client, not any one call, hitting it mid-run makes every remaining call in that
  run fail the same way, which is what "aborts the run" means in practice.
- `agents/news_agent.py` (`classify_news`) turns roster-matched `NewsItem`s into `act_now` /
  `monitor` / `ignore` with a reason, using roster context (starter/bench, position, team) code
  already computed. The citation on the result is always the input `NewsItem`'s own
  `source`/`url` (rule 4) — never the model's echo of it. Empty input, no call: rule 3, silence
  over invention.
- `agents/editor.py` (`edit_digest`) only ever sees `act_now`/`monitor` items — code maps that
  action straight to an email section, a fixed rule kept out of the model's hands (rule 1). What
  the Editor decides is order (`rank`) and the headline/detail text, grounded only in the item
  and the News agent's own reason.
- `agents/lineup_agent.py` (`recommend_lineup`) chooses among the Scout's candidates and nothing
  else: it answers with a candidate number plus that candidate's starter ids, and
  `validate/lineup.py` rejects anything that isn't exactly one candidate (an edit, an unoffered
  player, an illegal lineup) through the usual single repair retry. Keeping candidate 0 is
  `no_change_from_projections` with no evidence and code's fixed rationale; any other pick is
  `deviates_from_optimizer` and must cite an `agents/evidence.py` `Evidence` item (news via
  `Evidence.from_news`, inactives, weather — each carrying its own source/URL) about a player
  that pick actually changes. No evidence touching any candidate's swap: no call at all. Win
  probabilities, close calls, and the toss-up wording on the result are all the Scout's.
- `validate/output.py` is the last gate before the Editor, and `approve_lineup` is the only way a
  lineup reaches it (as an `ApprovedLineup`). It checks the pick against the league as it is now:
  on my active roster (or added in the same recommendation), slot-eligible (`fantasy_positions`
  count), not on bye, locked players unmoved, adds still free agents, no Out/IR/PUP/Sus/teamless
  starter unless named in the recommendation's `flagged_starters`, no duplicates. Byes and locks
  come from the caller: there is no schedule source yet. A rejection is logged in the store and
  retried once with the message (`recommend_lineup(feedback=...)`); a second rejection, an agent
  failure, or a rejected no-call pick falls back to `fallback_lineup` (best by projected points
  under the same rules, ties to current starters), which is validated too — `FallbackInvalid` if
  even that fails, rather than sending a bad lineup.

## Daily job

`jobs/daily.py`'s `run_daily` is what `ffa daily` calls: ingest each configured league, gate it,
run the agents above, and send one email covering every league that had anything to check. A
league whose Sleeper data is unusable (`HealthReport.blocked`) is skipped entirely — recorded as
a failed run, never emailed, because the gate already said there is nothing safe to recommend.

- **Nothing matters**: if nothing survives to `act_now`/`monitor`, that league's digest sections
  are just empty — `email/content.py`'s existing "No change from projections." / "No action
  needed today" is the all-clear, not a separate code path.
- **An LLM call fails** (a bad response, the SDK giving up, or `CostCapExceeded`): the league
  still gets a section — its `HealthReport` status line is entirely deterministic — with
  `LeagueSection.agent_note` explaining the classifier didn't run today. Never a fabricated
  substitute for what it would have said, and never nothing sent.
- **Dedupe**: only news the News agent kept is checked against `alerts_sent`, keyed by player and
  the article's own URL (`f"news:{player_id}:{url}"`) — claimed with `mark_sent` before the send
  and rolled back with `unmark_sent` if it fails, per the store's documented contract.

## Orchestrator

`ffa orchestrate --trigger morning|poll` is what GitHub Actions runs. `jobs/orchestrator.py` is pure
planning over `now`, `/state/nfl` (season, and whether it's the regular season or playoffs), and the
nflverse schedule (`data/schedule.py`: kickoffs in Eastern time, roofs, venues, byes, locks); the week
comes from the schedule, not `/state/nfl`. A `Plan` names its job, its steps, and so which agents run.

- **morning** (`daily.yml`, 7am local): daily (News + Editor); Tuesday `waiver_prep` (+ ranked
  waiver claims with FAAB bids and QB/DEF/K streams; see "Waivers"; + bye-week heads-ups and
  reminders; see "Bye and injury planning"); Wednesday `roster_audit` (the lock reminder plus the
  weekly roster audit; see "Roster audit"); Thursday `trade_ideas` (the lock reminder plus trade
  proposals; see "Trade ideas"); Friday `lock_reminder` (+ Matchup Scout and
  Lineup agent, + which of your players lock before Sunday); Monday `monday_recap` (+ the week's score
  and who's left). Out of season, always daily.
- **poll** (`poll.yml`, every 15 minutes Sunday/Monday night, every 3 hours otherwise): the
  `transaction_watch` when 3 hours have passed since the last one (see "Transaction watch"); Sunday
  `pregame` when a kickoff slate
  is T-105 to T-75 (kickoffs within 30 minutes are one slate), `pregame_backup` at T-75 to T-45 if the
  slate's run didn't succeed for every league. Both share `Plan.run_key` (`pregame@<UTC kickoff>`) in
  the runs table, which is how a slate counts as handled. Pre-kickoff re-pulls Sleeper statuses, gets
  Open-Meteo forecasts for outdoor games, re-runs News and the Lineup agent, and sends an ntfy push
  before the email (urgent when a lineup change is recommended). It does nothing, and records nothing,
  when none of your players are in the slate. Optional `live_leverage` (`LIVE_LEVERAGE=true`): code
  only (`sim/leverage.py`), a push when a swap of not-yet-started players adds at least 3 points of
  win probability while you're trailing, once per (week, swap).
- `jobs/runner.py` carries a plan out through `run_daily` with `JobOptions` (store `run_key`, per-league
  `LeagueExtras` from `jobs/steps.py`, a banner, push). A failed push never stops the email; it marks
  runs degraded. Digest sources that aren't URLs (a projections file, the simulation) render as text.
- Weather (`data/weather.py`) is the one fetch without `RobotsGate`: Open-Meteo's API host disallows
  everything in robots.txt while its terms invite API use; the owner chose to treat it as an API
  (docs/news_sources.md). Only *notable* forecasts (heuristic thresholds) become Lineup-agent evidence.
- ntfy (`push/ntfy.py`) has no idempotency key; `X-Sequence-ID` (the push's `key`) makes a resend
  replace the notification instead of adding one. `NTFY_TOPIC` unset means no push, email still sent.
- Byes and locks come from the schedule; there is no live game status, so "in progress" is wall-clock
  time since kickoff (`GAME_LENGTH`).

## Waivers

Tuesday's `waiver_prep` runs `jobs/steps.py`'s `waiver_step` per league: code generates and values
every option (`sim/waivers.py`), `validate/output.py`'s `validate_claim` checks each (add still a free
agent, drop mine and unlocked; rejections logged in the store), and the Waiver agent
(`agents/waiver_agent.py`) orders them, picks a bid tier per option, and writes the rationale.

- Candidates: top free agents per position by ROS projection, Sleeper trending adds, free-agent
  teammates of an injured depth-chart starter, and usage risers (targets + carries, last 2 games vs
  before, from nflverse actuals). Each reason carries its source.
- Values, always against my roster: `season_gain` (best-lineup points over the remaining regular
  season with the swap minus without; ROS totals spread over the team's remaining games, 0 on byes)
  and this week's win probability before/after (EV-best lineup vs the Scout's predicted opponent, on
  common random numbers). Each add pairs with its cheapest drops (fewest season points lost), or none
  with an open roster spot. Streams: this week's best free-agent QB/DEF/K vs mine. Options that gain
  nothing aren't offered (rule 3).
- FAAB: `waiver_type` 2 is FAAB (remaining = `waiver_budget` - `waiver_budget_used`); otherwise waiver
  priority (`waiver_position`). Bid tiers are dollar ranges computed in code (fractions of the league
  budget, capped at what's left); the agent picks a tier, never a number (rule 1). Priority leagues get
  claim/wait/pass. `WAIVER_RUN_TIME` is set by hand from the Sleeper app, since the API's
  `waiver_day_of_week` isn't documented; its raw value is shown alongside.
- Agent failure falls back to code's ranking by season gain at a default tier, and the email says so.

## Trade ideas

Thursday's `trade_ideas` job (the lock reminder plus trades; skipped with a note once the league's
`trade_deadline` week has passed). Values come from FantasyCalc (`data/fantasycalc.py`, one
documented endpoint, cached a day, format from the league's own settings); credit "FantasyCalc"
with a link wherever a value is shown (their terms).

- `sim/trades.py` (all code): per team and position, **needs** (fewer starter-caliber players than
  it starts) and **surplus** (more), against the league's starter line (the (teams x slots)-th best
  ROS rate). Partners have surplus where I need help (complementary when it runs both ways; manager
  tendencies from the transaction watch are shown alongside). Proposals: `one_for_one`,
  `positional_swap`, `two_for_one` (I send two), `one_for_two` (I send one). Fairness is the smaller
  side's FantasyCalc value over the larger's (plain sums, below 0.8 not offered); both teams' ROS
  lineup-point change and this week's win probability are scored; only trades that help me are kept.
- **Untouchables** (`UNTOUCHABLE_PLAYERS`, Sleeper ids or full names; an ambiguous name protects
  every match, an unmatched entry is reported in the email) are never offered: excluded when
  proposals are built, and rejected again by `validate/output.py`'s `validate_trade` (rule
  `untouchable`, plus both rosters, locks, duplicates), rejections logged.
- The Trade Analyst (`agents/trade_agent.py`) picks up to 3 and writes the rationale and a message
  draft; code rejects a draft that doesn't name every player in the deal or quotes a trade value.
  Failure falls back to code's top 3 with a template message.

## Roster audit

Wednesday's `roster_audit` job (the lock reminder plus the audit, once a week). `sim/audit.py` runs
the deterministic checks; `agents/auditor_agent.py` (the Roster Auditor) only orders the findings,
picks one of each finding's fixes (or -1, no move), and writes the note. Its failure falls back to
code's order (by impact) and first fix. The top 6 go in the email; all are saved as a recommendation.

- Checks (heuristics stated in the module): `thin` (fewer players above replacement than a position
  starts, plus one backup; replacement = the best free agent's ROS rate), `below_replacement`,
  `injury_risk` (a starter with no stat line in 6+ of his last games, last season plus this one —
  counts IR, inactives, and benchings alike, and says so — with no backup above replacement),
  `usage_down`, `no_handcuff` (Sleeper depth chart #2 behind a starting #1 RB, not on my roster),
  `tough_schedule` (remaining opponents in the toughest quarter by fantasy points allowed to the
  position, this league's scoring, once 3 weeks of nflverse data exist; descriptive only), and
  `bye_week` (the bye grid's problem weeks, folded in).
- Fixes: `waiver_add` (the top free agent at the position by season points gained, with the
  cheapest drop), `trade_target` (the rival-rostered player who'd add the most, with his owner's
  trades/activity from `manager_tendencies`; the gain is labeled "before what you'd send back"), a
  named handcuff, or monitor. Only the top 10 per position by ROS rate are evaluated.

## Bye and injury planning

`sim/byes.py` builds the grid (all code): for each week from now through week 17, each rostered
player's cell (`ok`, `bye` from the schedule, `out`, `flagged` Q/D, `no_team`), viable starters per
slot type, unfillable slots, and projected lineup points at full strength vs as the week really is
(ROS rates, the waiver season model). Injury length isn't in Sleeper's data, so the rule is stated,
not forecast: IR/PUP/Sus out for the whole grid, Out this week only, Q/D available but marked.

- A week is a **problem** if a slot can't be filled, 2+ full-strength starters share the bye
  (`overlap`), or it loses at least 3 points beyond the roster's normal week (`week_cost`, against a
  baseline with only the long-term injured removed — so an IR starter alone never alerts every week).
  `injured_byes` marks a bye landing on someone already out.
- Tuesday's `byes` step: a problem week 3 (or 2) weeks out gets a **heads-up** (Watch List), 1 week
  out a **reminder** (Action Needed); keys `bye:<week>:<stage>` on channel `bye`, marked only after
  the email is sent. Due weeks get win probability full vs actual against that week's Sleeper opponent.
- Code lists the fixes (`fix_options`: stash a named free agent now, add one the week before, trade
  before the league's deadline week, ride it out — each only when possible); the Roster Planner
  (`agents/bye_agent.py`) picks one and an optional second per week and writes the sentence. Its
  failure falls back to a fixed order with code's own summary. `ffa bye-grid` prints the grid.

## Transaction watch

`jobs/transaction_watch.py`, all code (no agent). Each watch fetches the current and previous week's
transactions per league (the whole season on the first watch, which announces nothing: it only seeds
the ledger, standings, tendencies, and dedupe keys) and alerts on:

- a rival's trade; a rival's waiver claim or pickup of a **notable** player (with the bid); a rival
  claiming a player in my latest waiver advice (`target_claimed`, urgent); a notable player dropped
  and still a free agent; my rank or the playoff field moving (`sim/standings.py`: record, then
  points for — the league's real tiebreaker isn't in the API); `TRADE_DEADLINE` 7/3/1 days out
  (without it, a week-only reminder the week before and of Sleeper's `trade_deadline`).
- Notable = he'd add rest-of-season lineup points to my roster (the waiver season model); without ROS
  projections, Sleeper's `search_rank` in the top 150. My own moves never alert.
- Alerts are built from every transaction in the polled window and deduped by key (`alerts_sent`,
  channel `watch`), so a failed push (key released) is retried next poll. One ntfy push per poll
  (high priority for a claimed target or a 1-day deadline); every alert is also queued in
  `watch_alerts` and listed in the next morning email (`watch_digest`), marked only once it's sent.
- Pending trade proposals are **not** watched (no exposed endpoint; see the README). A transaction
  with a status other than complete/failed is logged as a possible proposal, never alerted.
- `sim/tendencies.py` recomputes per-manager metrics from the whole ledger each watch: trades and
  partners, adds/drops, claims won/lost, FAAB spent and max bid, weeks active, moves and trades per
  week, and an `activity` third (high/medium/low) within the league.

## Tests

- Tests never touch the network. `tests/conftest.py` fails any test that tries, and serves
  recorded fixtures through `httpx.MockTransport`: `FixtureServer` for Sleeper
  (`tests/fixtures/sleeper/`) and `NewsServer` for feeds and the injury file
  (`tests/fixtures/news/`, with a `news_http_factory` fixture to build clients over it).
- Re-record by hand with `uv run python scripts/record_fixtures.py` (Sleeper) and
  `uv run python scripts/record_news_fixtures.py` (news). Both go through the product's own
  HTTP client, so they obey robots.txt.
- Sleeper fixtures are trimmed, and real people's ids, names, and nicknames are replaced with
  placeholders. Do not commit un-anonymized league data.
- News fixtures are short excerpts of real feeds (three items each, article bodies removed) and a
  few rows of the injury file. Keep them small: do not commit full articles.

## Working notes

- Python 3.12, managed with `uv`. Add deps with `uv add` (`uv add --dev` for tooling).
- Config comes from `.env` via pydantic-settings; `.env` is gitignored and
  `.env.example` lists every key. Add new keys to both `Settings` and the example;
  `tests/test_env_example.py` fails if they drift apart or if the example ships a real value.
- `ffa.email` shadows nothing: absolute imports keep the stdlib `email` reachable.
