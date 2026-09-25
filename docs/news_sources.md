# News sources: what we use, and why

Checked on 2026-09-21. This records what was verified, not legal advice. Terms change:
re-check a source before relying on it, and add a row here when you add one.

Every web request the news adapters make (feeds, the injury file, redirect hops) is
checked against that host's `robots.txt` first; see `src/ffa/data/robots.py`. A site with
no `robots.txt` (404) is treated as allowing everything. One that cannot be reached is
treated as disallowing everything, so the source is skipped rather than fetched.

| Source | Used | Access | Notes |
|---|---|---|---|
| Sleeper player injury fields | yes | Sleeper's documented API (the daily `/players/nfl` pull) | Up to a day old. Sparse: `injury_notes` on about 15% of injured players. |
| NFL.com injury report | **no** | none | Terms forbid it; see below. |
| NFL injury report via nflverse | yes, switchable | GitHub REST API | A third party's republication; see below. |
| RSS feeds in `config/news_feeds.yaml` | yes | the feed URLs | Verified working 2026-09-21. |
| nflverse weekly player stats (actual, not projected) | yes | GitHub REST API | Same repo as the injury report; see below. Feeds `ffa.sim.variance`, not news. |
| nflverse game schedule | yes | GitHub REST API | Same repo and route; see below. Feeds the Orchestrator (kickoffs, byes, locks). |
| Open-Meteo forecasts | yes | its documented API, **not** robots-gated | `robots.txt` disallows everything; the terms invite API use. See below. |
| ntfy.sh (push) | yes, outbound only | its publish API | We send notifications; nothing is fetched. See below. |
| FantasyCalc trade values | yes | its documented API (`GET /values/current`) | Non-commercial use with attribution; see below. |

## The official NFL injury report

**nfl.com cannot be scraped.** `https://www.nfl.com/robots.txt` does not disallow
`/injuries`, but the terms of use (last updated May 16, 2024) do:

> 1.3 Permitted Uses. You may use the Services solely for your own individual non-commercial
> and informational purposes only. [...] Systematic retrieval of data or other content from
> the Services, whether to create or compile, directly or indirectly, a collection,
> compilation, database, or directory, is prohibited absent our express prior written consent.

A daily job that pulls the page into our own records is exactly that, even for personal use.
(Section 11(f) separately bars bots that collect information "for any commercial purpose".)
Reliability is a second problem: the page is server-rendered HTML with the report in a table and
no embedded JSON (network calls were not inspected), so a scraper would depend on the markup
staying put.

**What we use instead: nflverse.** The [nflverse-data](https://github.com/nflverse/nflverse-data)
project publishes weekly injury data as `injuries_<season>.csv`. Its fields (game status, practice
status, injuries) match the NFL's official injury report. The repository declares CC-BY-4.0; the file
was last refreshed on 2026-09-21 06:01 UTC and covers the 2026 season. What to know:

- **Provenance is not documented.** nflreadr's documentation says only "Data collected from an API for
  weekly injury report data"; it does not name the API or say what rights apply. The CC-BY license is
  nflverse's and cannot grant rights the NFL has not given. We could not confirm where the data
  originates or that the NFL consents. That is a judgement call for you. Set
  `sources.nflverse_injuries: false` in the YAML to turn it off.
- **Route.** GitHub's `robots.txt` has `Disallow: /*/download`, which covers the release-download URL
  every nflverse client uses, so we do not use it. We use GitHub's REST API instead
  (`/repos/nflverse/nflverse-data/releases/...`), which is a documented interface and has no
  `robots.txt`. The API answers with a redirect to a signed URL on
  `release-assets.githubusercontent.com` (also no `robots.txt`); it is followed and checked hop by hop,
  and never stored. Unauthenticated API use is limited to 60 requests an hour; a run makes at most 2.
- **Timing.** The file has no per-row timestamps, so items are dated by the file's last refresh
  (the release asset's `updated_at`). nflverse does not document a refresh schedule; the only
  observation is one refresh at 06:01 UTC on 2026-09-21. Treat a change made late in a day as possibly
  missing until the next refresh, and use the RSS feeds for anything faster.
- **Coverage.** Only the newest week in the file is used, and only QB, RB, WR, TE, and K.
  Rows carry the NFL's `gsis_id`, but Sleeper fills that in for only about 20% of active players,
  so most rows are matched by name and team (`LA` is normalized to `LAR`; `Jr.` suffixes are ignored).

**Alternatives not built.** A licensed data API (for example Sportradar, SportsDataIO, or
MySportsFeeds) would have clear provenance. Their current terms and pricing were not checked.
ESPN's unofficial JSON endpoints were not used: they are undocumented and their terms are unclear.

## nflverse weekly player stats

Used by `src/ffa/data/nflverse_stats.py` to estimate outcome spread for the simulator
(`ffa.sim.variance`) — not to feed the digest, so it isn't news, but it is the same
`nflverse/nflverse-data` GitHub repository and route already vetted above for the injury
report, so only what's specific to this release needs recording.

- **Provenance and license.** Same repository as the injury report: nflverse republishes it,
  the repo declares CC-BY-4.0, and the same caveat applies — nflverse's license cannot grant
  rights beyond what its own upstream source has. **Moved (checked 2026-09-24):** the old
  `player_stats` release (`player_stats_<season>.csv`, with `recent_team`) has no 2025 or 2026
  file in any of its 1,831 assets — the 2026-09-22 note that it did was wrong. Weekly stats are
  now the `stats_player` release's `stats_player_week_<season>.csv` (2020 on; `team` instead of
  `recent_team`, `passing_interceptions` instead of `interceptions`, plus `opponent_team`). The
  2026 file had weeks 1-2 on 2026-09-24; 713 rows matched to Sleeper players. The client reads
  the new names and still accepts the old ones. The release endpoint lists every asset of this
  release today (554); a release with more than GitHub lists at once would need paging.
- **Route.** Identical to the injury report: the robots-disallowed `/releases/download/` path
  is never used; GitHub's REST API is used instead, and the redirect to
  `release-assets.githubusercontent.com` is followed and robots-checked hop by hop, never
  cached.
- **Coverage.** Regular-season rows only (`season_type == "REG"`); QB, RB, WR, and TE (not the
  wider fantasy-position set the news matcher uses, which also includes K — kicker stat lines
  aren't part of this system's scoring model). The file's own `player_id` column is the NFL's
  `gsis_id`, used for matching the same way the injury report's `gsis_id` is.
- **What it is not.** This is *actual* historical fantasy production, never a projection —
  nflverse publishes no historical projections. `ffa.sim.variance` uses the week-to-week
  dispersion of these actuals as a proxy for how wrong an externally-sourced projection tends
  to be, never as a projection or a performance prediction itself (CLAUDE.md rule 2).

## RSS feeds

Feeds exist to be read by other programs, but publishers still set conditions.

**ESPN** (`https://www.espn.com/espn/news/story?page=rssinfo`) says, among other things:

> You may not incorporate advertising into any ESPN RSS content. You may not modify any content
> provided in the feed, including but not limited to story headlines, story summaries, or URLs.

and, for displaying a feed, that you must link to the article using the URLs in the feed and
indicate that the content came from ESPN. The page does not distinguish personal from commercial
use. So headlines, summaries, and URLs are kept as published (only markup and character entities
are cleaned), every item shows its source, and every item links back.

The other publishers' terms were **not individually reviewed**. Their feeds are checked against
`robots.txt` at run time, and summaries are not trimmed or rewritten. Review a site's terms before you
add its feed, and remove any you are not comfortable with.

Known feed quirks handled in `src/ffa/data/rss.py`:

- ESPN's feed labels its times "EST" during daylight time, so they read an hour late, and its newest
  item can be dated in the future. Future dates are clamped to the fetch time.
- Some feeds double-encode punctuation (`49ers&#8217;`); the entities are decoded.
- A site that answers with an HTML page instead of a feed (maintenance, login) is reported as a failed
  source, not as an empty one.

## Player matching

`src/ffa/data/matching.py` is deterministic string matching with a confidence score
(default cut-off 0.60, `--min-confidence` to change). Items it cannot place are logged on
`ffa.news.unmatched` and listed with `ffa news --show-unmatched`. Known limits: a sentence-initial
capitalized word that is also a surname (for example "All") can match a player when his team is named;
and an item about a player only through an opposing team's name scores near the cut-off.
`injury_status` values are shown as Sleeper gives them; the meaning of `NA` is not documented.

## nflverse game schedule

Used by `src/ffa/data/schedule.py`. Checked on 2026-09-23.

- **Where.** The `schedules` release of nflverse/nflverse-data, asset `games.csv` (one row per game
  since 1999; the 2026 file had all 272 regular-season games). Same repository, license caveat, and
  route as the injury report above: GitHub's REST API, never the robots-disallowed
  `/releases/download/` URL, with redirects robots-checked hop by hop.
- **Fields used.** `season`, `week`, `game_type`, `gameday` + `gametime` (US Eastern wall-clock
  time), `away_team`/`home_team` (`LA` normalized to `LAR`), `roof` (`outdoors`, `dome`, `closed`,
  `open`, or blank when not yet known), `stadium_id`, `stadium`, and the betting line
  `spread_line` (positive: the home team is favored) and `total_line`, read only by the game-script
  forecaster on close start/sit calls. Lines are blank (or `NA`) until nflverse has one; a game
  without both is simply left out of that forecaster's facts. Where nflverse gets its lines is not
  documented in the release, so the digest credits nflverse's schedule, not a sportsbook.
- **Quirk.** A relocated "home" game can keep the home team's usual `stadium_id` (the 2026 file
  lists a Jaguars game at Tottenham Hotspur Stadium as `JAX00`), so `data/stadiums.py` looks venues up
  by name first.
- **Staleness.** Cached 6 hours and served stale if GitHub is down: kickoff times move rarely.

## Open-Meteo (weather)

Used by `src/ffa/data/weather.py` for outdoor games on the Sunday pre-kickoff run. Checked on
2026-09-23.

- **robots.txt.** `https://api.open-meteo.com/robots.txt` (and `customer-api.open-meteo.com`)
  is `User-agent: *` / `Disallow: /`. So is `api.weather.gov`'s, the other keyless option.
- **Terms.** Open-Meteo's terms of use offer the free API for non-commercial use: fewer than
  10,000 calls a day (5,000 an hour, 600 a minute), under CC BY 4.0, which requires attribution.
  We make a handful of calls per pre-kickoff run and credit "Weather data by Open-Meteo.com
  (CC BY 4.0)" wherever a forecast is shown.
- **Decision (the repo owner's, 2026-09-23).** Treat it as a documented API whose terms invite
  programmatic calls, like Sleeper's API and GitHub's REST API, reading its robots.txt as keeping
  search crawlers off API URLs. It is therefore called **without** `RobotsGate`, the one exception
  in this package. Web pages and feeds are still always robots-checked. If Open-Meteo's terms
  change, or this reading is reconsidered, turn weather off rather than keep calling it.
- **Venues.** Coordinates are hand-entered in `src/ffa/data/stadiums.py`; an unlisted venue
  gets no forecast (reported in the email), never a guess.

## ntfy (push notifications)

Used by `src/ffa/push/ntfy.py`. Checked on 2026-09-23. Outbound only: we publish to a topic.

- **Terms.** ntfy.sh's terms of service (last updated January 26, 2026) forbid spam, malware,
  abuse, and messages to recipients who haven't consented. One person notifying themselves is
  none of those.
- **Privacy.** On public ntfy.sh, anyone who knows a topic's name can subscribe to it. Use a
  long random `NTFY_TOPIC`, or reserve a topic and set `NTFY_TOKEN`.
- **Duplicates.** ntfy has no idempotency key. Messages published with the same `X-Sequence-ID`
  replace each other on the phone (confirmed live, JSON publishing included), so a retried or
  repeated send shows as one notification.

## FantasyCalc (trade values)

Used by `src/ffa/data/fantasycalc.py` for the Trade Analyst. Checked on 2026-09-24.

- **robots.txt.** `api.fantasycalc.com` has none (404: no rules). `fantasycalc.com/robots.txt`
  disallows only `/league/` pages and draft ADP pages, which we never fetch. Requests still go
  through `RobotsGate`.
- **Terms of Use** (`fantasycalc.com/terms-of-usage`, effective 2024-02-24; the page renders in
  JavaScript, so it was read from the site's bundle): non-commercial use is allowed; wherever the
  data is shown, "FantasyCalc" must be credited near it with a link to fantasycalc.com; API
  responses should be cached, ideally fetched once a day; and **only endpoints listed on the API
  Docs page may be called** (others risk an IP ban). We call one documented endpoint,
  `GET /values/current` (`isDynasty`, `numQbs`, `numTeams`, `ppr`, `tep`), cache it for 24 hours,
  and credit "Trade values: FantasyCalc (fantasycalc.com)" next to every value in the email, with a
  link. Message drafts to league-mates quote no values, so they carry no FantasyCalc data.
- **API Docs** also ask that a *publicly facing* site or app using the data email them before
  launch; this is a personal tool, not public.
- **Data.** 198 players per format on 2026-09-24, each with a `sleeperId` (no name matching).
  Draft picks are skipped. The TE-premium tiers (`te+`, `te++`) are undocumented; the mapping from
  `bonus_rec_te` is an assumption stated in the module.

