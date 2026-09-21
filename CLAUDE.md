# ffa — multi-agent fantasy football advisor

A daily email advisor for my Sleeper leagues. Sleeper's API is read-only here:
the system **only recommends**. Every roster move, waiver claim, and trade is
executed by me, by hand. Nothing in this repo should ever try to act on a league.

## Layout

```
src/ffa/
  sleeper/   read-only Sleeper API client
  data/      external ingest: consensus projections, news, injuries, weather
  store/     local persistence, keyed by league_id
  sim/       deterministic math: scoring, roster rules, lineup legality, simulation
  agents/    agents that interpret information and prioritize
  validate/  guardrails on agent output
  email/     digest rendering and delivery
  jobs/      scheduled pipelines and healthchecks
```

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

### 7. Run tests and ruff before finishing any task

```
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy      # also expected to pass
```

## Working notes

- Python 3.12, managed with `uv`. Add deps with `uv add` (`uv add --dev` for tooling).
- Config comes from `.env` via pydantic-settings; `.env` is gitignored and
  `.env.example` lists every key. Add new keys to both `Settings` and the example.
- `ffa.email` shadows nothing: absolute imports keep the stdlib `email` reachable.
