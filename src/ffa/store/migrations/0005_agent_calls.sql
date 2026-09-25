-- One row per model request an agent made, for cost and latency reporting (the research fan-out
-- makes many small calls a run, and the runs table only keeps their totals).
--
-- Rule 5: league_id NOT NULL, and the call must belong to a run of the same league. A call made
-- for several leagues at once (one researcher for a player rostered in two) is recorded under
-- the league that paid for it, the first one it serves.

CREATE TABLE agent_calls (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    league_id  TEXT    NOT NULL,
    run_id     TEXT    NOT NULL,
    agent      TEXT    NOT NULL,
    label      TEXT    NOT NULL,  -- e.g. "researcher:4046"
    model      TEXT    NOT NULL,
    tokens     INTEGER NOT NULL CHECK (tokens >= 0),
    cost_usd   REAL    NOT NULL CHECK (cost_usd >= 0),
    latency_ms INTEGER NOT NULL CHECK (latency_ms >= 0),
    created_at TEXT    NOT NULL,
    FOREIGN KEY (run_id, league_id) REFERENCES runs (run_id, league_id)
);

CREATE INDEX idx_agent_calls_run ON agent_calls (run_id, id);
