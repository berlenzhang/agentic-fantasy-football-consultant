-- Initial schema for the ffa state store.
--
-- Rule 5: every table carries league_id, and NOT NULL, so nothing can be stored
-- without saying which league it belongs to. Timestamps are ISO-8601 UTC text and
-- JSON columns are validated by SQLite. One statement per line-end, please: the
-- migration runner splits on statement boundaries, not on every ';'.
--
-- Foreign keys are deliberately limited. roster_snapshots must belong to a synced
-- league. runs and alerts_sent do not, so a failure for a league that has never
-- synced can still be logged and alerted on.

CREATE TABLE leagues (
    league_id     TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    season        TEXT NOT NULL,
    status        TEXT NOT NULL,
    payload       TEXT NOT NULL CHECK (json_valid(payload)),  -- the full League model
    first_seen_at TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);

CREATE TABLE roster_snapshots (
    snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
    league_id   TEXT    NOT NULL REFERENCES leagues (league_id),
    roster_id   INTEGER NOT NULL,
    owner_id    TEXT,
    season      TEXT,
    week        INTEGER,
    captured_at TEXT    NOT NULL,
    payload     TEXT    NOT NULL CHECK (json_valid(payload))  -- the full Roster model
);

CREATE INDEX idx_roster_snapshots_lookup ON roster_snapshots (league_id, roster_id, snapshot_id DESC);

CREATE TABLE alerts_sent (
    alert_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    league_id  TEXT NOT NULL,
    dedupe_key TEXT NOT NULL,
    channel    TEXT NOT NULL,
    sent_at    TEXT NOT NULL,
    UNIQUE (league_id, dedupe_key, channel)
);

CREATE TABLE runs (
    run_id         TEXT PRIMARY KEY,
    league_id      TEXT NOT NULL,
    job_type       TEXT NOT NULL,
    started        TEXT NOT NULL,
    finished       TEXT,
    status         TEXT NOT NULL CHECK (status IN ('running', 'success', 'degraded', 'failed')),
    degraded_flags TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(degraded_flags)),
    tokens         INTEGER NOT NULL DEFAULT 0 CHECK (tokens >= 0),
    cost_usd       REAL    NOT NULL DEFAULT 0 CHECK (cost_usd >= 0),
    UNIQUE (run_id, league_id)  -- lets recommendations prove their league matches their run's
);

CREATE INDEX idx_runs_lookup ON runs (league_id, job_type, started DESC);

CREATE TABLE recommendations (
    recommendation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    league_id         TEXT NOT NULL,
    run_id            TEXT NOT NULL,
    agent             TEXT NOT NULL,
    payload           TEXT NOT NULL CHECK (json_valid(payload)),
    sources           TEXT NOT NULL CHECK (json_valid(sources)),  -- JSON array of citations
    confidence        REAL CHECK (confidence IS NULL OR confidence BETWEEN 0 AND 1),
    created_at        TEXT NOT NULL,
    FOREIGN KEY (run_id, league_id) REFERENCES runs (run_id, league_id)
);

CREATE INDEX idx_recommendations_run ON recommendations (run_id);

CREATE INDEX idx_recommendations_league ON recommendations (league_id, recommendation_id DESC);
