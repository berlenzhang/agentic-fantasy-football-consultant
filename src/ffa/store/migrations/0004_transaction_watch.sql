-- The transaction watch (jobs/transaction_watch.py): what has been seen, what it says about each
-- manager, and which alerts still owe the morning email a mention.
--
-- Rule 5: every table has league_id NOT NULL.
--
-- transactions: one row per Sleeper transaction ever seen, keyed by Sleeper's own id. The ledger
-- that manager tendencies are computed from, and how a poll tells new transactions from old.
-- `payload` is the full Transaction model as Sleeper sent it.
--
-- manager_tendencies: per-roster activity metrics over time (trade frequency, moves per week,
-- FAAB spent, ...), appended only when they change, for the Trade Analyst to read later.
--
-- watch_alerts: alerts already pushed that the next morning email should also list; `emailed_at`
-- is set once an email carrying them was sent.

CREATE TABLE transactions (
    league_id      TEXT    NOT NULL,
    transaction_id TEXT    NOT NULL,
    week           INTEGER,
    type           TEXT    NOT NULL,
    status         TEXT    NOT NULL,
    created_ms     INTEGER,
    payload        TEXT    NOT NULL CHECK (json_valid(payload)),
    first_seen_at  TEXT    NOT NULL,
    PRIMARY KEY (league_id, transaction_id)
);

CREATE INDEX idx_transactions_league ON transactions (league_id, created_ms);

CREATE TABLE manager_tendencies (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    league_id   TEXT    NOT NULL,
    roster_id   INTEGER NOT NULL,
    owner_id    TEXT,
    week        INTEGER,
    metrics     TEXT    NOT NULL CHECK (json_valid(metrics)),
    computed_at TEXT    NOT NULL
);

CREATE INDEX idx_manager_tendencies_lookup ON manager_tendencies (league_id, roster_id, id DESC);

CREATE TABLE watch_alerts (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    league_id  TEXT NOT NULL,
    dedupe_key TEXT NOT NULL,
    kind       TEXT NOT NULL,
    headline   TEXT NOT NULL,
    detail     TEXT NOT NULL,
    sources    TEXT NOT NULL CHECK (json_valid(sources)),
    created_at TEXT NOT NULL,
    emailed_at TEXT,
    UNIQUE (league_id, dedupe_key)
);

CREATE INDEX idx_watch_alerts_pending ON watch_alerts (league_id, emailed_at);
