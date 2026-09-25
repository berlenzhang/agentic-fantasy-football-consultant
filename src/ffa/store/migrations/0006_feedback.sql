-- Thumbs up/down on digest items (jobs/feedback.py).
--
-- feedback_links: one row per item shown with feedback links, keyed by a random token, so a
-- click (which carries only the token) can be tied back to the league, run, and item.
-- feedback: one row per click collected from the ntfy feedback topic. message_id is ntfy's own
-- id, so polling the same messages twice never records a click twice.
--
-- Rule 5: league_id NOT NULL on both; a click inherits its link's league.

CREATE TABLE feedback_links (
    token      TEXT PRIMARY KEY,
    league_id  TEXT NOT NULL,
    run_id     TEXT NOT NULL,
    section    TEXT NOT NULL CHECK (section IN ('action_needed', 'watch', 'fyi')),
    headline   TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX idx_feedback_links_league ON feedback_links (league_id, created_at DESC);

CREATE TABLE feedback (
    feedback_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    league_id    TEXT NOT NULL,
    token        TEXT NOT NULL REFERENCES feedback_links (token),
    vote         TEXT NOT NULL CHECK (vote IN ('up', 'down')),
    clicked_at   TEXT NOT NULL,
    message_id   TEXT NOT NULL UNIQUE,
    collected_at TEXT NOT NULL
);

CREATE INDEX idx_feedback_token ON feedback (token, clicked_at);
