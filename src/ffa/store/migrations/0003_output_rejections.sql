-- Recommendations validate/output.py refused to pass on to the Editor.
--
-- Rule 5: league_id NOT NULL, and (like recommendations) the rejection must belong to a run of
-- the same league. One row per rejected attempt: `attempt` is 1 for the agent's first answer and
-- 2 for its one retry, so a run that fell back to the deterministic lineup has two rows (or one,
-- when there was no agent answer to retry). `payload` is what was rejected; `violations` is a
-- JSON array of {rule, player_id, slot, message} objects saying why.

CREATE TABLE output_rejections (
    rejection_id INTEGER PRIMARY KEY AUTOINCREMENT,
    league_id    TEXT    NOT NULL,
    run_id       TEXT    NOT NULL,
    agent        TEXT    NOT NULL,
    attempt      INTEGER NOT NULL CHECK (attempt >= 1),
    payload      TEXT    NOT NULL CHECK (json_valid(payload)),
    violations   TEXT    NOT NULL CHECK (json_valid(violations)),
    created_at   TEXT    NOT NULL,
    FOREIGN KEY (run_id, league_id) REFERENCES runs (run_id, league_id)
);

CREATE INDEX idx_output_rejections_run ON output_rejections (run_id, rejection_id);

CREATE INDEX idx_output_rejections_league ON output_rejections (league_id, rejection_id DESC);
