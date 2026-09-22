-- Distribution parameters for ffa.sim.variance's spread estimation.
--
-- Rule 5: league_id NOT NULL. Dispersion of *fantasy points* depends on the league's own
-- scoring_settings (PPR vs. standard changes a receiving back's variance a lot), so this is
-- per-league data, not global like news. league_id REFERENCES leagues, same as
-- roster_snapshots: this data requires the league to already be synced, since computing it
-- needs the league's real scoring_settings.
--
-- No UNIQUE constraint: recomputing appends a new row rather than overwriting, preserving
-- history the way roster_snapshots does. "Latest per bucket" is a MAX(id) GROUP BY query, same
-- shape as latest_roster_snapshots.

CREATE TABLE projection_variance (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    league_id     TEXT    NOT NULL REFERENCES leagues (league_id),
    position      TEXT    NOT NULL,
    tier          TEXT    NOT NULL,
    role          TEXT,                                          -- RB pass-catching/early-down only
    season        TEXT    NOT NULL,
    week_start    INTEGER,
    week_end      INTEGER,
    sample_size   INTEGER NOT NULL CHECK (sample_size >= 0),
    payload       TEXT    NOT NULL CHECK (json_valid(payload)),  -- family + mean_residual/std/quantiles
    computed_at   TEXT    NOT NULL
);

CREATE INDEX idx_projection_variance_lookup
    ON projection_variance (league_id, position, tier, role, computed_at DESC);
