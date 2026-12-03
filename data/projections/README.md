# Weekly projection CSVs

`ffa import-projections` scans this directory (configurable via `PROJECTIONS_DIR`) for
`*.csv` files and imports each one. Commit the CSVs (the repo is private): it's how scheduled
GitHub runs get projections.

**Replace them every week.** Every CSV in this directory is read as the *current* week's
projections; nothing in a file says which week it's for. Delete last week's files when you add
this week's, or last week's numbers will be used again without any warning.

## Expected columns

Required:

- `player` — the player's full name (`player_name` and `name` are also accepted)
- `pos` — position (`QB`, `RB`, `WR`, or `TE`; `position` is also accepted)

Optional (blank cells default to `0`, and a projection with none of these still imports —
it's just an all-zero stat line):

- `team` — NFL team code (`tm` is also accepted); helps disambiguate same-named players
- `proj_pts` — the source's own projected fantasy-point total (`projected_points`, `fpts`
  are also accepted)
- Stat categories, matching `ffa.sim.scoring`'s known `scoring_settings` keys: `pass_att`,
  `pass_cmp`, `pass_yd`, `pass_td`, `pass_int`, `pass_2pt`, `rush_att`, `rush_yd`, `rush_td`,
  `rush_2pt`, `rec_tgt`, `rec`, `rec_yd`, `rec_td`, `rec_2pt`, `fum_lost`

Kickers and team defenses (`pos` of `K`, or `DEF`/`DST`/`D/ST`) are accepted with only
`proj_pts`: that total is used exactly as the source gives it, **not** re-scored for your
league (nothing here scores kicker or defense stats yet). A defense row is matched by its
`team` column, or by a name like `Buffalo Bills` or `Bills D/ST`. Waiver streaming (QB, DEF, K)
uses these rows.

## Rest-of-season projections (`ros/`)

Waiver values need rest-of-season projections: drop a consensus ROS export in
`data/projections/ros/` (configurable via `ROS_PROJECTIONS_DIR`), same columns, with each stat
being the player's **total from this week through the end of the regular season**. Those
totals are spread evenly over the player's team's remaining games (byes from the schedule).
Replace the file each week and commit it, like the weekly CSVs.

## Example

```csv
player,team,pos,pass_att,pass_cmp,pass_yd,pass_td,pass_int,proj_pts
Josh Allen,BUF,QB,35,23,265,2,1,22.4
```

## Filenames

Not parsed — season and week come from `ffa import-projections --week` (defaulting to the
current NFL week), not the filename. A convention like `fantasypros_2026_wk03.csv` just keeps
files distinguishable to you.

## Backtest projections

`ffa backtest` needs the consensus projections that were published *before* each past week,
one folder per week: `data/projections/backtest/<season>/week01/*.csv`, `week02/`, ... (or
`--projections-dir`). Same columns as above; team is the player's team *that* week. A week with
no folder is skipped, never filled in: the backtest never builds a projection of its own. It can't
check when a file was published, so the report flags every backtest as not guaranteed on this
point: export them from a source that archives its projections by week, not one that has since
revised them.

## Unmatched rows

A row whose player name (plus team, when given) can't be tied to a Sleeper player is kept and
reported, never dropped silently — see `ffa import-projections --show-unmatched`, and
`ffa.projections.unmatched` in the logs (`-v`).
