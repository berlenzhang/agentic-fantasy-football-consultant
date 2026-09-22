# Weekly projection CSVs

`ffa import-projections` scans this directory (configurable via `PROJECTIONS_DIR`) for
`*.csv` files and imports each one. Real exports you drop here are gitignored — only this
README is committed.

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

Kicker and defense/special-teams projections aren't supported yet — their stat shapes (field
goal distance, points allowed) are structurally different from skill positions.

## Example

```csv
player,team,pos,pass_att,pass_cmp,pass_yd,pass_td,pass_int,proj_pts
Josh Allen,BUF,QB,35,23,265,2,1,22.4
```

## Filenames

Not parsed — season and week come from `ffa import-projections --week` (defaulting to the
current NFL week), not the filename. A convention like `fantasypros_2026_wk03.csv` just keeps
files distinguishable to you.

## Unmatched rows

A row whose player name (plus team, when given) can't be tied to a Sleeper player is kept and
reported, never dropped silently — see `ffa import-projections --show-unmatched`, and
`ffa.projections.unmatched` in the logs (`-v`).
