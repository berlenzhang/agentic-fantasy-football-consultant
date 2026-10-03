"""Import consensus weekly projections from hand-dropped CSV files.

Drop an export in ``data/projections/`` (path from ``Settings.projections_dir``) with the
columns documented in ``data/projections/README.md``, and :func:`import_projections_dir`
validates, matches each row to a Sleeper player, and reports what happened. One canonical
column schema is supported in this pass — rename a provider's export to it before dropping it
in; per-provider adapters (FantasyPros, ESPN, ...) are separable future work.

No scraper or paid API here or planned: CLAUDE.md's "check before adding a source" applies to
code that fetches from the internet, and this module never makes a network call — you download
the file by hand.
"""

import csv
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict

from ffa.data.matching import MIN_CONFIDENCE, Matcher
from ffa.data.news import PlayerHints
from ffa.data.projections import (
    ProjectedStatLine,
    ProjectionBatch,
    ProjectionError,
    StatLine,
    UnmatchedProjectionRow,
)
from ffa.data.teams import normalize_team
from ffa.validate.gate import parse_leniently

log = logging.getLogger(__name__)
unmatched_log = logging.getLogger("ffa.projections.unmatched")

# The 2-3 most common export header variants, mapped onto the canonical column name. Anything
# not listed here is assumed to already be canonical (a StatLine field name, lowercased).
_HEADER_ALIASES: Mapping[str, str] = {
    "player_name": "player",
    "name": "player",
    "tm": "team",
    "position": "pos",
    "projected_points": "proj_pts",
    "fpts": "proj_pts",
}

_REQUIRED_COLUMNS = frozenset({"player", "pos"})

# Team defenses go by several names in exports; Sleeper calls the position DEF. A DEF or K row
# carries only the source's own `proj_pts`: nothing here scores defense or kicker stats.
_DEFENSE_SPELLINGS: Mapping[str, str] = {"DST": "DEF", "D/ST": "DEF", "DEF": "DEF"}


def _blank_to_zero(value: Any) -> Any:
    if isinstance(value, str) and not value.strip():
        return 0.0
    return value


def _blank_to_none(value: Any) -> Any:
    if isinstance(value, str) and not value.strip():
        return None
    return value


_Stat = Annotated[float, BeforeValidator(_blank_to_zero)]


class RawProjectionRow(BaseModel):
    """One CSV row, column-validated but not yet matched to a Sleeper player."""

    model_config = ConfigDict(extra="ignore")

    player: str
    team: Annotated[str | None, BeforeValidator(_blank_to_none)] = None
    pos: str
    proj_pts: Annotated[float | None, BeforeValidator(_blank_to_none)] = None
    pass_att: _Stat = 0.0
    pass_cmp: _Stat = 0.0
    pass_yd: _Stat = 0.0
    pass_td: _Stat = 0.0
    pass_int: _Stat = 0.0
    pass_2pt: _Stat = 0.0
    rush_att: _Stat = 0.0
    rush_yd: _Stat = 0.0
    rush_td: _Stat = 0.0
    rush_2pt: _Stat = 0.0
    rec_tgt: _Stat = 0.0
    rec: _Stat = 0.0
    rec_yd: _Stat = 0.0
    rec_td: _Stat = 0.0
    rec_2pt: _Stat = 0.0
    fum_lost: _Stat = 0.0

    def to_stat_line(self) -> StatLine:
        return StatLine(
            pass_att=self.pass_att,
            pass_cmp=self.pass_cmp,
            pass_yd=self.pass_yd,
            pass_td=self.pass_td,
            pass_int=self.pass_int,
            pass_2pt=self.pass_2pt,
            rush_att=self.rush_att,
            rush_yd=self.rush_yd,
            rush_td=self.rush_td,
            rush_2pt=self.rush_2pt,
            rec_tgt=self.rec_tgt,
            rec=self.rec,
            rec_yd=self.rec_yd,
            rec_td=self.rec_td,
            rec_2pt=self.rec_2pt,
            fum_lost=self.fum_lost,
        )


def _normalize_headers(fieldnames: Sequence[str]) -> dict[str, str]:
    normalized = {raw: raw.strip().lower().replace(" ", "_") for raw in fieldnames}
    return {raw: _HEADER_ALIASES.get(key, key) for raw, key in normalized.items()}


def _validate_columns(fieldnames: Sequence[str] | None, label: str) -> dict[str, str]:
    if not fieldnames:
        raise ProjectionError(f"{label}: no header row")
    header_map = _normalize_headers(fieldnames)
    missing = _REQUIRED_COLUMNS - set(header_map.values())
    if missing:
        raise ProjectionError(f"{label}: missing required column(s): {', '.join(sorted(missing))}")
    return header_map


class CsvProjectionSource:
    """One CSV file of consensus projections, matched to Sleeper players."""

    def __init__(
        self, path: Path, matcher: Matcher, *, min_confidence: float = MIN_CONFIDENCE
    ) -> None:
        self.name = path.name
        self._path = path
        self._matcher = matcher
        self._min_confidence = min_confidence

    def fetch(self, *, season: int, week: int) -> ProjectionBatch:
        with self._path.open(newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            header_map = _validate_columns(reader.fieldnames, self.name)
            raw_rows = [
                {header_map.get(k, k): v for k, v in row.items() if k is not None} for row in reader
            ]

        outcome = parse_leniently(RawProjectionRow, raw_rows)
        items: list[ProjectedStatLine] = []
        unmatched: list[UnmatchedProjectionRow] = []
        for parsed in outcome.items:
            position = _DEFENSE_SPELLINGS.get(parsed.pos.upper(), parsed.pos.upper())
            if position == "DEF":
                match_outcome = self._matcher.match_defense(parsed.team or parsed.player)
            else:
                hints = PlayerHints(
                    name=parsed.player, team=normalize_team(parsed.team), position=position
                )
                match_outcome = self._matcher.match_hints(hints)
            row_summary = {"player": parsed.player, "team": parsed.team or "", "pos": parsed.pos}
            best = match_outcome.matches[0] if match_outcome.matches else None
            if best is not None and best.confidence >= self._min_confidence:
                items.append(
                    ProjectedStatLine(
                        player_id=best.player_id,
                        season=season,
                        week=week,
                        source=self.name,
                        stats=parsed.to_stat_line(),
                        projected_points=parsed.proj_pts,
                        match_confidence=best.confidence,
                        match_method=best.method,
                    )
                )
                continue
            if best is not None:
                reason = (
                    f"only a weak match (confidence {best.confidence:.2f}, below "
                    f"{self._min_confidence:.2f}): {best.method}"
                )
            elif match_outcome.notes:
                reason = "; ".join(match_outcome.notes)
            else:
                reason = "no matching player"
            unmatched.append(
                UnmatchedProjectionRow(row=row_summary, reason=reason, source=self.name)
            )
            unmatched_log.info("unmatched [%s] %r (%s)", self.name, row_summary, reason)
        return ProjectionBatch(items=items, unmatched=unmatched)


@dataclass
class ProjectionImportReport:
    items: list[ProjectedStatLine] = field(default_factory=list)
    unmatched: list[UnmatchedProjectionRow] = field(default_factory=list)
    files_ok: list[str] = field(default_factory=list)
    files_failed: dict[str, str] = field(default_factory=dict)


def import_projections_dir(
    directory: Path,
    matcher: Matcher,
    *,
    season: int,
    week: int,
    min_confidence: float = MIN_CONFIDENCE,
) -> ProjectionImportReport:
    """Import every ``*.csv`` in ``directory``. One bad file never blocks the rest."""
    report = ProjectionImportReport()
    for path in sorted(directory.glob("*.csv")):
        source = CsvProjectionSource(path, matcher, min_confidence=min_confidence)
        try:
            batch = source.fetch(season=season, week=week)
        except ProjectionError as exc:
            log.warning("projections file %s failed: %s", path.name, exc)
            report.files_failed[path.name] = str(exc)
            continue
        report.files_ok.append(path.name)
        report.items.extend(batch.items)
        report.unmatched.extend(batch.unmatched)
    log.info(
        "projections: %d item(s) matched, %d unmatched, %d file(s) ok, %d failed",
        len(report.items),
        len(report.unmatched),
        len(report.files_ok),
        len(report.files_failed),
    )
    return report


def import_projections_file(
    path: Path,
    matcher: Matcher,
    *,
    season: int,
    week: int,
    min_confidence: float = MIN_CONFIDENCE,
) -> ProjectionBatch:
    """Import one specific CSV file (the CLI's ``--source`` override)."""
    return CsvProjectionSource(path, matcher, min_confidence=min_confidence).fetch(
        season=season, week=week
    )
