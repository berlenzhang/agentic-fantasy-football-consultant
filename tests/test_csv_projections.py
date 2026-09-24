"""CSV projection importer: column validation, header aliasing, matching, and the
"never drop a row silently" rule."""

from pathlib import Path

import pytest

from ffa.data.csv_projections import (
    CsvProjectionSource,
    ProjectionImportReport,
    import_projections_dir,
    import_projections_file,
)
from ffa.data.matching import Matcher
from ffa.data.projections import ProjectionError
from ffa.sleeper.models import Player


def player(pid: str, name: str, team: str, position: str) -> Player:
    first, _, last = name.partition(" ")
    return Player.model_validate(
        {
            "player_id": pid,
            "full_name": name,
            "first_name": first,
            "last_name": last,
            "team": team,
            "position": position,
            "fantasy_positions": [position],
        }
    )


PLAYERS = {
    p.player_id: p
    for p in [
        player("1", "Justin Jefferson", "MIN", "WR"),
        player("2", "Josh Allen", "BUF", "QB"),
    ]
}


@pytest.fixture
def matcher() -> Matcher:
    return Matcher(PLAYERS)


def write_csv(path: Path, text: str) -> Path:
    dedented = "\n".join(line.strip() for line in text.strip().splitlines())
    path.write_text(dedented + "\n", encoding="utf-8")
    return path


def test_happy_path_matches_and_carries_the_stat_line(tmp_path: Path, matcher: Matcher) -> None:
    csv_path = write_csv(
        tmp_path / "week3.csv",
        """
        player,team,pos,rec,rec_yd,rec_td,proj_pts
        Justin Jefferson,MIN,WR,7,95,1,22.5
        """,
    )
    batch = import_projections_file(csv_path, matcher, season=2026, week=3)
    assert batch.unmatched == []
    assert len(batch.items) == 1
    item = batch.items[0]
    assert item.player_id == "1"
    assert item.season == 2026
    assert item.week == 3
    assert item.source == "week3.csv"
    assert item.stats.rec == 7.0
    assert item.stats.rec_yd == 95.0
    assert item.stats.rec_td == 1.0
    assert item.projected_points == 22.5
    assert item.match_method == "name+team"


def test_header_aliases_are_recognized(tmp_path: Path, matcher: Matcher) -> None:
    csv_path = write_csv(
        tmp_path / "week3.csv",
        """
        Player Name,Tm,Position,Fpts
        Josh Allen,BUF,QB,24.0
        """,
    )
    batch = import_projections_file(csv_path, matcher, season=2026, week=3)
    assert len(batch.items) == 1
    assert batch.items[0].player_id == "2"
    assert batch.items[0].projected_points == 24.0


def test_missing_required_column_raises_before_any_row_is_parsed(
    tmp_path: Path, matcher: Matcher
) -> None:
    csv_path = write_csv(
        tmp_path / "bad.csv",
        """
        player,team
        Justin Jefferson,MIN
        """,
    )
    with pytest.raises(ProjectionError, match="pos"):
        import_projections_file(csv_path, matcher, season=2026, week=3)


def test_an_unmatched_row_is_kept_and_reasoned_not_dropped(
    tmp_path: Path, matcher: Matcher
) -> None:
    csv_path = write_csv(
        tmp_path / "week3.csv",
        """
        player,team,pos,rec
        Someone Unknown,MIN,WR,5
        """,
    )
    batch = import_projections_file(csv_path, matcher, season=2026, week=3)
    assert batch.items == []
    assert len(batch.unmatched) == 1
    assert batch.unmatched[0].row["player"] == "Someone Unknown"
    assert batch.unmatched[0].reason


def test_a_schema_invalid_row_is_skipped_without_sinking_the_file(
    tmp_path: Path, matcher: Matcher
) -> None:
    csv_path = write_csv(
        tmp_path / "week3.csv",
        """
        player,team,pos,rec_yd
        Justin Jefferson,MIN,WR,not-a-number
        Josh Allen,BUF,QB,0
        """,
    )
    batch = import_projections_file(csv_path, matcher, season=2026, week=3)
    # The bad row never reaches matching at all: it's neither matched nor "unmatched".
    assert [item.player_id for item in batch.items] == ["2"]
    assert batch.unmatched == []


def test_blank_optional_columns_default_to_zero(tmp_path: Path, matcher: Matcher) -> None:
    csv_path = write_csv(
        tmp_path / "week3.csv",
        """
        player,team,pos,rec,rec_yd,proj_pts
        Justin Jefferson,MIN,WR,,,
        """,
    )
    batch = import_projections_file(csv_path, matcher, season=2026, week=3)
    assert len(batch.items) == 1
    item = batch.items[0]
    assert item.stats.rec == 0.0
    assert item.stats.rec_yd == 0.0
    assert item.projected_points is None


def test_import_projections_dir_isolates_one_bad_file_from_the_rest(
    tmp_path: Path, matcher: Matcher
) -> None:
    write_csv(tmp_path / "good.csv", "player,team,pos,rec\nJustin Jefferson,MIN,WR,7\n")
    write_csv(tmp_path / "bad.csv", "player,team\nJustin Jefferson,MIN\n")
    (tmp_path / "README.md").write_text("not a csv", encoding="utf-8")

    report = import_projections_dir(tmp_path, matcher, season=2026, week=3)
    assert isinstance(report, ProjectionImportReport)
    assert report.files_ok == ["good.csv"]
    assert "bad.csv" in report.files_failed
    assert len(report.items) == 1
    assert report.items[0].player_id == "1"


def test_source_name_is_the_filename(tmp_path: Path, matcher: Matcher) -> None:
    csv_path = write_csv(tmp_path / "fantasypros_2026_wk03.csv", "player,pos\nJosh Allen,QB\n")
    source = CsvProjectionSource(csv_path, matcher)
    assert source.name == "fantasypros_2026_wk03.csv"


def test_defense_and_kicker_rows_carry_the_sources_own_points(tmp_path: Path) -> None:
    players = {
        **PLAYERS,
        "BUF": Player.model_validate(
            {
                "player_id": "BUF",
                "first_name": "Buffalo",
                "last_name": "Bills",
                "team": "BUF",
                "position": "DEF",
            }
        ),
        "9": player("9", "Tyler Bass", "BUF", "K"),
    }
    path = write_csv(
        tmp_path / "p.csv",
        "player,team,pos,proj_pts\n"
        "Buffalo Bills,BUF,DST,8.5\n"
        "Bills D/ST,,D/ST,7.0\n"
        "Tyler Bass,BUF,K,9.1\n",
    )
    batch = CsvProjectionSource(path, Matcher(players)).fetch(season=2026, week=3)
    # a defense is matched by its team (Sleeper's DEF player id is the team code): by the team
    # column, or without one by the name; the kicker by name like any other player
    assert [(i.player_id, i.projected_points, i.match_method) for i in batch.items] == [
        ("BUF", 8.5, "defense team"),
        ("BUF", 7.0, "defense team"),
        ("9", 9.1, "name+team"),
    ]
    assert batch.unmatched == []
