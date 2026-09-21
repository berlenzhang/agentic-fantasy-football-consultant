import pytest

from ffa.data.teams import CODE_ALIASES, TEAM_WORDS, TEAMS, normalize_team

# The codes Sleeper uses (checked against its live player data).
SLEEPER_CODES = {
    "ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE", "DAL", "DEN", "DET", "GB", "HOU",
    "IND", "JAX", "KC", "LAC", "LAR", "LV", "MIA", "MIN", "NE", "NO", "NYG", "NYJ", "PHI", "PIT",
    "SEA", "SF", "TB", "TEN", "WAS",
}  # fmt: skip


def test_there_are_thirty_two_teams_with_sleepers_codes() -> None:
    assert set(TEAMS) == SLEEPER_CODES


def test_every_alias_points_at_a_real_team_and_is_not_itself_a_team() -> None:
    assert set(CODE_ALIASES.values()) <= set(TEAMS)
    assert set(CODE_ALIASES).isdisjoint(TEAMS)


@pytest.mark.parametrize(
    ("value", "code"),
    [
        ("KC", "KC"),
        ("kc", "KC"),
        (" SF ", "SF"),
        ("LA", "LAR"),  # nflverse's spelling of the Rams
        ("OAK", "LV"),  # a stale code Sleeper still has on old players
        ("WSH", "WAS"),
        ("JAC", "JAX"),
        ("Chiefs", "KC"),
        ("Kansas City", "KC"),
        ("Kansas City Chiefs", "KC"),
        ("49ers", "SF"),
        ("los angeles rams", "LAR"),
        ("New York Giants", "NYG"),
    ],
)
def test_normalize_team_understands_codes_aliases_and_names(value: str, code: str) -> None:
    assert normalize_team(value) == code


@pytest.mark.parametrize("value", [None, "", "   ", "ZZZ", "Los Angeles", "New York", "Football"])
def test_unknown_or_ambiguous_teams_are_none(value: str | None) -> None:
    assert normalize_team(value) is None


def test_a_city_shared_by_two_teams_is_not_a_team_word() -> None:
    assert "los angeles" not in TEAM_WORDS
    assert "new york" not in TEAM_WORDS
    assert TEAM_WORDS["rams"] == "LAR" and TEAM_WORDS["giants"] == "NYG"
    assert TEAM_WORDS["kansas city"] == "KC" and TEAM_WORDS["chiefs"] == "KC"
