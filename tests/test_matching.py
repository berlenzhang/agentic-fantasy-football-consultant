from datetime import UTC, datetime

import pytest

from ffa.data.matching import (
    MIN_CONFIDENCE,
    Matcher,
    MatchOutcome,
    name_key,
    tokenize,
    tokenize_cased,
)
from ffa.data.news import PlayerHints, RawNewsItem
from ffa.sleeper.models import Player

NOW = datetime(2026, 9, 21, 12, 0, tzinfo=UTC)


def player(pid: str, name: str, team: str | None, position: str = "WR", **extra: object) -> Player:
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
            **extra,
        }
    )


def defense(team: str, city: str, nickname: str) -> Player:
    return Player.model_validate(
        {
            "player_id": team,
            "first_name": city,
            "last_name": nickname,
            "team": team,
            "position": "DEF",
            "fantasy_positions": ["DEF"],
        }
    )


PLAYERS = {
    p.player_id: p
    for p in [
        player("1", "Patrick Mahomes", "KC", "QB", gsis_id="00-0033873"),
        player("2", "Travis Kelce", "KC", "TE"),
        player("3", "Josh Allen", "BUF", "QB"),
        player("4", "Marvin Harrison Jr.", "ARI", "WR"),
        player("5", "A.J. Brown", "PHI", "WR"),
        player("6", "D'Andre Swift", "CHI", "RB"),
        player("7", "Mike Williams", "NYJ", "WR"),
        player("8", "Mike Williams", "LAC", "WR"),
        player("9", "Hollywood Brown", "KC", "WR"),
        player("10", "Marquise Brown", "KC", "WR"),
        player("11", "Amon-Ra St. Brown", "DET", "WR"),
        player("12", "Michael Penix Jr.", "ATL", "QB"),
        player("13", "Cooper Kupp", "LAR", "WR"),
        player("14", "Retired Guy", None, "QB"),  # no team: not indexed unless rostered
        player("15", "Lineman Larry", "KC", "OL"),  # not a fantasy position
        player("16", "Michael Carter", "TEN", "RB"),
        player("17", "Daniel Jones", "IND", "QB"),
        player("18", "Erick All", "CIN", "TE"),
        player("19", "Kenneth Walker", "KC", "RB"),
        player("20", "Dallas Goedert", "PHI", "TE"),
        player("21", "Jalen Hurts", "PHI", "QB"),
        defense("KC", "Kansas City", "Chiefs"),
        defense("BUF", "Buffalo", "Bills"),
    ]
}


def item(
    headline: str,
    summary: str = "",
    *,
    team_hint: str | None = None,
    player_id: str | None = None,
    hints: PlayerHints | None = None,
) -> RawNewsItem:
    return RawNewsItem(
        source="test",
        url="https://example.test/a",
        published_at=NOW,
        headline=headline,
        summary=summary,
        fetched_at=NOW,
        team_hint=team_hint,
        player_id=player_id,
        hints=hints,
    )


@pytest.fixture(scope="module")
def matcher() -> Matcher:
    return Matcher(PLAYERS)


def ids(outcome: MatchOutcome, floor: float = 0.0) -> dict[str, float]:
    return {m.player_id: m.confidence for m in outcome.matches if m.confidence >= floor}


# -- tokenizing ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "key"),
    [
        ("A.J. Brown", "aj brown"),
        ("D'Andre Swift", "dandre swift"),
        ("D\u2019Andre Swift", "dandre swift"),  # curly apostrophe, as real headlines have
        ("Amon-Ra St. Brown", "amon ra st brown"),
        ("Marvin Harrison Jr.", "marvin harrison"),
        ("Patrick Mahomes II", "patrick mahomes"),
        ("Jesús Fernández", "jesus fernandez"),
        ("  Cooper   KUPP ", "cooper kupp"),
    ],
)
def test_name_keys_normalize_punctuation_case_accents_and_suffixes(raw: str, key: str) -> None:
    assert name_key(raw) == key


def test_tokenize_splits_hyphens_and_drops_periods() -> None:
    assert tokenize("T.J. Hockenson (Vikings) - out!") == ["tj", "hockenson", "vikings", "out"]


# -- free text ---------------------------------------------------------------------------


def test_a_full_name_matches_with_the_base_confidence(matcher: Matcher) -> None:
    outcome = matcher.match(item("Patrick Mahomes limited in practice"))
    assert ids(outcome) == {"1": 0.85}
    assert outcome.matches[0].method == "exact"


def test_a_team_feed_adds_evidence(matcher: Matcher) -> None:
    outcome = matcher.match(item("Patrick Mahomes limited in practice", team_hint="KC"))
    assert ids(outcome) == {"1": 1.0}
    assert outcome.matches[0].method == "exact+team"


def test_a_team_mentioned_in_the_text_is_also_evidence(matcher: Matcher) -> None:
    assert ids(matcher.match(item("Chiefs QB Patrick Mahomes questionable"))) == {"1": 1.0}
    assert ids(matcher.match(item("Kansas City star Patrick Mahomes questionable"))) == {"1": 1.0}


def test_mentioning_only_other_teams_is_a_conflict(matcher: Matcher) -> None:
    # Bills QB Josh Allen vs. a Jaguars linebacker of the same name: only "Jaguars" appears.
    outcome = matcher.match(item("Jaguars linebacker Josh Allen sacks Dolphins QB"))
    assert ids(outcome) == {"3": pytest.approx(0.85 - 0.25)}
    assert ids(outcome, MIN_CONFIDENCE) != {}  # exactly at the cut-off: shown, with the score


def test_a_mention_that_includes_his_team_is_not_a_conflict(matcher: Matcher) -> None:
    assert ids(matcher.match(item("Chiefs prepare for Bills QB Josh Allen"))) == {"3": 1.0}


@pytest.mark.parametrize(
    "headline",
    [
        "Marvin Harrison Jr. catches two touchdowns",
        "Marvin Harrison catches two touchdowns",
        "MARVIN HARRISON JR. CATCHES TWO TOUCHDOWNS",
    ],
)
def test_suffixes_and_case_do_not_matter(matcher: Matcher, headline: str) -> None:
    assert list(ids(matcher.match(item(headline)))) == ["4"]


@pytest.mark.parametrize(
    ("headline", "pid"),
    [
        ("A.J. Brown practices fully", "5"),
        ("AJ Brown practices fully", "5"),
        ("D\u2019Andre Swift ruled out", "6"),
        ("D'Andre Swift ruled out", "6"),
        ("Amon-Ra St. Brown returns", "11"),
        ("Amon Ra St Brown returns", "11"),
    ],
)
def test_punctuation_variants_find_the_same_player(
    matcher: Matcher, headline: str, pid: str
) -> None:
    assert pid in ids(matcher.match(item(headline)))


def test_a_misspelled_name_matches_fuzzily_with_lower_confidence(matcher: Matcher) -> None:
    outcome = matcher.match(item("Patrik Mahomes questionable for Sunday"))
    (match,) = outcome.matches
    assert (match.player_id, match.method) == ("1", "fuzzy")
    assert 0.55 <= match.confidence < 0.85
    boosted = matcher.match(item("Patrik Mahomes questionable for Sunday", team_hint="KC"))
    assert boosted.matches[0].confidence == pytest.approx(match.confidence + 0.15)
    assert boosted.matches[0].method == "fuzzy+team"


def test_a_bare_surname_needs_team_backing(matcher: Matcher) -> None:
    assert matcher.match(item("Kelce questionable for Sunday")).matches == []
    outcome = matcher.match(item("Kelce questionable for Sunday", team_hint="KC"))
    (match,) = outcome.matches
    assert (match.player_id, match.confidence, match.method) == ("2", 0.60, "surname+team")


def test_a_nickname_falls_back_to_surname_plus_team(matcher: Matcher) -> None:
    outcome = matcher.match(item("Pat Mahomes throws three scores", team_hint="KC"))
    assert [(m.player_id, m.method) for m in outcome.matches] == [("1", "surname+team")]


def test_two_players_sharing_a_surname_on_one_team_are_ambiguous_not_guessed(
    matcher: Matcher,
) -> None:
    outcome = matcher.match(item("Brown out again", team_hint="KC"))  # Hollywood or Marquise?
    assert outcome.matches == []
    assert any("ambiguous mention 'brown'" in n for n in outcome.notes)


def test_a_shared_full_name_is_resolved_by_team_evidence(matcher: Matcher) -> None:
    outcome = matcher.match(item("Jets WR Mike Williams limited"))
    top = outcome.matches[0]
    assert (top.player_id, top.confidence) == ("7", 1.0)
    assert ids(outcome, MIN_CONFIDENCE) == {"7": 1.0}  # the Chargers' Williams is far below


def test_a_shared_full_name_with_no_evidence_is_ambiguous(matcher: Matcher) -> None:
    outcome = matcher.match(item("Mike Williams limited in practice"))
    assert ids(outcome, MIN_CONFIDENCE) == {}
    assert any("ambiguous mention" in n for n in outcome.notes)


def test_one_item_can_be_about_several_players(matcher: Matcher) -> None:
    outcome = matcher.match(item("Patrick Mahomes and Travis Kelce both practice", team_hint="KC"))
    assert set(ids(outcome, MIN_CONFIDENCE)) == {"1", "2"}


def test_a_full_name_is_not_also_counted_by_its_surname(matcher: Matcher) -> None:
    outcome = matcher.match(item("Patrick Mahomes hurt", team_hint="KC"))
    assert [m.method for m in outcome.matches] == ["exact+team"]


def test_team_defenses_match_by_team_word_and_defense(matcher: Matcher) -> None:
    for headline in (
        "Chiefs defense allowed 14",
        "Kansas City defense dominant",
        "Chiefs D/ST play",
    ):
        outcome = matcher.match(item(headline))
        assert ids(outcome) == {"KC": 1.0}, headline
    assert (
        matcher.match(item("Chiefs win again")).matches == []
    )  # a team mention alone is not DEF news


def test_unrelated_text_matches_nothing(matcher: Matcher) -> None:
    assert matcher.match(item("Weather delays kickoff in Green Bay")).matches == []


def test_players_off_a_team_and_non_fantasy_positions_are_not_indexed(matcher: Matcher) -> None:
    assert matcher.match(item("Retired Guy returns")).matches == []
    assert matcher.match(item("Lineman Larry starts", team_hint="KC")).matches == []


def test_rostered_players_are_indexed_even_with_no_team() -> None:
    matcher = Matcher(PLAYERS, always_include={"14"})
    assert ids(matcher.match(item("Retired Guy signs with a new team"))) == {"14": 0.85}


# -- other paths --------------------------------------------------------------------------


def test_a_source_supplied_player_id_is_certain(matcher: Matcher) -> None:
    outcome = matcher.match(item("whatever", player_id="2"))
    assert [(m.player_id, m.confidence, m.method) for m in outcome.matches] == [
        ("2", 1.0, "source_id")
    ]


def test_an_unknown_source_supplied_id_is_reported(matcher: Matcher) -> None:
    outcome = matcher.match(item("whatever", player_id="nope"))
    assert outcome.matches == [] and "unknown player id" in outcome.notes[0]


def hinted(**hints: str) -> RawNewsItem:
    return item("official report row", hints=PlayerHints(**hints))


def test_a_gsis_id_is_the_strongest_structured_match(matcher: Matcher) -> None:
    outcome = matcher.match(hinted(gsis_id="00-0033873", name="Someone Else", team="ZZZ"))
    assert [(m.player_id, m.confidence, m.method) for m in outcome.matches] == [
        ("1", 0.98, "gsis_id")
    ]


def test_name_and_team_match_when_sleeper_has_no_gsis_id(matcher: Matcher) -> None:
    outcome = matcher.match(hinted(gsis_id="00-9999999", name="Travis Kelce", team="KC"))
    assert [(m.player_id, m.confidence, m.method) for m in outcome.matches] == [
        ("2", 0.95, "name+team")
    ]


@pytest.mark.parametrize(
    ("name", "team", "pid"),
    [
        ("Cooper Kupp", "LA", "13"),  # nflverse spells the Rams "LA"; Sleeper says LAR
        ("Michael Penix Jr.", "ATL", "12"),
        ("Marvin Harrison Jr.", "ARI", "4"),
        ("Amon-Ra St. Brown", "DET", "11"),
    ],
)
def test_team_aliases_and_suffixes_are_normalized(
    matcher: Matcher, name: str, team: str, pid: str
) -> None:
    assert ids(matcher.match(hinted(name=name, team=team))) == {pid: 0.95}


def test_a_name_on_a_different_team_than_the_source_says_is_a_weak_match(matcher: Matcher) -> None:
    outcome = matcher.match(hinted(name="Travis Kelce", team="DAL"))
    assert [(m.confidence, m.method) for m in outcome.matches] == [(0.65, "name(team differs)")]
    assert outcome.matches[0].confidence >= MIN_CONFIDENCE


def test_a_shared_name_is_split_by_team_then_position(matcher: Matcher) -> None:
    assert ids(matcher.match(hinted(name="Mike Williams", team="LAC"))) == {"8": 0.95}
    outcome = matcher.match(hinted(name="Mike Williams"))  # no team: cannot tell
    assert outcome.matches == [] and "ambiguous name" in outcome.notes[0]


def test_a_misspelled_hint_name_is_fuzzy_matched_within_the_team(matcher: Matcher) -> None:
    outcome = matcher.match(hinted(name="Travis Kelse", team="KC"))
    assert [(m.player_id, m.confidence, m.method) for m in outcome.matches] == [
        ("2", 0.80, "fuzzy+team")
    ]
    assert matcher.match(hinted(name="Travis Kelse", team="DAL")).matches == []


def test_an_unmatched_hint_says_who_it_could_not_find(matcher: Matcher) -> None:
    outcome = matcher.match(hinted(name="Nobody Real", team="KC"))
    assert outcome.matches == []
    assert outcome.notes == ["no indexed player named 'Nobody Real' on KC"]


def test_hints_without_a_name_or_known_id_are_reported(matcher: Matcher) -> None:
    outcome = matcher.match(hinted(gsis_id="00-1234567"))
    assert outcome.matches == [] and outcome.notes


# -- regressions found by running the matcher on real headlines ----------------------------


def test_tokenize_cased_records_capitalization_and_adjacency() -> None:
    words = tokenize_cased("Ken Walker Earns Honors. Walker ran, Amon-Ra rested")
    assert [(w.token, w.capitalized, w.joined) for w in words] == [
        ("ken", True, False),
        ("walker", True, True),
        ("earns", True, True),
        ("honors", True, True),
        ("walker", True, False),  # a sentence boundary separates it from "Honors"
        ("ran", False, True),
        ("amon", True, False),  # a comma separates it from "ran"
        ("ra", True, True),  # the hyphen joins the halves of one word
        ("rested", False, True),
    ]


def test_a_surname_is_not_borrowed_from_a_stranger_with_the_same_last_name(
    matcher: Matcher,
) -> None:
    # Jalen Carter (a Titans-opposing lineman, not a fantasy player) is not RB Michael Carter,
    # and neither is the bare "Carter" later in the same article.
    text = "Jalen Carter stepped up against the Titans. Carter ended up hurt."
    assert ids(matcher.match(item("Carter scare in Eagles-Titans", text))) == {}


def test_someone_elses_full_name_beside_a_shared_surname_is_not_attributed(
    matcher: Matcher,
) -> None:
    # Chris Jones (a Chiefs lineman) is not QB Daniel Jones, even with the Colts in the headline.
    assert ids(matcher.match(item("Chiefs-Colts inactives: Chris Jones will play"))) == {}


def test_a_position_or_team_word_before_a_surname_is_fine(matcher: Matcher) -> None:
    assert list(ids(matcher.match(item("Titans RB Carter questionable")))) == ["16"]
    assert list(ids(matcher.match(item("Titans Carter questionable")))) == ["16"]


def test_a_shortened_first_name_still_finds_the_player(matcher: Matcher) -> None:
    # "Ken" is Kenneth; the later "Walker" starts a new sentence, so "Honors" is not a first name.
    outcome = matcher.match(
        item(
            'Ken Walker Earns AFC "Offensive Player of the Week" Honors',
            "Walker ran for 191.",
            team_hint="KC",
        )
    )
    assert [(m.player_id, m.method) for m in outcome.matches] == [("19", "surname+team")]


def test_a_surname_that_is_an_everyday_word_needs_capitalization(matcher: Matcher) -> None:
    # Erick All (Bengals): the lowercase word "all" must not be read as his surname.
    assert matcher.match(item("Bengals win with all hands on deck")).matches == []


def test_a_city_inside_a_players_name_is_not_a_team_mention(matcher: Matcher) -> None:
    # "Dallas" here is Goedert's first name. It must not count as the Cowboys, which would
    # make Hurts look like a player the item is "about other teams" for.
    outcome = matcher.match(item("Jalen Hurts and Dallas Goedert practiced Friday"))
    assert ids(outcome) == {"21": 0.85, "20": 0.85}


def test_naming_a_real_city_as_a_team_is_still_evidence(matcher: Matcher) -> None:
    assert ids(matcher.match(item("Dallas travels as Eagles QB Jalen Hurts warms up")))["21"] == 1.0


def test_a_conflict_needs_the_item_to_be_about_one_or_two_other_teams(matcher: Matcher) -> None:
    two_teams = ids(matcher.match(item("Chiefs and Bills fans: Cooper Kupp was quiet")))
    many_teams = ids(
        matcher.match(item("Chiefs, Bills, Dolphins and Saints: Cooper Kupp was quiet"))
    )
    assert two_teams == {"13": pytest.approx(0.60)}  # 0.85 - 0.25: this item is about those teams
    assert many_teams == {"13": pytest.approx(0.85)}  # a roundup says nothing about him
