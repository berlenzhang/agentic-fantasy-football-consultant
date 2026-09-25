"""data.fantasycalc: the league-to-format mapping, parsing, and the one documented endpoint."""

import json
from pathlib import Path

import httpx
import pytest

from ffa.data.fantasycalc import FantasyCalcClient, parse_values, value_format
from ffa.data.news import SourceError
from ffa.http import HttpClient
from ffa.sleeper.models import League

FIXTURE = Path(__file__).parent / "fixtures" / "fantasycalc" / "values_redraft_1qb_12_ppr.json"


def league(slots: list[str], **kw: object) -> League:
    return League.model_validate(
        {
            "league_id": "L",
            "name": "t",
            "season": "2026",
            "status": "in_season",
            "roster_positions": [*slots, "BN"],
            **kw,
        }
    )


def test_the_format_comes_from_the_leagues_own_settings() -> None:
    plain = value_format(league(["QB", "RB", "WR"], total_rosters=12, scoring_settings={"rec": 1}))
    assert plain.params() == {
        "isDynasty": "false",
        "numQbs": 1,
        "numTeams": 12,
        "ppr": "1",
        "tep": "none",
    }
    sf = value_format(
        league(
            ["QB", "RB", "SUPER_FLEX"],
            total_rosters=11,
            scoring_settings={"rec": 0.5, "bonus_rec_te": 0.5},
            settings={"type": 2},
        )
    )
    assert (sf.is_dynasty, sf.num_qbs, sf.num_teams, sf.ppr, sf.tep) == (True, 2, 10, 0.5, "te+")
    two_qb = value_format(league(["QB", "QB"], total_rosters=16, scoring_settings={}))
    assert (two_qb.num_qbs, two_qb.num_teams, two_qb.ppr) == (2, 14, 0.0)


def test_values_are_keyed_by_sleeper_id_and_picks_are_skipped() -> None:
    values = parse_values(json.loads(FIXTURE.read_text()))
    assert "9221" in values and values["9221"].name == "Jahmyr Gibbs"
    assert all(v.position != "PICK" for v in values.values()) and len(values) == 6
    with pytest.raises(SourceError, match="list of values"):
        parse_values({"error": "nope"})


def test_the_client_calls_only_the_documented_endpoint_with_the_format() -> None:
    seen: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=FIXTURE.read_bytes())

    http = HttpClient(
        "https://api.fantasycalc.com",
        min_interval=0.0,
        client=httpx.Client(transport=httpx.MockTransport(respond)),
    )
    fmt = value_format(league(["QB", "RB"], total_rosters=12, scoring_settings={"rec": 1}))
    values = FantasyCalcClient(http).values(fmt)
    [request] = seen
    assert request.url.path == "/values/current"
    assert dict(request.url.params) == {
        "isDynasty": "false",
        "numQbs": "1",
        "numTeams": "12",
        "ppr": "1",
        "tep": "none",
    }
    assert len(values) == 6
