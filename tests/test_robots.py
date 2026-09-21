import httpx
import pytest

from ffa.data.robots import RobotsDisallowedError, RobotsGate
from ffa.http import BlockedError, HttpClient

ROBOTS = """
User-agent: *
Disallow: /private/
Disallow: /*/download
Allow: /private/public-note

User-agent: ffa-news
Disallow: /no-ffa/
"""


def gate_for(routes: dict[str, httpx.Response | Exception]) -> tuple[RobotsGate, list[str]]:
    """A gate whose robots.txt fetches are served from ``routes`` (keyed by URL)."""
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        answer = routes.get(str(request.url), httpx.Response(404))
        if isinstance(answer, Exception):
            raise answer
        return answer

    fetcher = HttpClient(
        "",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=lambda _s: None,
        max_attempts=2,
        min_interval=0.0,
    )
    return RobotsGate(fetcher), seen


def robots(text: str = ROBOTS) -> httpx.Response:
    return httpx.Response(200, text=text)


def test_obeys_the_group_for_our_user_agent_over_the_wildcard_group() -> None:
    gate, _ = gate_for({"https://a.test/robots.txt": robots()})
    assert gate.allowed("https://a.test/feed.xml")
    assert not gate.allowed("https://a.test/no-ffa/page")  # ffa-news group names this
    assert gate.allowed("https://a.test/private/x")  # ...and the * group no longer applies to us


def test_wildcard_group_applies_when_no_group_names_us() -> None:
    text = "User-agent: *\nDisallow: /private/\nDisallow: /*/download\nAllow: /private/ok\n"
    gate, _ = gate_for({"https://a.test/robots.txt": robots(text)})
    assert not gate.allowed("https://a.test/private/x")
    assert gate.allowed("https://a.test/private/ok")
    assert not gate.allowed("https://a.test/org/repo/releases/download/x.csv")  # * in a path
    assert gate.allowed("https://a.test/org/repo/releases/tag/x")


def test_dollar_anchor_and_wildcards_are_understood() -> None:
    text = "User-agent: *\nDisallow: /*.json$\n"
    gate, _ = gate_for({"https://a.test/robots.txt": robots(text)})
    assert not gate.allowed("https://a.test/data/feed.json")
    assert gate.allowed("https://a.test/data/feed.json.bak")


def test_a_missing_robots_txt_means_allow_all() -> None:
    gate, _ = gate_for({})  # 404 for everything
    assert gate.allowed("https://a.test/anything")


def test_other_4xx_also_means_allow_all() -> None:
    gate, _ = gate_for({"https://a.test/robots.txt": httpx.Response(403)})
    assert gate.allowed("https://a.test/anything")


@pytest.mark.parametrize(
    "outcome", [httpx.Response(503), httpx.Response(500), httpx.ConnectTimeout("down")]
)
def test_an_unreachable_robots_txt_means_disallow(outcome: httpx.Response | Exception) -> None:
    gate, _ = gate_for({"https://a.test/robots.txt": outcome})
    assert not gate.allowed("https://a.test/feed.xml")
    with pytest.raises(RobotsDisallowedError, match="unreachable"):
        gate.check("https://a.test/feed.xml")


def test_check_raises_a_blocked_error_that_names_the_url() -> None:
    gate, _ = gate_for({"https://a.test/robots.txt": robots("User-agent: *\nDisallow: /\n")})
    with pytest.raises(BlockedError, match=r"a\.test/feed\.xml"):
        gate.check("https://a.test/feed.xml")
    gate2, _ = gate_for({"https://a.test/robots.txt": robots("User-agent: *\nAllow: /\n")})
    gate2.check("https://a.test/feed.xml")  # no exception


def test_rules_are_fetched_once_per_origin_and_kept_per_origin() -> None:
    gate, seen = gate_for(
        {
            "https://a.test/robots.txt": robots("User-agent: *\nDisallow: /\n"),
            "https://b.test/robots.txt": robots("User-agent: *\nAllow: /\n"),
        }
    )
    for _ in range(3):
        assert not gate.allowed("https://a.test/x")
        assert gate.allowed("https://b.test/x")
    assert sorted(seen) == ["https://a.test/robots.txt", "https://b.test/robots.txt"]


def test_http_and_https_are_different_origins() -> None:
    gate, seen = gate_for({})
    gate.allowed("http://a.test/x")
    gate.allowed("https://a.test/x")
    assert len(seen) == 2


def test_robots_txt_redirects_are_followed() -> None:
    gate, _ = gate_for(
        {
            "https://a.test/robots.txt": httpx.Response(
                301, headers={"location": "https://www.a.test/robots.txt"}
            ),
            "https://www.a.test/robots.txt": robots("User-agent: *\nDisallow: /\n"),
        }
    )
    assert not gate.allowed("https://a.test/x")


def test_the_gate_can_guard_a_client_including_redirect_hops() -> None:
    gate, _ = gate_for(
        {
            "https://a.test/robots.txt": robots("User-agent: *\nAllow: /\n"),
            "https://cdn.test/robots.txt": robots("User-agent: *\nDisallow: /\n"),
        }
    )
    reached: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        reached.append(str(request.url))
        if request.url.host == "a.test":
            return httpx.Response(302, headers={"location": "https://cdn.test/file"})
        return httpx.Response(200, content=b"data")

    client = HttpClient(
        "",
        guard=gate.check,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=lambda _s: None,
        min_interval=0.0,
    )
    with pytest.raises(RobotsDisallowedError, match=r"cdn\.test"):
        client.get_bytes("https://a.test/file", max_redirects=2)
    assert reached == ["https://a.test/file"]  # the redirect target was never requested
