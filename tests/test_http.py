from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from conftest import FakeClock, age_cache
from ffa.cache import DiskCache
from ffa.http import BlockedError, HttpClient, HttpError, NotFoundError

Handler = Callable[[httpx.Request], httpx.Response]


def make_client(
    handler: Handler,
    clock: FakeClock,
    *,
    cache_dir: Path | None = None,
    refresh: bool = False,
    min_interval: float = 0.0,
    max_attempts: int = 4,
) -> HttpClient:
    return HttpClient(
        "https://api.example.test/v1",
        cache=DiskCache(cache_dir) if cache_dir else None,
        refresh=refresh,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        jitter=lambda: 1.0,  # full-length backoff, so delays are predictable
        min_interval=min_interval,
        max_attempts=max_attempts,
    )


class Script:
    """A handler that answers with a scripted sequence of responses or errors."""

    def __init__(self, *steps: httpx.Response | Exception) -> None:
        self.steps = list(steps)
        self.calls = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        step = self.steps[min(self.calls, len(self.steps) - 1)]
        self.calls += 1
        if isinstance(step, Exception):
            raise step
        return step


def ok(payload: object = None) -> httpx.Response:
    return httpx.Response(200, json={"ok": True} if payload is None else payload)


# -- retry and backoff -----------------------------------------------------------


def test_retries_5xx_with_exponential_backoff_then_succeeds(clock: FakeClock) -> None:
    script = Script(httpx.Response(503), httpx.Response(502), ok())
    assert make_client(script, clock).get_json("/x") == {"ok": True}
    assert script.calls == 3
    assert clock.sleeps == [0.5, 1.0]


def test_retries_transport_errors(clock: FakeClock) -> None:
    script = Script(httpx.ConnectTimeout("slow"), httpx.ReadError("reset"), ok())
    assert make_client(script, clock).get_json("/x") == {"ok": True}
    assert script.calls == 3


def test_gives_up_after_max_attempts(clock: FakeClock) -> None:
    script = Script(httpx.Response(500))
    with pytest.raises(HttpError) as caught:
        make_client(script, clock, max_attempts=3).get_json("/x")
    assert script.calls == 3
    assert caught.value.status_code == 500
    assert "gave up after 3 attempts" in str(caught.value)


def test_backoff_is_capped(clock: FakeClock) -> None:
    script = Script(httpx.Response(500))
    client = make_client(script, clock, max_attempts=8)
    with pytest.raises(HttpError):
        client.get_json("/x")
    assert max(clock.sleeps) == 8.0


def test_429_honors_retry_after(clock: FakeClock) -> None:
    script = Script(httpx.Response(429, headers={"Retry-After": "7"}), ok())
    make_client(script, clock).get_json("/x")
    assert clock.sleeps == [7.0]


@pytest.mark.parametrize("status", [400, 401, 403, 422])
def test_client_errors_are_not_retried(clock: FakeClock, status: int) -> None:
    script = Script(httpx.Response(status))
    with pytest.raises(HttpError) as caught:
        make_client(script, clock).get_json("/x")
    assert script.calls == 1
    assert caught.value.status_code == status


def test_404_raises_not_found_without_retry_and_ignores_body(clock: FakeClock) -> None:
    # Sleeper's 404 bodies are HTML or "null"; they must never be parsed.
    script = Script(httpx.Response(404, text="<!DOCTYPE html><html>"))
    with pytest.raises(NotFoundError):
        make_client(script, clock).get_json("/x")
    assert script.calls == 1


def test_invalid_json_on_200_is_an_error(clock: FakeClock) -> None:
    script = Script(httpx.Response(200, text="<html>maintenance</html>"))
    with pytest.raises(HttpError, match="not valid JSON"):
        make_client(script, clock).get_json("/x")


def test_json_null_is_a_valid_response(clock: FakeClock) -> None:
    assert make_client(Script(httpx.Response(200, text="null")), clock).get_json("/x") is None


# -- throttling --------------------------------------------------------------------


def test_requests_are_spaced_by_min_interval(clock: FakeClock) -> None:
    client = make_client(Script(ok()), clock, min_interval=0.5)
    for _ in range(4):
        client.get_json("/x")
    assert clock.sleeps == [0.5, 0.5, 0.5]  # none before the first request


def test_no_extra_wait_once_the_interval_has_already_passed(clock: FakeClock) -> None:
    client = make_client(Script(ok()), clock, min_interval=0.5)
    client.get_json("/x")
    clock.now += 10
    client.get_json("/x")
    assert clock.sleeps == []


def test_retries_count_against_the_throttle(clock: FakeClock) -> None:
    script = Script(httpx.Response(503), ok())
    make_client(script, clock, min_interval=2.0).get_json("/x")
    # backoff (0.5s) is shorter than the 2s interval, so the throttle tops it up
    assert clock.sleeps == [0.5, 1.5]


# -- caching -----------------------------------------------------------------------


def test_fresh_cache_skips_the_network(clock: FakeClock, tmp_path: Path) -> None:
    script = Script(ok({"n": 1}), ok({"n": 2}))
    client = make_client(script, clock, cache_dir=tmp_path)
    assert client.get_json("/x", ttl=60) == {"n": 1}
    assert client.get_json("/x", ttl=60) == {"n": 1}
    assert script.calls == 1


def test_expired_cache_refetches(clock: FakeClock, tmp_path: Path) -> None:
    script = Script(ok({"n": 1}), ok({"n": 2}))
    client = make_client(script, clock, cache_dir=tmp_path)
    client.get_json("/x", ttl=60)
    age_cache(tmp_path, 61)
    assert client.get_json("/x", ttl=60) == {"n": 2}
    assert script.calls == 2


def test_no_ttl_means_no_caching(clock: FakeClock, tmp_path: Path) -> None:
    script = Script(ok())
    client = make_client(script, clock, cache_dir=tmp_path)
    client.get_json("/x")
    client.get_json("/x")
    assert script.calls == 2
    assert list(tmp_path.iterdir()) == []


def test_refresh_bypasses_reads_but_still_writes(clock: FakeClock, tmp_path: Path) -> None:
    script = Script(ok({"n": 1}), ok({"n": 2}))
    make_client(script, clock, cache_dir=tmp_path).get_json("/x", ttl=60)
    refreshing = make_client(script, clock, cache_dir=tmp_path, refresh=True)
    assert refreshing.get_json("/x", ttl=60) == {"n": 2}
    assert script.calls == 2
    assert make_client(Script(ok({"n": 3})), clock, cache_dir=tmp_path).get_json("/x", ttl=60) == {
        "n": 2
    }


def test_cache_is_keyed_by_query_params(clock: FakeClock, tmp_path: Path) -> None:
    script = Script(ok({"limit": 5}), ok({"limit": 10}))
    client = make_client(script, clock, cache_dir=tmp_path)
    assert client.get_json("/x", params={"limit": 5}, ttl=60) == {"limit": 5}
    assert client.get_json("/x", params={"limit": 10}, ttl=60) == {"limit": 10}
    assert client.get_json("/x", params={"limit": 5}, ttl=60) == {"limit": 5}
    assert script.calls == 2


def test_errors_and_404s_are_never_cached(clock: FakeClock, tmp_path: Path) -> None:
    client = make_client(Script(httpx.Response(404)), clock, cache_dir=tmp_path)
    with pytest.raises(NotFoundError):
        client.get_json("/x", ttl=60)
    assert list(tmp_path.iterdir()) == []


def test_corrupt_cache_entry_is_refetched(clock: FakeClock, tmp_path: Path) -> None:
    make_client(Script(ok({"n": 1})), clock, cache_dir=tmp_path).get_json("/x", ttl=60)
    for entry in tmp_path.glob("*.bin"):
        entry.write_bytes(b"{truncated")
    assert make_client(Script(ok({"n": 2})), clock, cache_dir=tmp_path).get_json("/x", ttl=60) == {
        "n": 2
    }


# -- stale-if-error ------------------------------------------------------------------


def test_stale_cache_is_served_when_the_refresh_fails(clock: FakeClock, tmp_path: Path) -> None:
    make_client(Script(ok({"n": 1})), clock, cache_dir=tmp_path).get_json("/x", ttl=60)
    age_cache(tmp_path, 3600)
    down = make_client(Script(httpx.Response(503)), clock, cache_dir=tmp_path)
    assert down.get_json("/x", ttl=60, stale_if_error=True) == {"n": 1}


def test_stale_cache_is_not_served_unless_asked(clock: FakeClock, tmp_path: Path) -> None:
    make_client(Script(ok({"n": 1})), clock, cache_dir=tmp_path).get_json("/x", ttl=60)
    age_cache(tmp_path, 3600)
    down = make_client(Script(httpx.Response(503)), clock, cache_dir=tmp_path)
    with pytest.raises(HttpError):
        down.get_json("/x", ttl=60)


def test_a_404_is_not_masked_by_stale_cache(clock: FakeClock, tmp_path: Path) -> None:
    make_client(Script(ok({"n": 1})), clock, cache_dir=tmp_path).get_json("/x", ttl=60)
    age_cache(tmp_path, 3600)
    gone = make_client(Script(httpx.Response(404)), clock, cache_dir=tmp_path)
    with pytest.raises(NotFoundError):
        gone.get_json("/x", ttl=60, stale_if_error=True)


# -- bytes, absolute URLs, redirects, guards ---------------------------------------------


def test_get_bytes_returns_the_raw_body_and_accepts_absolute_urls(clock: FakeClock) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200, content=b"<rss/>")

    client = HttpClient(
        "",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        min_interval=0.0,
    )
    assert client.get_bytes("https://feeds.example.test/nfl.xml") == b"<rss/>"
    assert seen == ["https://feeds.example.test/nfl.xml"]


def test_relative_paths_still_use_the_base_url(clock: FakeClock) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return ok()

    make_client(handler, clock).get_json("/x")
    assert seen == ["https://api.example.test/v1/x"]


def test_bytes_are_cached_like_json(clock: FakeClock, tmp_path: Path) -> None:
    script = Script(httpx.Response(200, content=b"one"), httpx.Response(200, content=b"two"))
    client = make_client(script, clock, cache_dir=tmp_path)
    assert client.get_bytes("/f", ttl=60) == b"one"
    assert client.get_bytes("/f", ttl=60) == b"one"
    assert script.calls == 1


def test_request_headers_and_user_agent_are_sent(clock: FakeClock) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return ok()

    client = HttpClient(
        "https://api.example.test",
        user_agent="ffa-test/1.0",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=clock.sleep,
        min_interval=0.0,
    )
    client.get_json("/x", headers={"Accept": "application/vnd.github+json"})
    assert seen[0].headers["user-agent"] == "ffa-test/1.0"
    assert seen[0].headers["accept"] == "application/vnd.github+json"


def test_redirects_are_not_followed_unless_asked(clock: FakeClock) -> None:
    script = Script(httpx.Response(302, headers={"location": "https://cdn.example.test/f"}))
    with pytest.raises(HttpError, match="HTTP 302"):
        make_client(script, clock).get_bytes("/f")
    assert script.calls == 1


def test_redirects_are_followed_up_to_the_limit(clock: FakeClock) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if request.url.path == "/v1/a":
            return httpx.Response(302, headers={"location": "/b"})
        if request.url.path == "/b":
            return httpx.Response(302, headers={"location": "https://cdn.example.test/c"})
        return httpx.Response(200, content=b"done")

    client = make_client(handler, clock)
    assert client.get_bytes("/a", max_redirects=2) == b"done"
    assert seen == [
        "https://api.example.test/v1/a",
        "https://api.example.test/b",
        "https://cdn.example.test/c",
    ]
    with pytest.raises(HttpError, match="HTTP 302"):  # one hop short
        make_client(handler, clock).get_bytes("/a", max_redirects=1)


def test_every_hop_passes_through_the_guard_and_is_throttled(clock: FakeClock) -> None:
    guarded: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/a":
            return httpx.Response(302, headers={"location": "/b"})
        return httpx.Response(200, content=b"ok")

    client = HttpClient(
        "https://x.test",
        guard=guarded.append,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        min_interval=0.5,
    )
    client.get_bytes("/a", max_redirects=3)
    assert guarded == ["https://x.test/a", "https://x.test/b"]
    assert clock.sleeps == [0.5]


def test_a_blocking_guard_stops_the_request_without_retry_or_stale_fallback(
    clock: FakeClock, tmp_path: Path
) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, content=b"cached-copy")

    allow = {"open": True}

    def guard(url: str) -> None:
        if not allow["open"]:
            raise BlockedError("nope", url=url)

    client = HttpClient(
        "https://x.test",
        cache=DiskCache(tmp_path),
        guard=guard,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=clock.sleep,
        min_interval=0.0,
    )
    assert client.get_bytes("/f", ttl=60) == b"cached-copy"
    age_cache(tmp_path, 3600)
    allow["open"] = False
    with pytest.raises(BlockedError):
        client.get_bytes("/f", ttl=60, stale_if_error=True)  # stale copy must NOT be served
    assert calls == ["https://x.test/f"]  # and nothing was requested the second time
