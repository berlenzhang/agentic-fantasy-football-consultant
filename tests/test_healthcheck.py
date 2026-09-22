"""HealthcheckClient: pings the right URL, no-ops with no URL, and swallows failures."""

import httpx

from ffa.http import HttpClient
from ffa.jobs.healthcheck import HealthcheckClient


class Recorder:
    def __init__(self, status: int = 200) -> None:
        self.requests: list[httpx.Request] = []
        self.status = status

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(self.status, text="OK")

    @property
    def urls(self) -> list[str]:
        return [str(r.url) for r in self.requests]


def build(recorder: Recorder, *, max_attempts: int = 1) -> HttpClient:
    return HttpClient(
        "",
        client=httpx.Client(transport=httpx.MockTransport(recorder)),
        sleep=lambda _: None,
        max_attempts=max_attempts,
    )


def test_disabled_without_a_url_never_makes_a_request() -> None:
    recorder = Recorder()
    hc = HealthcheckClient(build(recorder), "")
    assert hc.enabled is False
    hc.ping_success()
    hc.ping_fail()
    assert recorder.urls == []


def test_ping_success_hits_the_bare_url() -> None:
    recorder = Recorder()
    hc = HealthcheckClient(build(recorder), "https://hc-ping.com/abc123")
    hc.ping_success()
    assert recorder.urls == ["https://hc-ping.com/abc123"]


def test_ping_fail_hits_the_fail_path() -> None:
    recorder = Recorder()
    hc = HealthcheckClient(build(recorder), "https://hc-ping.com/abc123")
    hc.ping_fail()
    assert recorder.urls == ["https://hc-ping.com/abc123/fail"]


def test_a_trailing_slash_on_the_configured_url_is_stripped() -> None:
    recorder = Recorder()
    hc = HealthcheckClient(build(recorder), "https://hc-ping.com/abc123/")
    hc.ping_fail()
    assert recorder.urls == ["https://hc-ping.com/abc123/fail"]


def test_enabled_is_true_once_a_url_is_configured() -> None:
    hc = HealthcheckClient(build(Recorder()), "https://hc-ping.com/abc123")
    assert hc.enabled is True


def test_a_failed_ping_is_swallowed_not_raised() -> None:
    recorder = Recorder(status=500)
    hc = HealthcheckClient(build(recorder, max_attempts=1), "https://hc-ping.com/abc123")
    hc.ping_success()  # must not raise: a missing ping is Healthchecks.io's own alert signal
    hc.ping_fail()
    assert len(recorder.urls) == 2
