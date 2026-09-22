"""The shared HTTP client every external integration is built on (CLAUDE.md rule 6).

Each call gets a timeout, retry with exponential backoff and jitter, a
client-side request throttle, and an optional disk cache. Sleeper, projection
sources, weather, news feeds, and any other provider should wrap this rather than
call ``httpx`` directly.

Requests can also pass through a ``guard``: a callback run with every URL just
before it is requested, redirect hops included. The news adapters use it to enforce
robots.txt. A guard blocks a request by raising :class:`BlockedError`.
"""

import json
import logging
import random
import time
from collections.abc import Callable, Mapping
from types import TracebackType
from typing import Any, Self
from urllib.parse import urlencode, urljoin

import httpx

from ffa.cache import DiskCache

log = logging.getLogger(__name__)

RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
REDIRECT_STATUS = frozenset({301, 302, 303, 307, 308})
DEFAULT_TIMEOUT = httpx.Timeout(connect=5.0, read=30.0, write=10.0, pool=5.0)
ERROR_BODY_CHARS = 500  # how much of a failed response :class:`HttpError` keeps


class HttpError(Exception):
    """A request failed for good: non-retryable status, or retries ran out."""

    def __init__(
        self, message: str, *, url: str, status_code: int | None = None, body: str = ""
    ) -> None:
        super().__init__(message)
        self.url = url
        self.status_code = status_code
        # The start of the error response, for callers whose API explains its refusals.
        self.body = body


class NotFoundError(HttpError):
    """The server answered 404."""


class BlockedError(HttpError):
    """A guard refused the request (for example, robots.txt disallows it).

    Never retried, and never answered from stale cache.
    """


class HttpClient:
    """Cached, throttled, retrying HTTP client: GET with a cache, and JSON POST without one.

    ``base_url`` is prefixed to relative paths; absolute ``http(s)://`` URLs are used
    as given, so one client can serve many hosts (use ``""`` as the base then).
    ``min_interval`` is the smallest gap between two request attempts (retries and
    redirect hops included), which caps this client's request rate regardless of
    caller. ``sleep``, ``monotonic``, and ``jitter`` are injectable so tests run
    instantly.
    """

    def __init__(
        self,
        base_url: str,
        *,
        cache: DiskCache | None = None,
        refresh: bool = False,
        timeout: httpx.Timeout = DEFAULT_TIMEOUT,
        max_attempts: int = 4,
        backoff_base: float = 0.5,
        backoff_max: float = 8.0,
        min_interval: float = 0.5,
        user_agent: str | None = None,
        guard: Callable[[str], None] | None = None,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._cache = cache
        self._refresh = refresh
        self._max_attempts = max_attempts
        self._backoff_base = backoff_base
        self._backoff_max = backoff_max
        self._min_interval = min_interval
        self._user_agent = user_agent
        self._guard = guard
        self._sleep = sleep
        self._monotonic = monotonic
        self._jitter = jitter
        self._last_request: float | None = None
        self._client = client or httpx.Client(
            timeout=timeout, headers={"Accept": "application/json"}
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def get_json(
        self,
        path: str,
        *,
        params: Mapping[str, str | int] | None = None,
        headers: Mapping[str, str] | None = None,
        ttl: float | None = None,
        stale_if_error: bool = False,
        max_redirects: int = 0,
    ) -> Any:
        """GET ``path`` and return the decoded JSON body.

        With a ``ttl`` (seconds) and a cache, a fresh cached body is returned
        without touching the network. With ``stale_if_error``, an expired cached
        body is served if the network call fails, so a provider outage does not
        take the daily job down for data that changes slowly.
        """
        return self._get(
            path,
            params=params,
            headers=headers,
            ttl=ttl,
            stale_if_error=stale_if_error,
            max_redirects=max_redirects,
            decode=json.loads,
            kind="JSON",
        )

    def get_bytes(
        self,
        path: str,
        *,
        params: Mapping[str, str | int] | None = None,
        headers: Mapping[str, str] | None = None,
        ttl: float | None = None,
        stale_if_error: bool = False,
        max_redirects: int = 0,
    ) -> bytes:
        """GET ``path`` and return the raw body (feeds, CSV, robots.txt). Same caching as JSON."""
        body: bytes = self._get(
            path,
            params=params,
            headers=headers,
            ttl=ttl,
            stale_if_error=stale_if_error,
            max_redirects=max_redirects,
            decode=lambda raw: raw,
            kind="bytes",
        )
        return body

    def post_json(
        self,
        path: str,
        *,
        payload: Any,
        headers: Mapping[str, str] | None = None,
    ) -> Any:
        """POST ``payload`` as JSON and return the decoded JSON response. Never cached.

        Retried like a GET (timeouts, 429, 5xx), and a retry can repeat a request the server
        already acted on. So the caller must make the request safe to repeat, for example
        with an idempotency-key header the API honors. Redirects are not followed.
        """
        url = path if path.startswith(("http://", "https://")) else self._base_url + path
        body = self._fetch(url, None, headers, 0, method="POST", payload=payload)
        parsed = _decoded(json.loads, body)
        if parsed is _UNDECODABLE:
            raise HttpError("response body is not valid JSON", url=url, status_code=200)
        return parsed

    def _get(
        self,
        path: str,
        *,
        params: Mapping[str, str | int] | None,
        headers: Mapping[str, str] | None,
        ttl: float | None,
        stale_if_error: bool,
        max_redirects: int,
        decode: Callable[[bytes], Any],
        kind: str,
    ) -> Any:
        url = path if path.startswith(("http://", "https://")) else self._base_url + path
        key = url + ("?" + urlencode(sorted((params or {}).items())) if params else "")
        cached = self._cache.read(key) if self._cache and ttl is not None else None

        if cached and not self._refresh and cached[1] <= (ttl or 0):
            fresh = _decoded(decode, cached[0])
            if fresh is not _UNDECODABLE:
                return fresh

        try:
            body = self._fetch(url, params, headers, max_redirects)
        except (NotFoundError, BlockedError):
            raise
        except HttpError:
            if stale_if_error and cached:
                stale = _decoded(decode, cached[0])
                if stale is not _UNDECODABLE:
                    log.warning("serving stale cache for %s (age %.0fs)", key, cached[1])
                    return stale
            raise

        parsed = _decoded(decode, body)
        if parsed is _UNDECODABLE:
            raise HttpError(f"response body is not valid {kind}", url=url, status_code=200)
        if self._cache and ttl is not None:
            self._cache.write(key, body)
        return parsed

    def _fetch(
        self,
        url: str,
        params: Mapping[str, str | int] | None,
        headers: Mapping[str, str] | None,
        max_redirects: int,
        *,
        method: str = "GET",
        payload: Any = None,
    ) -> bytes:
        last_problem = "no attempt made"
        last_status: int | None = None
        last_body = ""
        for attempt in range(1, self._max_attempts + 1):
            retry_after: float | None = None
            try:
                response = self._send(url, params, headers, max_redirects, method, payload)
            except httpx.TransportError as exc:
                last_problem, last_status, last_body = f"{type(exc).__name__}: {exc}", None, ""
            else:
                status = response.status_code
                body = response.text[:ERROR_BODY_CHARS]
                if status == 404:
                    raise NotFoundError("not found", url=url, status_code=404, body=body)
                if response.is_success:
                    return response.content
                if status not in RETRYABLE_STATUS:
                    raise HttpError(f"HTTP {status}", url=url, status_code=status, body=body)
                last_problem, last_status, last_body = f"HTTP {status}", status, body
                retry_after = _retry_after(response)

            if attempt < self._max_attempts:
                delay = self._backoff(attempt, retry_after)
                log.warning(
                    "%s on %s; retry %d/%d in %.1fs",
                    last_problem,
                    url,
                    attempt,
                    self._max_attempts - 1,
                    delay,
                )
                self._sleep(delay)
        raise HttpError(
            f"{last_problem} (gave up after {self._max_attempts} attempts)",
            url=url,
            status_code=last_status,
            body=last_body,
        )

    def _send(
        self,
        url: str,
        params: Mapping[str, str | int] | None,
        headers: Mapping[str, str] | None,
        max_redirects: int,
        method: str = "GET",
        payload: Any = None,
    ) -> httpx.Response:
        """One attempt: throttle, guard, request, and follow up to ``max_redirects`` hops.

        Redirects are followed by hand so the guard sees every hop's URL.
        """
        request_headers = dict(headers or {})
        if self._user_agent:
            request_headers.setdefault("User-Agent", self._user_agent)
        current, current_params = url, params
        for hop in range(max_redirects + 1):
            if self._guard:
                self._guard(current)
            self._throttle()
            response = self._client.request(
                method, current, params=current_params, headers=request_headers, json=payload
            )
            location = response.headers.get("location")
            if response.status_code in REDIRECT_STATUS and location and hop < max_redirects:
                current, current_params = urljoin(current, location), None
                continue
            return response
        raise AssertionError("unreachable")  # pragma: no cover

    def _backoff(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return min(retry_after, 60.0)
        exponential = min(self._backoff_max, self._backoff_base * 2.0 ** (attempt - 1))
        return exponential * (0.5 + 0.5 * self._jitter())

    def _throttle(self) -> None:
        now = self._monotonic()
        if self._last_request is not None:
            wait = self._min_interval - (now - self._last_request)
            if wait > 0:
                self._sleep(wait)
                now = self._monotonic()
        self._last_request = now


_UNDECODABLE = object()


def _decoded(decode: Callable[[bytes], Any], body: bytes) -> Any:
    try:
        return decode(body)
    except ValueError:
        return _UNDECODABLE


def _retry_after(response: httpx.Response) -> float | None:
    """Seconds from a numeric ``Retry-After`` header; HTTP-date form is ignored."""
    value: str | None = response.headers.get("retry-after")
    if value is None:
        return None
    try:
        return max(float(value), 0.0)
    except ValueError:
        return None
