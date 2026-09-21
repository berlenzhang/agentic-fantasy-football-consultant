"""The shared HTTP client every external integration is built on (CLAUDE.md rule 6).

Each call gets a timeout, retry with exponential backoff and jitter, a
client-side request throttle, and an optional disk cache. Sleeper, projection
sources, weather, and any other provider should wrap this rather than call
``httpx`` directly.
"""

import json
import logging
import random
import time
from collections.abc import Callable, Mapping
from types import TracebackType
from typing import Any, Self
from urllib.parse import urlencode

import httpx

from ffa.cache import DiskCache

log = logging.getLogger(__name__)

RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
DEFAULT_TIMEOUT = httpx.Timeout(connect=5.0, read=30.0, write=10.0, pool=5.0)


class HttpError(Exception):
    """A request failed for good: non-retryable status, or retries ran out."""

    def __init__(self, message: str, *, url: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.url = url
        self.status_code = status_code


class NotFoundError(HttpError):
    """The server answered 404."""


class HttpClient:
    """Cached, throttled, retrying JSON-over-HTTP GET client for one base URL.

    ``min_interval`` is the smallest gap between two request attempts (retries
    included), which caps this client's request rate regardless of caller.
    ``sleep``, ``monotonic``, and ``jitter`` are injectable so tests run instantly.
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
        ttl: float | None = None,
        stale_if_error: bool = False,
    ) -> Any:
        """GET ``path`` and return the decoded JSON body.

        With a ``ttl`` (seconds) and a cache, a fresh cached body is returned
        without touching the network. With ``stale_if_error``, an expired cached
        body is served if the network call fails, so a provider outage does not
        take the daily job down for data that changes slowly.
        """
        url = self._base_url + path
        key = url + ("?" + urlencode(sorted((params or {}).items())) if params else "")
        cached = self._cache.read(key) if self._cache and ttl is not None else None

        if cached and not self._refresh and cached[1] <= (ttl or 0):
            fresh = _decode(cached[0])
            if fresh is not _UNDECODABLE:
                return fresh

        try:
            body = self._fetch(url, params)
        except NotFoundError:
            raise
        except HttpError:
            if stale_if_error and cached:
                stale = _decode(cached[0])
                if stale is not _UNDECODABLE:
                    log.warning("serving stale cache for %s (age %.0fs)", key, cached[1])
                    return stale
            raise

        parsed = _decode(body)
        if parsed is _UNDECODABLE:
            raise HttpError("response body is not valid JSON", url=url, status_code=200)
        if self._cache and ttl is not None:
            self._cache.write(key, body)
        return parsed

    def _fetch(self, url: str, params: Mapping[str, str | int] | None) -> bytes:
        last_problem = "no attempt made"
        last_status: int | None = None
        for attempt in range(1, self._max_attempts + 1):
            self._throttle()
            retry_after: float | None = None
            try:
                response = self._client.get(url, params=params)
            except httpx.TransportError as exc:
                last_problem, last_status = f"{type(exc).__name__}: {exc}", None
            else:
                status = response.status_code
                if status == 404:
                    raise NotFoundError("not found", url=url, status_code=404)
                if response.is_success:
                    return response.content
                if status not in RETRYABLE_STATUS:
                    raise HttpError(f"HTTP {status}", url=url, status_code=status)
                last_problem, last_status = f"HTTP {status}", status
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
        )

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


def _decode(body: bytes) -> Any:
    try:
        return json.loads(body)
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
