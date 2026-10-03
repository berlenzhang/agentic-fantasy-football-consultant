"""ntfy (https://ntfy.sh, or a self-hosted server) as a :class:`~ffa.push.provider.PushProvider`.

One JSON publish to the server root (``topic``, ``title``, ``message``, ``priority``, ``tags``,
``click``), through :class:`ffa.http.HttpClient` like every other integration (rule 6). ntfy
has no idempotency key, but it has the next best thing: messages published with the same
``X-Sequence-ID`` replace each other on the phone (confirmed live 2026-09-23, JSON publishing
included), so a retried or repeated send shows as one notification, not two.

On public ntfy.sh, anyone who knows a topic's name can read it: use a long random topic, or an
access token (``NTFY_TOKEN``) on a reserved one.
"""

from typing import Self

from ffa.config import Settings
from ffa.http import HttpClient, HttpError
from ffa.push.provider import PushError, PushMessage, PushResult

USER_AGENT = "ffa-push/0.1"
MIN_REQUEST_INTERVAL = 0.5
_PRIORITY = {"default": 3, "high": 4, "urgent": 5}
_TAGS = {"default": ["football"], "high": ["football", "warning"], "urgent": ["rotating_light"]}


class NtfyProvider:
    name = "ntfy"

    def __init__(self, http: HttpClient, *, topic: str, token: str = "") -> None:
        if not topic:
            raise PushError("NTFY_TOPIC is not set", provider=self.name)
        self._http = http
        self._topic = topic
        self._token = token

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        http = HttpClient(
            settings.ntfy_server, user_agent=USER_AGENT, min_interval=MIN_REQUEST_INTERVAL
        )
        return cls(http, topic=settings.ntfy_topic, token=settings.ntfy_token)

    def close(self) -> None:
        self._http.close()

    def send(self, message: PushMessage) -> PushResult:
        payload: dict[str, object] = {
            "topic": self._topic,
            "title": message.title,
            "message": message.body,
            "priority": _PRIORITY[message.priority],
            "tags": _TAGS[message.priority],
        }
        if message.click:
            payload["click"] = message.click
        headers = {"X-Sequence-ID": message.key}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        try:
            reply = self._http.post_json("/", payload=payload, headers=headers)
        except HttpError as exc:
            raise PushError(f"ntfy publish failed: {exc}", provider=self.name) from exc
        reference = reply.get("id") if isinstance(reply, dict) else None
        return PushResult(self.name, str(reference or message.key))
