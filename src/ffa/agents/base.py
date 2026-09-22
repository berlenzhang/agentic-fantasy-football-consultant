"""A thin wrapper around the Anthropic SDK, used by every agent in this package.

It is thin on purpose (CLAUDE.md rule 1): all it does is send one request, force a
single tool call so the response is exactly the caller's pydantic schema, and track
what that cost. It never decides what an agent should think about, and it never loops
on its own — nothing in this package fetches live data (code fetches, agents
interpret), so every call here is one request in, one validated answer out. A future
agent that genuinely needs a multi-turn tool loop should build one; this class isn't
generalized for a case nothing here needs yet.

Structured output is built on forced tool use, not ``output_config.format``: the
caller's pydantic model becomes one tool's JSON schema, the model is forced to call it
(``tool_choice`` + ``strict: true``), and the tool's input is validated against the
model ourselves. Every such schema in this package uses flat, parallel-array fields
rather than a nested list of objects — deliberately, so the schema Anthropic sees is
exactly the shape proven in their own docs, not a nested ``$defs``/``$ref`` shape this
wrapper has never exercised against the live API.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

import anthropic
from pydantic import BaseModel, ValidationError

from ffa.config import Settings

log = logging.getLogger(__name__)

M = TypeVar("M", bound=BaseModel)

RESPOND_TOOL = "respond"
MAX_ATTEMPTS = 2  # one initial call, one repair retry on a validation failure


class AgentError(Exception):
    """An LLM call could not be turned into a valid, schema-matching result.

    Covers a failed API call (after the SDK's own retries) and a response that still
    doesn't validate after one repair attempt. Callers should treat this as "the agent
    step failed" and fall back to a deterministic path — never silently drop it.
    """


class CostCapExceeded(AgentError):
    """The configured daily cost cap has been reached; no further calls will be made."""

    def __init__(self, spent_usd: float, cap_usd: float) -> None:
        super().__init__(f"daily cost cap reached: ${spent_usd:.4f} spent of ${cap_usd:.2f} cap")
        self.spent_usd = spent_usd
        self.cap_usd = cap_usd


@dataclass(frozen=True)
class ModelPricing:
    """$ per million tokens. Cache reads/writes are priced relative to input, at
    Anthropic's own published ratios (cache writes cost more than a plain input token,
    cache reads cost much less)."""

    input_per_mtok: float
    output_per_mtok: float
    cache_write_multiplier: float = 1.25
    cache_read_multiplier: float = 0.10

    def cost(self, usage: Usage) -> float:
        mtok = 1_000_000.0
        return (
            usage.input_tokens * self.input_per_mtok
            + usage.output_tokens * self.output_per_mtok
            + usage.cache_creation_input_tokens * self.input_per_mtok * self.cache_write_multiplier
            + usage.cache_read_input_tokens * self.input_per_mtok * self.cache_read_multiplier
        ) / mtok


# Prices for every model this codebase is allowed to configure an agent to use. A model
# not listed here is refused (AgentClient.structured) rather than silently costed as
# free — add its price here before pointing an agent at it.
MODEL_PRICING: dict[str, ModelPricing] = {
    "claude-haiku-4-5": ModelPricing(1.00, 5.00),
    "claude-sonnet-5": ModelPricing(2.00, 10.00),
    "claude-opus-5": ModelPricing(5.00, 25.00),
}


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_creation_input_tokens
            + self.cache_read_input_tokens
        )

    @classmethod
    def from_response(cls, usage: Any) -> Usage:
        return cls(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_creation_input_tokens=usage.cache_creation_input_tokens or 0,
            cache_read_input_tokens=usage.cache_read_input_tokens or 0,
        )


@dataclass(frozen=True)
class CallRecord:
    """One successful ``structured()`` call, kept for per-run reporting."""

    model: str
    usage: Usage
    cost_usd: float


class AgentClient:
    """Sends one request, gets back a pydantic-validated result, tracks what it cost."""

    def __init__(
        self,
        *,
        client: Any,  # duck-typed: needs .messages.create(...) — anthropic.Anthropic in prod
        daily_cap_usd: float,
        already_spent_usd: float = 0.0,
    ) -> None:
        if daily_cap_usd <= 0:
            raise ValueError(f"daily_cap_usd must be positive, got {daily_cap_usd}")
        self._client = client
        self.daily_cap_usd = daily_cap_usd
        self._spent_usd = already_spent_usd
        self.calls: list[CallRecord] = []

    @classmethod
    def from_settings(cls, settings: Settings, *, already_spent_usd: float = 0.0) -> AgentClient:
        if not settings.anthropic_api_key:
            raise AgentError("ANTHROPIC_API_KEY is not set")
        return cls(
            client=anthropic.Anthropic(api_key=settings.anthropic_api_key),
            daily_cap_usd=settings.daily_cost_cap_usd,
            already_spent_usd=already_spent_usd,
        )

    @property
    def spent_usd(self) -> float:
        """Everything spent through this client, plus whatever it was seeded with."""
        return self._spent_usd

    @property
    def run_cost_usd(self) -> float:
        """Only this client's own calls — not what it was seeded with at construction."""
        return sum(c.cost_usd for c in self.calls)

    @property
    def run_tokens(self) -> int:
        return sum(c.usage.total_tokens for c in self.calls)

    def structured(
        self,
        *,
        model: str,
        system: str,
        user: str,
        output_model: type[M],
        max_tokens: int = 4096,
        extra_check: Callable[[M], None] | None = None,
    ) -> M:
        """One request, forced through a single tool call shaped like ``output_model``.

        ``extra_check`` runs after pydantic validation and may raise ``ValueError`` for
        a check pydantic can't express on its own (for example, "every item id in the
        input was covered exactly once") — it shares the same one-retry repair path.
        """
        pricing = MODEL_PRICING.get(model)
        if pricing is None:
            raise AgentError(f"no pricing configured for model {model!r} (see MODEL_PRICING)")
        if self._spent_usd >= self.daily_cap_usd:
            raise CostCapExceeded(self._spent_usd, self.daily_cap_usd)

        tool = _respond_tool(output_model)
        messages: list[dict[str, Any]] = [{"role": "user", "content": user}]
        last_error = "no attempt made"

        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = self._client.messages.create(
                    model=model,
                    max_tokens=max_tokens,
                    system=[
                        {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
                    ],
                    tools=[tool],
                    tool_choice={"type": "tool", "name": RESPOND_TOOL},
                    messages=messages,
                )
            except anthropic.APIError as exc:
                raise AgentError(f"{model} request failed: {exc}") from exc

            usage = Usage.from_response(response.usage)
            cost = pricing.cost(usage)
            self._spent_usd += cost
            self.calls.append(CallRecord(model, usage, cost))

            if response.stop_reason == "refusal":
                raise AgentError(f"{model} refused the request")
            call = next((b for b in response.content if b.type == "tool_use"), None)
            if call is None:
                last_error = (
                    f"model did not call {RESPOND_TOOL!r} (stop_reason={response.stop_reason})"
                )
            else:
                try:
                    parsed = output_model.model_validate(call.input)
                    if extra_check is not None:
                        extra_check(parsed)
                except (ValidationError, ValueError) as exc:
                    last_error = str(exc)
                else:
                    return parsed

            if attempt < MAX_ATTEMPTS:
                log.warning("%s: invalid structured output, retrying once: %s", model, last_error)
                messages.append({"role": "assistant", "content": response.content})
                repair = f"That didn't work: {last_error}. Call {RESPOND_TOOL!r} again, corrected."
                if call is not None:
                    messages.append(
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": call.id,
                                    "content": repair,
                                    "is_error": True,
                                }
                            ],
                        }
                    )
                else:
                    messages.append({"role": "user", "content": repair})

        raise AgentError(f"{model} could not produce a valid {output_model.__name__}: {last_error}")


def _respond_tool(output_model: type[BaseModel]) -> dict[str, Any]:
    schema = output_model.model_json_schema()
    schema.setdefault("additionalProperties", False)
    return {
        "name": RESPOND_TOOL,
        "description": f"Provide the result as {output_model.__name__}.",
        "strict": True,
        "input_schema": schema,
    }
