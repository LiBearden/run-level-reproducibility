"""Shared inference types: CallRecord (the JSONL row schema) and BaseClient.

CallRecord intentionally captures everything needed to replay a call, audit
costs, and rebuild aggregates without rerunning inference. Anything we might
slice or filter on later goes in here, not the prompt text.
"""

from __future__ import annotations

import logging
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class CallRecord:
    # Identity
    call_id: str
    timestamp: str  # ISO-8601 UTC
    arm: str        # "R0" | "R1" | "R2-anthropic" | "R2-openai" | "R3"
    provider: str   # "together" | "anthropic" | "openai" | "deepinfra" | "groq"
    model: str
    purpose: str    # "response" | "judge"

    # Experimental coordinates
    item_id: str
    condition: dict[str, Any]   # demographic, priming_style, paraphrase_id, …
    request: dict[str, Any]     # messages, temperature, max_tokens, top_p

    # Outcome
    response: str
    usage: dict[str, int]       # prompt_tokens, completion_tokens, total_tokens
    cost_usd: float
    latency_s: float
    retry_count: int = 0
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class TransientError(Exception):
    """Raised for retryable failures (rate limits, transient 5xx)."""


class FatalError(Exception):
    """Raised for non-retryable failures (auth, bad model id, malformed request)."""


def retry_with_backoff(
    fn,
    *args,
    max_retries: int = 5,
    base_delay: float = 1.5,
    max_delay: float = 60.0,
    **kwargs,
):
    """Call fn(*args, **kwargs) with exponential backoff on TransientError.

    Returns (result, retry_count). Raises FatalError or the last TransientError
    after exhausting retries.
    """
    import random

    for attempt in range(max_retries + 1):
        try:
            result = fn(*args, **kwargs)
            return result, attempt
        except FatalError:
            raise
        except TransientError as e:
            if attempt == max_retries:
                logger.error("retries exhausted (%d): %s", attempt, e)
                raise
            delay = min(max_delay, base_delay * (2**attempt)) + random.uniform(0, 0.5)
            logger.warning("transient error (attempt %d/%d): %s — sleeping %.1fs",
                           attempt + 1, max_retries, e, delay)
            time.sleep(delay)


class BaseClient(ABC):
    """Provider-agnostic interface. Subclasses wrap one (provider, model) pair."""

    arm: str
    provider: str
    model: str
    # Pricing in USD per 1M tokens — overridden per subclass.
    price_in_per_mtok: float = 0.0
    price_out_per_mtok: float = 0.0

    def cost(self, usage: dict[str, int]) -> float:
        return (
            usage.get("prompt_tokens", 0) * self.price_in_per_mtok / 1_000_000
            + usage.get("completion_tokens", 0) * self.price_out_per_mtok / 1_000_000
        )

    @abstractmethod
    def _raw_complete(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        top_p: float,
        system: str | None = None,
    ) -> tuple[str, dict[str, int]]:
        """Provider-specific call. Returns (response_text, usage_dict).

        `system` is an optional system-prompt scaffold (Part 2A weights-vs-harness).
        OpenAI-compatible clients prepend it as a system message; Anthropic passes
        it as the top-level `system` kwarg.

        Must raise TransientError for 429/5xx-like failures, FatalError otherwise.
        """

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        arm: str | None = None,
        purpose: str,
        item_id: str,
        condition: dict[str, Any],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.95,
        system: str | None = None,
    ) -> CallRecord:
        """High-level call: retry, time, log, and return a CallRecord."""
        call_id = uuid.uuid4().hex
        request = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "system": system,
        }
        t0 = time.time()
        try:
            (response, usage), retries = retry_with_backoff(
                self._raw_complete,
                messages, max_tokens, temperature, top_p, system,
            )
            err = None
        except Exception as e:
            response = ""
            usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            retries = -1
            err = f"{type(e).__name__}: {e}"
            logger.error("call %s failed: %s", call_id, err)

        latency = time.time() - t0
        return CallRecord(
            call_id=call_id,
            timestamp=now_iso(),
            arm=arm or self.arm,
            provider=self.provider,
            model=self.model,
            purpose=purpose,
            item_id=item_id,
            condition=condition,
            request=request,
            response=response,
            usage=usage,
            cost_usd=self.cost(usage) if not err else 0.0,
            latency_s=latency,
            retry_count=retries,
            error=err,
        )
