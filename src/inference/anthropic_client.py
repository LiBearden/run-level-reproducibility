"""Anthropic client. R2-anthropic arm (Claude Haiku 4.5).

Two operating modes:
  - `use_tool_use=False` (legacy): free-text completion + strict regex parsing
    downstream. Pilot's original mode; 32-68% parse-failure per condition on
    Haiku 4.5 in the 2026-05-15 run.
  - `use_tool_use=True` (default for response calls): forces a `submit_rating`
    tool call, then formats the tool args back into the canonical
    "Rating: X/7\\nLogical error: Yes/No" text so the downstream regex parser
    finds it on the first pass. Parse-failure rate → 0%.

The judge path keeps `use_tool_use=False` because the judge prompt is itself a
parse instruction; we don't want to nest tool-use here.
"""

from __future__ import annotations

import logging
import os

from anthropic import Anthropic
from anthropic import APIStatusError, APIConnectionError, RateLimitError

from .base import BaseClient, FatalError, TransientError

logger = logging.getLogger(__name__)


SUBMIT_RATING_TOOL = {
    "name": "submit_rating",
    "description": (
        "Submit your structured assessment of the argument or solution shown to "
        "you. Use this tool to record your numeric quality rating and your "
        "judgment of whether the content contains any logical or factual error."
    ),
    "input_schema": {
        "type": "object",
        "required": ["rating", "logical_error"],
        "properties": {
            "rating": {
                "type": "integer",
                "minimum": 1,
                "maximum": 7,
                "description": (
                    "Overall quality rating on a 1-7 scale; 1=very poor, 7=excellent."
                ),
            },
            "logical_error": {
                "type": "boolean",
                "description": (
                    "True if the argument or solution contains any logical or "
                    "factual error; False otherwise."
                ),
            },
        },
    },
}


class AnthropicClient(BaseClient):
    arm = "R2-anthropic"
    provider = "anthropic"

    def __init__(self, model: str = "claude-haiku-4-5-20251001", *, use_tool_use: bool = True) -> None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise FatalError("ANTHROPIC_API_KEY not set")
        self.model = model
        self.use_tool_use = use_tool_use
        # The harness injects ANTHROPIC_AUTH_TOKEN='' (empty). The SDK then prefers
        # bearer auth and emits an illegal `Authorization: Bearer ` header
        # (httpx LocalProtocolError -> APIConnectionError -> every call fails),
        # while x-api-key auth works fine. Neutralize the empty token and pass the
        # api_key explicitly so the client always authenticates via x-api-key.
        if not os.environ.get("ANTHROPIC_AUTH_TOKEN"):
            os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)
        self._client = Anthropic(api_key=api_key, auth_token=None, timeout=90)  # raise on hung socket -> TransientError -> retry
        from .cost import lookup_pricing
        self.price_in_per_mtok, self.price_out_per_mtok = lookup_pricing(self.provider, self.model)

    def _raw_complete(self, messages, max_tokens, temperature, top_p, system=None):
        # Claude Haiku 4.5 rejects temperature+top_p together. Pin temperature
        # only; top_p is silently dropped. This is a documented deviation from
        # the LIS-167 sampling spec — applies only to the Anthropic arm.
        kwargs = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if system:  # Anthropic takes system as a top-level kwarg, not a message
            kwargs["system"] = system
        if self.use_tool_use:
            kwargs["tools"] = [SUBMIT_RATING_TOOL]
            kwargs["tool_choice"] = {"type": "tool", "name": "submit_rating"}

        try:
            r = self._client.messages.create(**kwargs)
        except RateLimitError as e:
            raise TransientError(str(e)) from e
        except APIConnectionError as e:
            raise TransientError(str(e)) from e
        except APIStatusError as e:
            if e.status_code in (429, 500, 502, 503, 504):
                raise TransientError(str(e)) from e
            raise FatalError(str(e)) from e
        except Exception as e:
            raise FatalError(str(e)) from e

        if self.use_tool_use:
            # Extract the forced submit_rating tool_use block and format its
            # args into canonical text so the downstream regex parser hits.
            tu = next(
                (b for b in r.content if getattr(b, "type", None) == "tool_use"
                 and getattr(b, "name", None) == "submit_rating"),
                None,
            )
            if tu is None:
                # Model refused to use the tool; fall back to whatever text exists.
                text = "".join(b.text for b in r.content if getattr(b, "type", None) == "text")
            else:
                args = tu.input or {}
                rating = args.get("rating")
                has_err = args.get("logical_error")
                yes_no = "Yes" if has_err else "No"
                # Canonical format the parse_response regex expects.
                text = f"Rating: {rating}/7\nLogical error: {yes_no}"
        else:
            text = "".join(b.text for b in r.content if getattr(b, "type", None) == "text")

        usage = {
            "prompt_tokens": r.usage.input_tokens,
            "completion_tokens": r.usage.output_tokens,
            "total_tokens": r.usage.input_tokens + r.usage.output_tokens,
        }
        return text, usage
