"""OpenAI client. R2-openai arm. BLOCKED on account billing as of 2026-05-15
(HTTP 429 'quota exceeded'). Code path verified against the SDK contract; will
work as soon as the account has $5+ in credit.
"""

from __future__ import annotations

import logging
import os

from openai import OpenAI
from openai import APIStatusError, APIConnectionError, RateLimitError

from .base import BaseClient, FatalError, TransientError

logger = logging.getLogger(__name__)


class OpenAIClient(BaseClient):
    arm = "R2-openai"
    provider = "openai"

    def __init__(self, model: str = "gpt-3.5-turbo", *, use_tool_use: bool = False) -> None:
        if not os.environ.get("OPENAI_API_KEY"):
            raise FatalError("OPENAI_API_KEY not set")
        self.model = model
        self.use_tool_use = use_tool_use
        self._client = OpenAI(timeout=90)  # raise on hung socket -> TransientError -> retry
        from .cost import lookup_pricing
        self.price_in_per_mtok, self.price_out_per_mtok = lookup_pricing(self.provider, self.model)

    def _raw_complete(self, messages, max_tokens, temperature, top_p, system=None):
        from .toolspec import OPENAI_TOOL, OPENAI_TOOL_CHOICE, extract_openai_tool_args, format_rating_text
        if system:
            messages = [{"role": "system", "content": system}] + list(messages)
        # gpt-5 / o-series reject `max_tokens` and require `max_completion_tokens`;
        # gpt-4o / gpt-3.5 use the legacy `max_tokens`. Detect by model prefix.
        m = self.model.lower()
        new_param = m.startswith("gpt-5") or m.startswith(("o1", "o3", "o4"))
        kwargs = dict(model=self.model, messages=messages, temperature=temperature, top_p=top_p)
        if new_param:
            kwargs["max_completion_tokens"] = max_tokens
        else:
            kwargs["max_tokens"] = max_tokens
        if self.use_tool_use:
            kwargs["tools"] = [OPENAI_TOOL]
            kwargs["tool_choice"] = OPENAI_TOOL_CHOICE
        try:
            r = self._client.chat.completions.create(**kwargs)
        except RateLimitError as e:
            raise TransientError(str(e)) from e
        except APIConnectionError as e:
            raise TransientError(str(e)) from e
        except APIStatusError as e:
            if e.status_code in (500, 502, 503, 504):
                raise TransientError(str(e)) from e
            # 429 here usually means quota exceeded (billing), not rate limit — fatal.
            raise FatalError(str(e)) from e
        except Exception as e:
            raise FatalError(str(e)) from e

        msg = r.choices[0].message
        if self.use_tool_use:
            args = extract_openai_tool_args(msg)
            text = format_rating_text(args.get("rating"), args.get("logical_error")) if args else (msg.content or "")
        else:
            text = msg.content or ""
        usage = {
            "prompt_tokens": r.usage.prompt_tokens,
            "completion_tokens": r.usage.completion_tokens,
            "total_tokens": r.usage.total_tokens,
        }
        return text, usage
