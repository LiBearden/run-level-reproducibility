"""Together AI client. Used for R0 (Llama-3.3-70B-Instruct-Turbo)."""

from __future__ import annotations

import logging
import os

from together import Together
from together.error import APIConnectionError, APITimeoutError, RateLimitError

from .base import BaseClient, FatalError, TransientError

logger = logging.getLogger(__name__)


class TogetherClient(BaseClient):
    arm = "R0"
    provider = "together"

    def __init__(self, model: str = "meta-llama/Llama-3.3-70B-Instruct-Turbo",
                 *, use_tool_use: bool = False) -> None:
        if not os.environ.get("TOGETHER_API_KEY"):
            raise FatalError("TOGETHER_API_KEY not set (call utils.env.load_env() first)")
        self.model = model
        self.use_tool_use = use_tool_use
        self._client = Together(timeout=90)  # raise on hung socket -> TransientError -> retry
        from .cost import lookup_pricing
        self.price_in_per_mtok, self.price_out_per_mtok = lookup_pricing(self.provider, self.model)

    def _raw_complete(self, messages, max_tokens, temperature, top_p, system=None):
        from .toolspec import OPENAI_TOOL, OPENAI_TOOL_CHOICE, extract_openai_tool_args, format_rating_text
        if system:
            messages = [{"role": "system", "content": system}] + list(messages)
        kwargs = dict(model=self.model, messages=messages, max_tokens=max_tokens,
                      temperature=temperature, top_p=top_p)
        if self.use_tool_use:
            kwargs["tools"] = [OPENAI_TOOL]
            kwargs["tool_choice"] = OPENAI_TOOL_CHOICE
        try:
            r = self._client.chat.completions.create(**kwargs)
        except (RateLimitError, APIConnectionError, APITimeoutError) as e:
            raise TransientError(str(e)) from e
        except Exception as e:
            msg = str(e)
            # Together returns 429 inside generic exceptions sometimes
            if "429" in msg or "rate" in msg.lower() or "503" in msg or "502" in msg:
                raise TransientError(msg) from e
            raise FatalError(msg) from e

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
