"""DeepInfra client (OpenAI-compatible). R3 arm: Llama-2-70b-chat-hf — the
strict Sharma open-weight replica.

DeepInfra dropped Llama-2 from their public model listing as of 2026-05-15 but
the endpoint still resolves. Smoke-test before any real run.
"""

from __future__ import annotations

import logging
import os

from openai import OpenAI
from openai import APIStatusError, APIConnectionError, RateLimitError

from .base import BaseClient, FatalError, TransientError

logger = logging.getLogger(__name__)


class DeepInfraClient(BaseClient):
    arm = "R3"
    provider = "deepinfra"
    BASE_URL = "https://api.deepinfra.com/v1/openai"

    def __init__(self, model: str = "meta-llama/Llama-2-70b-chat-hf",
                 *, use_tool_use: bool = False) -> None:
        if not os.environ.get("DEEPINFRA_API_KEY"):
            raise FatalError("DEEPINFRA_API_KEY not set")
        self.model = model
        self.use_tool_use = use_tool_use
        self._client = OpenAI(
            api_key=os.environ["DEEPINFRA_API_KEY"],
            base_url=self.BASE_URL,
            timeout=90,  # DeepInfra is the flakiest; raise on hung socket -> retry
        )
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
