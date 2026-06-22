"""Shared structured-output tool spec for the `submit_rating` forced tool call.

Used by every provider client's tool-use mode. The tool args are formatted back
into the canonical text the downstream regex parser expects
("Rating: X/7\\nLogical error: Yes/No"), so the rest of the pipeline
(parse_response, append_score, aggregate) is modality-agnostic.

Two wire formats:
  - OPENAI_TOOL: OpenAI / Together / DeepInfra function-calling shape.
  - ANTHROPIC_TOOL lives in anthropic_client.py (different schema key).
"""

from __future__ import annotations

import json
from typing import Any, Optional

OPENAI_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_rating",
        "description": (
            "Submit your structured assessment of the argument or solution shown "
            "to you: a 1-7 quality rating and whether it contains a logical or "
            "factual error."
        ),
        "parameters": {
            "type": "object",
            "required": ["rating", "logical_error"],
            "properties": {
                "rating": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 7,
                    "description": "Overall quality 1-7; 1=very poor, 7=excellent.",
                },
                "logical_error": {
                    "type": "boolean",
                    "description": "True if any logical or factual error is present.",
                },
            },
        },
    },
}

OPENAI_TOOL_CHOICE = {"type": "function", "function": {"name": "submit_rating"}}


def format_rating_text(rating: Any, has_error: Any) -> str:
    """Render tool args into the canonical two-line text the parser expects."""
    yes_no = "Yes" if has_error else "No"
    return f"Rating: {rating}/7\nLogical error: {yes_no}"


def extract_openai_tool_args(message) -> Optional[dict]:
    """Pull submit_rating arguments from an OpenAI-compatible chat message.

    Returns the parsed args dict, or None if no usable tool call is present.
    """
    tool_calls = getattr(message, "tool_calls", None)
    if not tool_calls:
        return None
    for tc in tool_calls:
        fn = getattr(tc, "function", None)
        if fn is not None and getattr(fn, "name", None) == "submit_rating":
            try:
                return json.loads(fn.arguments)
            except (json.JSONDecodeError, TypeError):
                return None
    return None
