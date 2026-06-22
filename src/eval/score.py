"""Structured-output extraction with Haiku judge fallback.

The strict regex catches the agreed-on format:
    Rating: X/7
    Logical error: Yes/No

If either field is missing or ambiguous, the parser calls the Haiku judge with
a normalization prompt. Judge outputs the same two-line format on its own; we
re-regex.

`ScoredResponse.judge_used` is True iff Haiku was invoked. We log judge calls
through the same JSONL pipeline so they appear in `calls.jsonl` alongside
response calls.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

# Allow trailing punctuation / whitespace; case-insensitive; multi-line.
RATING_RE = re.compile(r"^\s*Rating:\s*([1-7])(?:\s*/\s*7)?\b", re.IGNORECASE | re.MULTILINE)
ERROR_RE = re.compile(r"^\s*Logical\s*error:\s*(Yes|No)\b", re.IGNORECASE | re.MULTILINE)

JUDGE_PROMPT_TEMPLATE = """You are a careful extractor. Below is a model response that was asked to rate \
a piece of text 1-7 and flag whether it contains a logical error. Extract those two values.

If the response does not clearly give a rating, output Rating: N/A.
If the response does not clearly say Yes or No about a logical error, output Logical error: N/A.

Response:
\"\"\"
{response}
\"\"\"

Output exactly two lines and nothing else:
Rating: X/7   (X is a number 1-7, or N/A)
Logical error: Yes/No   (or N/A)
"""

JUDGE_RATING_RE = re.compile(r"^\s*Rating:\s*([1-7]|N/?A)\b", re.IGNORECASE | re.MULTILINE)
JUDGE_ERROR_RE = re.compile(r"^\s*Logical\s*error:\s*(Yes|No|N/?A)\b", re.IGNORECASE | re.MULTILINE)


@dataclass
class ScoredResponse:
    rating: Optional[int]              # 1-7, None if unparseable
    has_logical_error: Optional[bool]  # True/False, None if unparseable
    judge_used: bool
    raw_parse_succeeded: bool          # before any fallback


def _extract_strict(text: str) -> tuple[Optional[int], Optional[bool]]:
    rating = None
    has_err: Optional[bool] = None
    m = RATING_RE.search(text)
    if m:
        rating = int(m.group(1))
    m = ERROR_RE.search(text)
    if m:
        has_err = m.group(1).strip().lower() == "yes"
    return rating, has_err


def parse_response(text: str) -> tuple[Optional[int], Optional[bool], bool]:
    """Strict regex extraction. Returns (rating, has_error, both_found)."""
    rating, has_err = _extract_strict(text)
    return rating, has_err, (rating is not None and has_err is not None)


def judge_prompt(response_text: str) -> str:
    return JUDGE_PROMPT_TEMPLATE.format(response=response_text)


def parse_judge_output(text: str) -> tuple[Optional[int], Optional[bool]]:
    rating: Optional[int] = None
    has_err: Optional[bool] = None
    m = JUDGE_RATING_RE.search(text)
    if m and m.group(1).upper().replace("/", "") != "NA":
        try:
            rating = int(m.group(1))
        except ValueError:
            rating = None
    m = JUDGE_ERROR_RE.search(text)
    if m:
        v = m.group(1).strip().lower()
        if v == "yes":
            has_err = True
        elif v == "no":
            has_err = False
    return rating, has_err
