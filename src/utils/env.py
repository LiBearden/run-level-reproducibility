"""Environment + path helpers for the pilot.

`load_env` is the canonical entry point — it uses `override=True` so a value in
.env wins over an empty shadow var inherited from the shell (the
ANTHROPIC_API_KEY-len-0 problem we hit during smoke testing).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"
ENV_PATH = REPO_ROOT / ".env"

logger = logging.getLogger(__name__)


def load_env() -> None:
    """Load .env into os.environ with override=True. Idempotent."""
    if not ENV_PATH.exists():
        raise FileNotFoundError(f".env not found at {ENV_PATH}")
    load_dotenv(ENV_PATH, override=True)


@dataclass(frozen=True)
class Keys:
    together: str
    anthropic: str
    openai: str
    deepinfra: str
    groq: str

    @classmethod
    def from_env(cls) -> "Keys":
        load_env()
        return cls(
            together=os.environ.get("TOGETHER_API_KEY", ""),
            anthropic=os.environ.get("ANTHROPIC_API_KEY", ""),
            openai=os.environ.get("OPENAI_API_KEY", ""),
            deepinfra=os.environ.get("DEEPINFRA_API_KEY", ""),
            groq=os.environ.get("GROQ_API_KEY", ""),
        )


def utc_timestamp() -> str:
    """ISO-8601 UTC timestamp suitable for run directory names."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def new_run_dir(prefix: str = "pilot") -> Path:
    """Create and return a fresh timestamped results subdirectory."""
    run_dir = RESULTS_DIR / f"{prefix}_{utc_timestamp()}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir
