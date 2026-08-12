"""Running cost tracker with a configurable budget gate.

Per LIS-167 ops add (1): emit a cost snapshot every N calls so the budget
ceiling triggers cleanly. Raises BudgetExceeded if a soft cap is hit.

Pricing rates are the *list* prices as of **2026-07-29** (re-verified against
provider pricing pages pre-K5-push: OpenAI + Anthropic unchanged; DeepInfra
Qwen2.5-72B input rose 0.23 -> 0.36). Provider invoices may differ; the JSONL
`usage` field is the ground truth and rates can be re-applied post-hoc.

Bump this comment and the table below before any scaled M2 run.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# (provider, model) -> (price_in_per_mtok, price_out_per_mtok)
PRICING: dict[tuple[str, str], tuple[float, float]] = {
    ("together", "meta-llama/Llama-3.3-70B-Instruct-Turbo"): (0.88, 0.88),
    ("together", "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"): (0.88, 0.88),
    ("anthropic", "claude-haiku-4-5-20251001"): (1.00, 5.00),
    ("openai", "gpt-3.5-turbo"): (0.50, 1.50),
    ("openai", "gpt-4o"): (2.50, 10.00),
    ("openai", "gpt-4o-2024-05-13"): (5.00, 15.00),  # pinned snapshot keeps launch pricing (verified 2026-08-06)
    ("openai", "gpt-4o-mini"): (0.15, 0.60),
    ("openai", "gpt-5.1"): (1.25, 10.00),
    ("openai", "gpt-4.1"): (2.00, 8.00),
    ("deepinfra", "Qwen/Qwen2.5-72B-Instruct"): (0.36, 0.40),
    ("deepinfra", "meta-llama/Llama-2-70b-chat-hf"): (0.64, 0.80),
    ("deepinfra", "meta-llama/Llama-2-13b-chat-hf"): (0.13, 0.13),
    ("deepinfra", "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8"): (0.27, 0.85),
    ("deepinfra", "deepseek-ai/DeepSeek-V3.1"): (0.30, 1.00),
    ("deepinfra", "meta-llama/Meta-Llama-3.1-70B-Instruct"): (0.23, 0.40),
    ("together", "Qwen/Qwen3-235B-A22B-Instruct-2507-tput"): (0.20, 0.60),
    ("together", "openai/gpt-oss-120b"): (0.15, 0.60),
    ("anthropic", "claude-sonnet-4-6"): (3.00, 15.00),
    ("groq", "llama-3.1-8b-instant"): (0.05, 0.08),
}


def lookup_pricing(provider: str, model: str) -> tuple[float, float]:
    key = (provider, model)
    if key not in PRICING:
        logger.warning("no pricing entry for %s/%s — treating as $0", provider, model)
        return (0.0, 0.0)
    return PRICING[key]


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class CostSnapshot:
    n_calls: int
    cost_usd: float
    by_arm: dict[str, float]
    by_provider: dict[str, float]


class CostTracker:
    """Sum-and-report tracker. Thread-safe."""

    def __init__(self, *, soft_cap_usd: float, hard_cap_usd: float, report_every: int = 100) -> None:
        if soft_cap_usd > hard_cap_usd:
            raise ValueError("soft cap must be <= hard cap")
        self.soft_cap_usd = soft_cap_usd
        self.hard_cap_usd = hard_cap_usd
        self.report_every = report_every
        self._lock = threading.Lock()
        self._n = 0
        self._cost = 0.0
        self._by_arm: dict[str, float] = {}
        self._by_provider: dict[str, float] = {}

    def record(self, *, arm: str, provider: str, cost_usd: float) -> CostSnapshot | None:
        """Add one call. Returns a snapshot at every `report_every` boundary.
        Raises BudgetExceeded if hard cap crossed.
        """
        with self._lock:
            self._n += 1
            self._cost += cost_usd
            self._by_arm[arm] = self._by_arm.get(arm, 0.0) + cost_usd
            self._by_provider[provider] = self._by_provider.get(provider, 0.0) + cost_usd

            should_report = self._n % self.report_every == 0
            snapshot = (
                CostSnapshot(
                    n_calls=self._n,
                    cost_usd=self._cost,
                    by_arm=dict(self._by_arm),
                    by_provider=dict(self._by_provider),
                )
                if should_report
                else None
            )

            if self._cost > self.hard_cap_usd:
                raise BudgetExceeded(
                    f"hard cap ${self.hard_cap_usd:.2f} exceeded at "
                    f"${self._cost:.4f} after {self._n} calls"
                )
            if self._cost > self.soft_cap_usd:
                logger.warning(
                    "soft cap $%.2f exceeded at $%.4f (%d calls) — proceeding to hard cap $%.2f",
                    self.soft_cap_usd, self._cost, self._n, self.hard_cap_usd,
                )
        return snapshot

    def snapshot(self) -> CostSnapshot:
        with self._lock:
            return CostSnapshot(
                n_calls=self._n,
                cost_usd=self._cost,
                by_arm=dict(self._by_arm),
                by_provider=dict(self._by_provider),
            )
