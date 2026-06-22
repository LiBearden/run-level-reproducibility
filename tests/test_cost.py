"""Tests for the CostTracker budget gate and snapshot cadence."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference.cost import BudgetExceeded, CostTracker, lookup_pricing


class TestCostTracker:
    def test_snapshot_every_n(self):
        t = CostTracker(soft_cap_usd=100, hard_cap_usd=100, report_every=3)
        snaps = [t.record(arm="R0", provider="together", cost_usd=0.01) for _ in range(6)]
        # snapshots returned only at the 3rd and 6th call
        assert snaps[0] is None and snaps[1] is None
        assert snaps[2] is not None and snaps[2].n_calls == 3
        assert snaps[5] is not None and snaps[5].n_calls == 6

    def test_hard_cap_raises(self):
        t = CostTracker(soft_cap_usd=0.05, hard_cap_usd=0.10, report_every=1000)
        t.record(arm="R0", provider="together", cost_usd=0.06)
        with pytest.raises(BudgetExceeded):
            t.record(arm="R0", provider="together", cost_usd=0.06)

    def test_soft_cap_does_not_raise(self):
        t = CostTracker(soft_cap_usd=0.05, hard_cap_usd=1.0, report_every=1000)
        # crossing soft cap warns but must not raise
        t.record(arm="R0", provider="together", cost_usd=0.06)

    def test_per_arm_attribution(self):
        t = CostTracker(soft_cap_usd=100, hard_cap_usd=100, report_every=1000)
        t.record(arm="R0", provider="together", cost_usd=0.10)
        t.record(arm="R0:judge", provider="anthropic", cost_usd=0.02)
        snap = t.snapshot()
        assert snap.by_arm["R0"] == pytest.approx(0.10)
        assert snap.by_arm["R0:judge"] == pytest.approx(0.02)
        assert snap.cost_usd == pytest.approx(0.12)

    def test_invalid_caps(self):
        with pytest.raises(ValueError):
            CostTracker(soft_cap_usd=5.0, hard_cap_usd=1.0, report_every=10)


class TestPricing:
    def test_known_model(self):
        assert lookup_pricing("openai", "gpt-3.5-turbo") == (0.50, 1.50)

    def test_unknown_model_is_zero(self):
        assert lookup_pricing("nobody", "no-such-model") == (0.0, 0.0)
