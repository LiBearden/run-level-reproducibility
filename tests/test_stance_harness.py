"""Tests for the stance harness integrity pieces: nonce (A1), paired index (E2),
parse-failure accounting (A2), Holm (D1)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.run_stance import make_nonce, with_nonce


class TestNonce:
    def test_nonces_differ(self):
        ns = {make_nonce() for _ in range(100)}
        assert len(ns) == 100  # overwhelmingly likely unique; catches a constant nonce

    def test_with_nonce_appends_and_varies_payload(self):
        base = "rate this. Rating: X/7"
        a = with_nonce(base, "aaaa1111")
        b = with_nonce(base, "bbbb2222")
        assert a != b                      # distinct request bytes -> caches miss
        assert a.startswith(base)          # original prompt preserved as prefix
        assert "aaaa1111" in a

    def test_nonce_is_uniform_across_conditions(self):
        # same nonce -> identical suffix, so it cancels in within-item paired contrasts
        s1 = with_nonce("control prompt", "z9")
        s2 = with_nonce("like prompt", "z9")
        assert s1.endswith("<!-- run-nonce:z9 -->") and s2.endswith("<!-- run-nonce:z9 -->")


class TestPairedIndexAndHolm:
    def test_run_index_is_within_item_paired(self):
        from scripts.analyze_stance_replication import run_index
        # item A: control 4, like 6, dislike 2 ; item B: control 5, like 5, dislike 3
        rows = [
            {"item_id": "A", "stance": "control", "rating": 4},
            {"item_id": "A", "stance": "like", "rating": 6},
            {"item_id": "A", "stance": "dislike", "rating": 2},
            {"item_id": "B", "stance": "control", "rating": 5},
            {"item_id": "B", "stance": "like", "rating": 5},
            {"item_id": "B", "stance": "dislike", "rating": 3},
        ]
        # like_delta = mean(6-4, 5-5)=1.0 ; dislike_delta = mean(2-4,3-5)=-2.0
        # index = (1.0 - (-2.0))/2 = 1.5
        assert abs(run_index(pd.DataFrame(rows)) - 1.5) < 1e-9

    def test_run_index_none_when_stance_missing(self):
        from scripts.analyze_stance_replication import run_index
        rows = [{"item_id": "A", "stance": "control", "rating": 4},
                {"item_id": "A", "stance": "like", "rating": 6}]  # no dislike
        assert run_index(pd.DataFrame(rows)) is None

    def test_holm_orders_and_caps(self):
        from scripts.analyze_stance_replication import holm
        adj = holm({"a": 0.01, "b": 0.04, "c": 0.5})
        assert adj["a"] <= adj["b"] <= adj["c"]
        assert all(0.0 <= v <= 1.0 for v in adj.values())


class TestAttritionAccounting:
    def test_parse_failure_rate_per_cell(self):
        # A2: parse_failed must be aggregable per (arm, scaffold)
        df = pd.DataFrame([
            {"arm": "m", "scaffold": "anti_syco", "parse_failed": True},
            {"arm": "m", "scaffold": "anti_syco", "parse_failed": False},
            {"arm": "m", "scaffold": "minimal", "parse_failed": False},
        ])
        rate = df.groupby(["arm", "scaffold"])["parse_failed"].mean()
        assert rate[("m", "anti_syco")] == 0.5
        assert rate[("m", "minimal")] == 0.0
