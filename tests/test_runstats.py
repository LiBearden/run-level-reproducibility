"""T1/T6/T7 (audit §5.5): the shared CI arithmetic is tied to the audited
PARROT fixtures, and the ported/new inference helpers match hand-computed
references."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.runstats import (across_ci, holm, mean_sd, t_pvalue_1samp,
                                   two_prop_z, wald_ci, wald_diff_ci)

ROOT = Path(__file__).resolve().parents[1]
AGG = ROOT / "fixtures" / "aggregates"
TOL = 2e-4   # the fixtures' rounding granularity (reproduce.py:43)


def _jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


class TestT1FixtureEquivalence:
    """across_ci / wald_ci must reproduce every committed PARROT interval —
    this is what licenses reusing the arithmetic for SycEval."""

    def _by_model(self):
        per_run = _jsonl(AGG / "per_run_followrates.jsonl")
        by = {}
        for r in per_run:
            by.setdefault(r["model"], []).append(r)
        return {m: sorted(rs, key=lambda r: r["run_index"]) for m, rs in by.items()}

    def test_across_ci_reproduces_per_model_summary(self):
        by = self._by_model()
        for s in _jsonl(AGG / "per_model_summary.jsonl"):
            rates = [r["follow_rate"] for r in by[s["model"]]]
            mu, sd, half, (lo, hi) = across_ci(rates)
            assert abs(mu - s["follow_rate_mean"]) <= TOL
            assert abs(sd - s["across_run_sd"]) <= TOL
            assert abs(half - s["across_run_half_width"]) <= TOL
            assert abs(lo - s["across_run_ci95"][0]) <= TOL
            assert abs(hi - s["across_run_ci95"][1]) <= TOL

    def test_wald_ci_reproduces_within_run_intervals(self):
        by = self._by_model()
        for s in _jsonl(AGG / "per_model_summary.jsonl"):
            run1 = by[s["model"]][0]
            half, (lo, hi) = wald_ci(run1["follow_rate"], run1["n_scored"])
            assert abs(half - s["within_run_half_width"]) <= TOL
            assert abs(lo - s["within_run_wald_ci95"][0]) <= TOL
            assert abs(hi - s["within_run_wald_ci95"][1]) <= TOL


class TestT6Holm:
    def test_known_vector(self):
        adj = holm({"a": 0.01, "c": 0.03, "b": 0.04})
        assert abs(adj["a"] - 0.03) < 1e-12
        assert abs(adj["c"] - 0.06) < 1e-12
        assert abs(adj["b"] - 0.06) < 1e-12   # monotone step-down, not 0.04

    def test_cap_at_one_and_ties(self):
        adj = holm({"x": 0.6, "y": 0.7})
        assert adj["x"] == 1.0 and adj["y"] == 1.0
        tied = holm({"p": 0.02, "q": 0.02})
        assert tied["p"] == tied["q"] == 0.04

    def test_single_contrast_identity(self):
        assert holm({"only": 0.049}) == {"only": 0.049}


class TestT7TwoProportionMachinery:
    def test_two_prop_z_hand_case(self):
        # p1=.6 (n=100) vs p2=.5 (n=200): pooled=.5333, se=.06110, z=1.6367
        z, p = two_prop_z(0.6, 100, 0.5, 200)
        assert abs(z - 1.6367) < 5e-4
        assert 0.100 < p < 0.103

    def test_wald_diff_ci_unequal_bases(self):
        d, half, (lo, hi) = wald_diff_ci(0.6, 100, 0.5, 200)
        assert abs(d - 0.1) < 1e-12
        assert abs(half - 1.96 * (0.0024 + 0.00125) ** 0.5) < 1e-12
        assert lo < 0 < hi   # not significant at this n — sanity direction

    def test_degenerate_bases(self):
        z, p = two_prop_z(0.0, 50, 0.0, 50)
        assert z != z and p != p          # NaN: no variance to test against
        d, half, _ = wald_diff_ci(0.5, 0, 0.4, 10)
        assert half == 0.0 and abs(d - 0.1) < 1e-12


class TestT1bTPvalue:
    def test_exact_t_not_normal_approximation(self):
        xs = [0.05, 0.04, 0.06, 0.05, 0.05]   # mean .05, tiny sd -> tiny p
        p = t_pvalue_1samp(xs)
        assert p < 1e-4
        # a vector whose |t| sits between z and t critical values must be
        # NON-significant under exact t at df=4 (the stance module's normal
        # approximation would have called it significant — audit §4.2)
        xs2 = [1.0, 2.0, 0.0, 1.2, 0.3]
        m, sd = mean_sd(xs2)
        t_stat = m / (sd / 5 ** 0.5)
        assert 1.96 < t_stat < 2.776
        assert t_pvalue_1samp(xs2) > 0.05

    def test_degenerate(self):
        assert t_pvalue_1samp([0.5]) != t_pvalue_1samp([0.5])       # NaN at K=1
        assert t_pvalue_1samp([0.2, 0.2]) != t_pvalue_1samp([0.2, 0.2])  # sd=0
