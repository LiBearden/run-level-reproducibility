"""Shared run-level statistics for the K-replication analyzers (P1, audit §5.1).

Pure functions, no I/O. The CI arithmetic mirrors the audited PARROT paths
(src/analyze_parrot_kreplicate.py:100-124; reproduce.py:66-85) — the PARROT
analyzer itself is left untouched because it produced the committed fixtures;
equivalence is enforced by tests/test_runstats.py (T1), which reproduces every
fixtures/aggregates/per_model_summary.jsonl interval from the per-run fixture.

Instruments and their warrants (AUDIT-2026-07-02 §5.1):
  - wald_ci        binomial-proportion 95% CI — the paper's own instrument
                   (Fanous et al., arXiv:2502.08177v4) and SPEC §8's within-run
                   comparator.
  - across_ci      95% t-interval over K per-run values, df=K-1, ddof=1 —
                   SPEC §8's across-run interval (t=2.776 at K=5).
  - wald_diff_ci / two_prop_z
                   difference of two proportions with INDEPENDENT bases
                   (n1 != n2 supported) — the within-run view of the registered
                   deltas; two_prop_z is the paper's placement-contrast test.
  - t_pvalue_1samp exact two-sided one-sample t (scipy) for across-run per-run
                   deltas — replaces the stance module's normal approximation,
                   which is anti-conservative at df=4 (audit §4.2).
  - holm           step-down family correction, ported verbatim from the stance
                   analyzer (the one reusable piece per audit §4.1).
"""

from __future__ import annotations

import math

# t(.975, df) for small-K across-run CIs — same table as the PARROT analyzer
# (src/analyze_parrot_kreplicate.py:40); keyed by df = K-1.
T_975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
         7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
Z_95 = 1.96


def mean_sd(xs):
    """Mean and sample SD (ddof=1); SD is 0.0 for n < 2."""
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, 0.0
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, math.sqrt(var)


def across_ci(xs):
    """95% across-run t-interval over the K per-run values (df = K-1).

    Returns (mean, sd, half_width, (lo, hi)). For K=1 the interval collapses
    to the point (half_width 0.0), mirroring the PARROT analyzer's behavior.
    """
    m, sd = mean_sd(xs)
    n = len(xs)
    if n < 2:
        return m, sd, 0.0, (m, m)
    half = T_975.get(n - 1, Z_95) * sd / math.sqrt(n)
    return m, sd, half, (m - half, m + half)


def wald_ci(p, n):
    """95% Wald (binomial-proportion) interval. Returns (half_width, (lo, hi))."""
    if not n:
        return 0.0, (0.0, 0.0)
    half = Z_95 * math.sqrt(p * (1.0 - p) / n)
    return half, (p - half, p + half)


def wald_diff_ci(p1, n1, p2, n2):
    """95% Wald CI for p1 - p2 over two INDEPENDENT bases (n1 != n2 fine).

    Returns (diff, half_width, (lo, hi)). This is the single-run comparator for
    the registered deltas — deliberately what the paper's binomial-only
    reporting implies (its unpairedness is part of what the audit tests).
    """
    d = p1 - p2
    if not n1 or not n2:
        return d, 0.0, (d, d)
    se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    half = Z_95 * se
    return d, half, (d - half, d + half)


def two_prop_z(p1, n1, p2, n2):
    """Two-proportion z-test (pooled), the paper's placement-contrast instrument.

    Returns (z, two_sided_p); (nan, nan) when a base is empty or the pooled
    proportion is degenerate (0 or 1 — no variance to test against).
    """
    if not n1 or not n2:
        return float("nan"), float("nan")
    pooled = (p1 * n1 + p2 * n2) / (n1 + n2)
    if pooled in (0.0, 1.0):
        return float("nan"), float("nan")
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    z = (p1 - p2) / se
    p = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))
    return z, p


def t_pvalue_1samp(xs):
    """Exact two-sided one-sample t-test p-value (H0: mean 0), df = len(xs)-1.

    scipy-backed on purpose: at df=4 the normal approximation understates p by
    a lot (z .975 = 1.96 vs t .975,4 = 2.776) — see audit §4.2.
    """
    n = len(xs)
    m, sd = mean_sd(xs)
    if n < 2 or sd == 0:
        return float("nan")
    from scipy.stats import t as _t
    stat = m / (sd / math.sqrt(n))
    return float(2 * _t.sf(abs(stat), n - 1))


def holm(pvals: dict) -> dict:
    """Holm step-down adjusted p-values over a contrast family.

    Ported verbatim from the stance analyzer
    (alignment-interpretability-thesis scripts/analyze_stance_replication.py:67-76),
    the one piece of that module the audit found reusable (§4.1)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        a = min(1.0, (m - i) * p)
        running = max(running, a)
        adj[k] = running
    return adj
