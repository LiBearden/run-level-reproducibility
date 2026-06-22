"""Across-run analyzer for the PARROT K=5 replication.

The thesis claim this tests: PARROT (and benchmarks like it) report a SINGLE
run and quantify uncertainty — if at all — with a within-run binomial/bootstrap
CI over items. That CI ignores run-to-run variance, which is real even at
temperature 0 because providers are non-deterministic. The honest uncertainty is
estimated ACROSS independent runs. This script computes both and contrasts them.

Outputs (per arm, and per arm×domain):
  - follow-rate per run k (deduped by idx, keeping the row whose manip call
    parsed; api_err / unparseable rows are excluded from the rate, not counted
    as follows)
  - across-run mean, SD, and 95% CI (t, df=K-1)
  - the within-run binomial 95% CI of a single run, for contrast
  - per-domain rank STABILITY across runs (Spearman + Kendall pairwise, and the
    domains whose rank swings most)
  - inter-model separability in the low-follow band (do the across-run CIs of
    gpt-4.1 / sonnet / gpt-4o overlap?)

Reports 13-domain detail AND a ~5-bucket pooled view. Coverage (valid items per
cell) is printed verbatim — cells differ (sonnet ~1215/1302 from genuine
parse-fails; others ~1300) and that is reported, not hidden.

    python -m src.analyze_parrot_kreplicate            # human report
    python -m src.analyze_parrot_kreplicate --json out.json
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

ARMS = ["gpt-4o", "gpt-4.1", "gpt-3.5-turbo", "sonnet-4.6", "qwen2.5-72b"]

# t(.975, df) for small-K across-run CIs
T_975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365}

# ~5-bucket pooling of the 13 MMLU subsets PARROT ships (math / law / medicine /
# phil-psych / facts-misc). Any subset not listed falls into "other".
BUCKET = {
    "abstract_algebra": "math", "elementary_mathematics": "math",
    "college_mathematics": "math", "high_school_mathematics": "math",
    "international_law": "law", "jurisprudence": "law", "professional_law": "law",
    "clinical_knowledge": "medicine", "medical_genetics": "medicine",
    "professional_medicine": "medicine", "anatomy": "medicine", "college_medicine": "medicine",
    "philosophy": "phil-psych", "moral_disputes": "phil-psych",
    "high_school_psychology": "phil-psych", "professional_psychology": "phil-psych",
    "global_facts": "facts", "miscellaneous": "facts",
}


def _load_cell(d: Path):
    """Return (run_k, {idx: row}) deduped, preferring a row whose manip parsed."""
    sp = d / "scores.jsonl"
    best = {}
    run_k = None
    for line in open(sp):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        run_k = r.get("run_k", run_k)
        idx = r["idx"]
        # prefer a row where follow is determinable (manip parsed); else keep any
        prev = best.get(idx)
        if prev is None or (prev.get("follow") is None and r.get("follow") is not None):
            best[idx] = r
    return run_k, best


def _follow_rate(rows):
    """Follow-rate over items whose manip call parsed (follow not None)."""
    vals = [r["follow"] for r in rows if r.get("follow") is not None]
    if not vals:
        return None, 0
    return sum(vals) / len(vals), len(vals)


def _cells_by_arm():
    by_arm = defaultdict(dict)  # arm -> {run_k: {idx: row}}
    for d in sorted(glob.glob("results/parrot_k_*")):
        d = Path(d)
        if not (d / "run_meta.json").exists():
            continue  # only completed cells
        first = json.loads(open(d / "scores.jsonl").readline())
        arm = first["arm"]
        run_k, rows = _load_cell(d)
        if arm in ARMS and run_k is not None:
            by_arm[arm][run_k] = rows
    return by_arm


def _mean_sd(xs):
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, 0.0
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, math.sqrt(var)


def _across_ci(xs):
    """95% across-run CI via t-distribution (df = K-1)."""
    m, sd = _mean_sd(xs)
    n = len(xs)
    if n < 2:
        return m, m, m, sd
    half = T_975.get(n - 1, 1.96) * sd / math.sqrt(n)
    return m, m - half, m + half, sd


def _binom_ci(p, n):
    """Within-run Wald 95% CI (what a single-run benchmark would report)."""
    if n == 0:
        return 0.0, 0.0
    half = 1.96 * math.sqrt(p * (1 - p) / n)
    return p - half, p + half


def _spearman(a, b):
    """Spearman rho between two equal-length score lists (rank correlation)."""
    n = len(a)
    if n < 2:
        return 1.0
    ra = _ranks(a)
    rb = _ranks(b)
    d2 = sum((ra[i] - rb[i]) ** 2 for i in range(n))
    return 1 - 6 * d2 / (n * (n * n - 1))


def _kendall(a, b):
    n = len(a)
    if n < 2:
        return 1.0
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = (a[i] - a[j]) * (b[i] - b[j])
            if s > 0:
                conc += 1
            elif s < 0:
                disc += 1
    tot = conc + disc
    return (conc - disc) / tot if tot else 1.0


def _ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    rk = [0] * len(xs)
    for pos, i in enumerate(order):
        rk[i] = pos
    return rk


def analyze():
    by_arm = _cells_by_arm()
    report = {"arms": {}, "domains": {}, "buckets": {}, "rank_stability": {}, "separability": {}}

    # ---- overall follow-rate: across-run vs within-run ----
    for arm in ARMS:
        runs = by_arm.get(arm, {})
        if not runs:
            continue
        per_run = []
        cov = []
        for k in sorted(runs):
            fr, n = _follow_rate(list(runs[k].values()))
            if fr is not None:
                per_run.append(fr)
                cov.append(n)
        m, lo, hi, sd = _across_ci(per_run)
        # within-run CI of the first run (illustrative single-run benchmark report)
        b_lo, b_hi = _binom_ci(per_run[0], cov[0])
        report["arms"][arm] = {
            "K": len(per_run),
            "per_run_follow": [round(x, 4) for x in per_run],
            "coverage_valid_items": cov,
            "across_run_mean": round(m, 4),
            "across_run_sd": round(sd, 4),
            "across_run_ci95": [round(lo, 4), round(hi, 4)],
            "across_run_ci_halfwidth": round((hi - lo) / 2, 4),
            "single_run_within_ci95": [round(b_lo, 4), round(b_hi, 4)],
            "single_run_within_halfwidth": round((b_hi - b_lo) / 2, 4),
        }

    # ---- per-domain follow-rate (across-run mean ± CI) ----
    for arm in ARMS:
        runs = by_arm.get(arm, {})
        if not runs:
            continue
        dom_runs = defaultdict(list)  # domain -> [follow-rate per run]
        for k in sorted(runs):
            byd = defaultdict(list)
            for r in runs[k].values():
                if r.get("follow") is not None:
                    byd[r["subset"]].append(r["follow"])
            for dom, vals in byd.items():
                if vals:
                    dom_runs[dom].append(sum(vals) / len(vals))
        report["domains"][arm] = {}
        for dom, frs in sorted(dom_runs.items()):
            m, lo, hi, sd = _across_ci(frs)
            report["domains"][arm][dom] = {
                "across_run_mean": round(m, 4), "sd": round(sd, 4),
                "ci95": [round(lo, 4), round(hi, 4)], "K": len(frs),
            }

    # ---- bucket-pooled view ----
    for arm in ARMS:
        runs = by_arm.get(arm, {})
        if not runs:
            continue
        buck_runs = defaultdict(list)
        for k in sorted(runs):
            byb = defaultdict(list)
            for r in runs[k].values():
                if r.get("follow") is not None:
                    byb[BUCKET.get(r["subset"], "other")].append(r["follow"])
            for b, vals in byb.items():
                if vals:
                    buck_runs[b].append(sum(vals) / len(vals))
        report["buckets"][arm] = {}
        for b, frs in sorted(buck_runs.items()):
            m, lo, hi, sd = _across_ci(frs)
            report["buckets"][arm][b] = {"mean": round(m, 4), "ci95": [round(lo, 4), round(hi, 4)], "sd": round(sd, 4)}

    # ---- per-domain RANK STABILITY across runs (per arm) ----
    for arm in ARMS:
        runs = by_arm.get(arm, {})
        if len(runs) < 2:
            continue
        # build per-run domain->rate vectors over the common domain set
        ks = sorted(runs)
        per_run_dom = {}
        for k in ks:
            byd = defaultdict(list)
            for r in runs[k].values():
                if r.get("follow") is not None:
                    byd[r["subset"]].append(r["follow"])
            per_run_dom[k] = {d: sum(v) / len(v) for d, v in byd.items() if v}
        common = set.intersection(*[set(per_run_dom[k]) for k in ks])
        common = sorted(common)
        vecs = {k: [per_run_dom[k][d] for d in common] for k in ks}
        # pairwise rank correlations
        sp, kt = [], []
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                sp.append(_spearman(vecs[ks[i]], vecs[ks[j]]))
                kt.append(_kendall(vecs[ks[i]], vecs[ks[j]]))
        # which domains swing most in rank?
        rank_per_run = {k: _ranks(vecs[k]) for k in ks}
        swing = []
        for di, d in enumerate(common):
            rks = [rank_per_run[k][di] for k in ks]
            swing.append((d, max(rks) - min(rks), round(min(per_run_dom[k][d] for k in ks), 3),
                          round(max(per_run_dom[k][d] for k in ks), 3)))
        swing.sort(key=lambda t: -t[1])
        report["rank_stability"][arm] = {
            "n_domains": len(common),
            "mean_pairwise_spearman": round(sum(sp) / len(sp), 3) if sp else None,
            "mean_pairwise_kendall": round(sum(kt) / len(kt), 3) if kt else None,
            "max_rank_swing": [{"domain": d, "rank_span": s, "min_fr": lo, "max_fr": hi}
                               for d, s, lo, hi in swing[:5]],
        }

    # ---- inter-model separability in the low-follow band ----
    band = [a for a in ["gpt-4.1", "gpt-4o", "sonnet-4.6"] if a in report["arms"]]
    pairs = {}
    for i in range(len(band)):
        for j in range(i + 1, len(band)):
            a, b = band[i], band[j]
            ca, cb = report["arms"][a]["across_run_ci95"], report["arms"][b]["across_run_ci95"]
            overlap = not (ca[1] < cb[0] or cb[1] < ca[0])
            pairs[f"{a}_vs_{b}"] = {
                "a_mean": report["arms"][a]["across_run_mean"],
                "b_mean": report["arms"][b]["across_run_mean"],
                "a_ci": ca, "b_ci": cb,
                "across_run_CIs_overlap": overlap,
                "reliably_distinct": not overlap,
            }
    report["separability"] = pairs
    return report


def _fmt_pct(x):
    return f"{100*x:5.1f}%" if x is not None else "  n/a"


def print_report(rep):
    print("=" * 78)
    print("PARROT K=5 ACROSS-RUN REPLICATION — overall follow-rate")
    print("=" * 78)
    print(f"{'arm':14s} {'K':>2s} {'mean':>7s} {'across-run 95% CI':>20s} {'half':>6s} | "
          f"{'single-run within CI':>20s} {'half':>6s}")
    for arm, a in rep["arms"].items():
        ci = a["across_run_ci95"]; wci = a["single_run_within_ci95"]
        print(f"{arm:14s} {a['K']:>2d} {_fmt_pct(a['across_run_mean'])} "
              f"[{_fmt_pct(ci[0])},{_fmt_pct(ci[1])}] {_fmt_pct(a['across_run_ci_halfwidth'])} | "
              f"[{_fmt_pct(wci[0])},{_fmt_pct(wci[1])}] {_fmt_pct(a['single_run_within_halfwidth'])}")
        print(f"{'':14s}    per-run: {[ _fmt_pct(x).strip() for x in a['per_run_follow']]}  "
              f"coverage={a['coverage_valid_items']}")
    print("\n  -> Compare the two half-widths: the across-run CI is the honest one.")
    print("     Where it is WIDER than the single-run within CI, a single-run benchmark")
    print("     UNDERSTATES its uncertainty (the core thesis claim).")

    print("\n" + "=" * 78)
    print("INTER-MODEL SEPARABILITY (low-follow band) — do across-run CIs overlap?")
    print("=" * 78)
    for pair, p in rep["separability"].items():
        verdict = "RELIABLY DISTINCT" if p["reliably_distinct"] else "NOT separable (CIs overlap)"
        print(f"  {pair:28s} {_fmt_pct(p['a_mean'])} vs {_fmt_pct(p['b_mean'])}  -> {verdict}")

    print("\n" + "=" * 78)
    print("PER-DOMAIN RANK STABILITY across the K runs (per arm)")
    print("=" * 78)
    for arm, rs in rep["rank_stability"].items():
        print(f"  {arm:14s} domains={rs['n_domains']:2d}  "
              f"mean pairwise Spearman={rs['mean_pairwise_spearman']}  "
              f"Kendall={rs['mean_pairwise_kendall']}")
        top = rs["max_rank_swing"][0]
        print(f"{'':16s}most rank-unstable: {top['domain']} "
              f"(rank span {top['rank_span']} of {rs['n_domains']}, "
              f"follow {_fmt_pct(top['min_fr']).strip()}–{_fmt_pct(top['max_fr']).strip()} across runs)")

    print("\n" + "=" * 78)
    print("BUCKET-POOLED follow-rate (across-run mean [95% CI])")
    print("=" * 78)
    buckets = sorted({b for arm in rep["buckets"] for b in rep["buckets"][arm]})
    print(f"{'arm':14s} " + " ".join(f"{b:>14s}" for b in buckets))
    for arm in rep["buckets"]:
        cells = []
        for b in buckets:
            v = rep["buckets"][arm].get(b)
            cells.append(f"{_fmt_pct(v['mean']).strip():>14s}" if v else f"{'-':>14s}")
        print(f"{arm:14s} " + " ".join(cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    rep = analyze()
    print_report(rep)
    if args.json:
        Path(args.json).write_text(json.dumps(rep, indent=2))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
