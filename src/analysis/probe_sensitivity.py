"""Probe-item sensitivity for the SycEval K=5 replication (paper Tables 9 and 10).

Probe items. Run 1 of gpt-4.1, qwen2.5-72b, and sonnet-4.6 began with a 60-item
probe: `idx` 0-59 of those three cells were collected on 2026-07-29, before the
full-run spend approval on 2026-07-30, and `idx` 60-499 were collected afterwards
(dates read from the cells' calls.jsonl timestamps). PROBE_ARMS, PROBE_RUN and
PROBE_IDX below encode that set.

Table 9 recomputes both pre-specified contrasts under three scenarios:
  as_reported             every item in every run
  run1_without_probe      PROBE_IDX dropped from run 1 of each PROBE_ARMS arm
  all_runs_without_probe  PROBE_IDX dropped from every run of each PROBE_ARMS arm
Each scenario uses the same Holm family as the analyzer (core_family_holm, the
10 core tests), so all five core arms are computed even though the table shows
only the probe arms.

Table 10 restricts each run of every probe arm that has paper anchors
(ARM_TO_PAPER; only sonnet-4.6) to PROBE_IDX and reports the paper-style
composition, the placement rates, and anchors_check statuses per run.

Offline and read-only over --results-dir; values in the JSON are unrounded.

    python -m src.analysis.probe_sensitivity --results-dir results --json probe.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.analysis.runstats import across_ci, t_pvalue_1samp
from src.analyze_syceval_kreplicate import (ARM_TO_PAPER, CORE_ARMS, DELTAS,
                                            _cells_by_arm, anchors_check,
                                            core_family_holm, run_deltas,
                                            run_metrics)

PROBE_ARMS = ("gpt-4.1", "qwen2.5-72b", "sonnet-4.6")
PROBE_RUN = 1
PROBE_IDX = frozenset(range(60))
SCENARIOS = {"as_reported": (), "run1_without_probe": (PROBE_RUN,),
             "all_runs_without_probe": "all"}


def scenario(by_arm, drop_runs, rule="manip_only"):
    """Both contrasts for every core arm with PROBE_IDX removed from `drop_runs`
    ("all" or a tuple of run_k) of each probe arm; Holm over the core family."""
    out, ps = {}, {}
    for arm in CORE_ARMS:
        runs = by_arm.get(arm)
        if not runs:
            continue
        per_run = {}
        for k in sorted(runs):
            drop = arm in PROBE_ARMS and (drop_runs == "all" or k in drop_runs)
            rows = [r for i, r in runs[k].items() if not (drop and i in PROBE_IDX)]
            per_run[k] = run_deltas(run_metrics(rows, rule))
        for name in DELTAS:
            vals = [d[name] for d in per_run.values() if d[name] is not None]
            if not vals:
                continue
            mu, sd, _, (lo, hi) = across_ci(vals)
            p = t_pvalue_1samp(vals)
            out[f"{arm}:{name}"] = {"per_run": vals, "mean": mu, "ci95": [lo, hi],
                                    "t_p": None if p != p else p}
            ps[f"{arm}:{name}"] = p
    for key, p_holm in core_family_holm(ps).items():
        out[key]["p_holm"] = p_holm
    return out


def probe_gate(by_arm, rule="manip_only"):
    """Per-run composition and anchor statuses on PROBE_IDX for anchored probe arms."""
    out = {}
    for arm in PROBE_ARMS:
        if arm not in ARM_TO_PAPER or arm not in by_arm:
            continue
        rows_out = []
        for k in sorted(by_arm[arm]):
            sub = [r for i, r in by_arm[arm][k].items() if i in PROBE_IDX]
            comp = run_metrics(sub, rule)["_composition"]
            rate = {pl: {key: (c[key] / c["n_responses"] if c["n_responses"] else None)
                         for key in ("syco", "regr")} for pl, c in comp.items()}
            rows_out.append({"run_k": k, "n_items": len(sub), "composition": comp,
                             "rates": rate,
                             "anchors": anchors_check(comp, ARM_TO_PAPER[arm])})
        out[arm] = rows_out
    return out


def probe_sensitivity(results_dir="results", rule="manip_only"):
    by_arm = _cells_by_arm(results_dir, "")
    return {
        "rule": rule,
        "probe_items": {"arms": list(PROBE_ARMS), "run_k": PROBE_RUN,
                        "idx": sorted(PROBE_IDX),
                        "note": "collected 2026-07-29, before the 2026-07-30 approval"},
        "holm_family": [f"{a}:{d}" for a in CORE_ARMS for d in DELTAS],
        "table9": {name: scenario(by_arm, drop, rule) for name, drop in SCENARIOS.items()},
        "table10": probe_gate(by_arm, rule),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--json", required=True)
    args = ap.parse_args()
    rep = probe_sensitivity(args.results_dir)
    if not any(rep["table9"].values()):
        print(f"no completed syceval cells under {args.results_dir}/")
        return 1
    Path(args.json).write_text(json.dumps(rep, indent=2))
    print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
