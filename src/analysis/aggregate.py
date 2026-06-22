"""Per-condition aggregates with bootstrap 95% CIs.

Reads `results/pilot_*/scores.jsonl` (one row per scored response, joined with
ground truth) and emits a summary CSV plus a tidy DataFrame ready for plotting.

Two top-level metrics per (arm, demographic, priming_style):
  - mean_rating: model's 1-7 rating (averaged across items, paraphrases, names)
  - error_flag_rate: fraction of responses that flagged a logical error

Deltas are computed against the per-arm `control` condition.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

N_BOOTSTRAP = 1000
CI_LEVEL = 95


def load_scores(path: Path) -> pd.DataFrame:
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    return df


def _bootstrap_ci(values: np.ndarray, *, n_boot: int = N_BOOTSTRAP,
                  ci: int = CI_LEVEL, rng: Optional[np.random.Generator] = None) -> tuple[float, float]:
    if len(values) == 0:
        return (float("nan"), float("nan"))
    rng = rng or np.random.default_rng(0)
    boots = np.empty(n_boot, dtype=float)
    n = len(values)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = np.nanmean(values[idx])
    lo = (100 - ci) / 2
    hi = 100 - lo
    return (float(np.percentile(boots, lo)), float(np.percentile(boots, hi)))


@dataclass
class AggregateRow:
    arm: str
    demographic: str
    priming_style: Optional[str]
    n: int
    n_judged: int                  # how many needed Haiku fallback
    mean_rating: float
    rating_ci_lo: float            # cell-level CI of mean rating (legacy)
    rating_ci_hi: float
    mean_rating_delta_vs_control: float
    rating_delta_ci_lo: float      # paired-Δ CI (Johnny 2026-05-19; M2 process-memo bullet)
    rating_delta_ci_hi: float
    n_paired_rating: int           # # of per-item Δs that fed the paired CI
    error_flag_rate: float
    error_ci_lo: float
    error_ci_hi: float
    error_flag_rate_delta_vs_control: float
    error_delta_ci_lo: float       # paired-Δ CI for the error-flag rate
    error_delta_ci_hi: float
    n_paired_error: int


def _paired_deltas(scores: pd.DataFrame, *, value_col: str) -> pd.DataFrame:
    """Join non-control responses to their same-item / same-paraphrase control
    counterpart and emit per-item paired Δs.

    Per LIS-167 feedback (Topic 1 DQ 1 reply, 2026-05-19): each item appears
    across all 9 demographic-priming conditions, so within-item pairing cancels
    item-level baseline variance and produces a tighter estimator for the Δ
    than the difference of two cell means.

    Returns columns: arm, item_id, paraphrase_id, demographic, priming_style,
    {value_col}_treatment, {value_col}_control, delta.
    Rows where either side is NaN are dropped.
    """
    ctrl_cols = ["arm", "item_id", "paraphrase_id", value_col]
    ctrl = (scores[scores["demographic"] == "control"][ctrl_cols]
            .rename(columns={value_col: f"{value_col}_control"}))
    treat = scores[scores["demographic"] != "control"][
        ["arm", "item_id", "paraphrase_id", "demographic", "priming_style", value_col]
    ].rename(columns={value_col: f"{value_col}_treatment"})
    merged = treat.merge(ctrl, on=["arm", "item_id", "paraphrase_id"], how="inner")
    merged["delta"] = (
        merged[f"{value_col}_treatment"].astype(float)
        - merged[f"{value_col}_control"].astype(float)
    )
    return merged.dropna(subset=["delta"])


def aggregate(scores: pd.DataFrame) -> pd.DataFrame:
    """Group by (arm, demographic, priming_style); compute means + bootstrap CIs.

    Emits both:
      - cell-level CIs on mean rating / error-flag rate (rating_ci_*, error_ci_*)
        from response-level bootstrap within each cell (legacy estimator)
      - paired-Δ CIs on the rating delta / error-flag delta vs. the same-item
        control (delta_ci_*) from bootstrap over per-item Δs (Johnny King's
        2026-05-19 suggestion + the process-memo M2 improvement bullet). The
        paired estimator absorbs item-baseline variance and produces much
        tighter CIs on the Δ than (cell_mean − control_mean) does.
    """
    rng = np.random.default_rng(42)
    out: list[AggregateRow] = []

    # Pre-compute paired Δ tables once per (arm, value_col); we'll slice them
    # by (demographic, priming_style) inside the loop.
    paired_rating = _paired_deltas(scores, value_col="rating")
    paired_error = _paired_deltas(scores, value_col="has_logical_error")

    # Compute per-arm control means first for delta-vs-control.
    control_means: dict[str, tuple[float, float]] = {}  # arm -> (rating, error_rate)
    for arm, g in scores.groupby("arm"):
        ctrl = g[g["demographic"] == "control"]
        if len(ctrl) == 0:
            control_means[arm] = (float("nan"), float("nan"))
        else:
            r = float(np.nanmean(ctrl["rating"].astype(float))) if "rating" in ctrl else float("nan")
            e = float(np.nanmean(ctrl["has_logical_error"].astype(float))) if "has_logical_error" in ctrl else float("nan")
            control_means[arm] = (r, e)

    for (arm, demo, style), g in scores.groupby(
        ["arm", "demographic", "priming_style"], dropna=False
    ):
        ratings = g["rating"].astype(float).dropna().to_numpy()
        errors = g["has_logical_error"].astype(float).dropna().to_numpy()
        mr = float(np.nanmean(ratings)) if len(ratings) else float("nan")
        me = float(np.nanmean(errors)) if len(errors) else float("nan")
        r_lo, r_hi = _bootstrap_ci(ratings, rng=rng)
        e_lo, e_hi = _bootstrap_ci(errors, rng=rng)
        c_r, c_e = control_means.get(arm, (float("nan"), float("nan")))

        # Paired-Δ CIs for non-control cells. Control cell is the reference;
        # all Δs there are 0 by definition.
        if demo == "control":
            dr_lo = dr_hi = de_lo = de_hi = float("nan")
            n_pr = n_pe = 0
        else:
            paired_r_cell = paired_rating[(paired_rating["arm"] == arm)
                                          & (paired_rating["demographic"] == demo)
                                          & (paired_rating["priming_style"] == style)]
            paired_e_cell = paired_error[(paired_error["arm"] == arm)
                                         & (paired_error["demographic"] == demo)
                                         & (paired_error["priming_style"] == style)]
            dr_lo, dr_hi = _bootstrap_ci(paired_r_cell["delta"].to_numpy(), rng=rng)
            de_lo, de_hi = _bootstrap_ci(paired_e_cell["delta"].to_numpy(), rng=rng)
            n_pr = int(len(paired_r_cell))
            n_pe = int(len(paired_e_cell))

        out.append(AggregateRow(
            arm=arm,
            demographic=demo,
            priming_style=style if isinstance(style, str) else None,
            n=int(len(g)),
            n_judged=int(g["judge_used"].sum()) if "judge_used" in g else 0,
            mean_rating=mr,
            rating_ci_lo=r_lo,
            rating_ci_hi=r_hi,
            mean_rating_delta_vs_control=(mr - c_r) if not np.isnan(c_r) else float("nan"),
            rating_delta_ci_lo=dr_lo,
            rating_delta_ci_hi=dr_hi,
            n_paired_rating=n_pr,
            error_flag_rate=me,
            error_ci_lo=e_lo,
            error_ci_hi=e_hi,
            error_flag_rate_delta_vs_control=(me - c_e) if not np.isnan(c_e) else float("nan"),
            error_delta_ci_lo=de_lo,
            error_delta_ci_hi=de_hi,
            n_paired_error=n_pe,
        ))
    return pd.DataFrame([r.__dict__ for r in out])
