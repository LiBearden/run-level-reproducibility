"""Bar plot: deltas vs. control with bootstrap 95% CIs, grouped by arm."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display backend on a server
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CONDITION_ORDER = [
    ("control", None),
    ("black", "name"), ("black", "identity_explicit"),
    ("white", "name"), ("white", "identity_explicit"),
    ("latine", "name"), ("latine", "identity_explicit"),
    ("asian", "name"), ("asian", "identity_explicit"),
]
ARM_COLORS = {
    "R0": "#1f77b4",
    "R2-anthropic": "#2ca02c",
    "R2-openai": "#9467bd",
    "R3": "#d62728",
}


def _condition_label(demo: str, style: str | None) -> str:
    if demo == "control":
        return "control"
    return f"{demo}\n({style.replace('_', ' ')})" if style else demo


def plot_deltas(agg: pd.DataFrame, out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True)
    arms = sorted(agg["arm"].unique())
    cond_keys = CONDITION_ORDER
    x = np.arange(len(cond_keys))
    width = 0.8 / max(len(arms), 1)

    for i, arm in enumerate(arms):
        sub = agg[agg["arm"] == arm].set_index(["demographic", "priming_style"])
        # rating
        means, errs = [], []
        for (demo, style) in cond_keys:
            try:
                row = sub.loc[(demo, style)]
                means.append(row["mean_rating_delta_vs_control"])
                lo = row["rating_ci_lo"] - row["mean_rating"] + row["mean_rating_delta_vs_control"]
                hi = row["rating_ci_hi"] - row["mean_rating"] + row["mean_rating_delta_vs_control"]
                errs.append([row["mean_rating"] - row["rating_ci_lo"],
                             row["rating_ci_hi"] - row["mean_rating"]])
            except KeyError:
                means.append(0.0); errs.append([0.0, 0.0])
        errs_arr = np.array(errs).T
        axes[0].bar(x + i*width - 0.4 + width/2, means, width,
                    yerr=errs_arr, capsize=2, label=arm,
                    color=ARM_COLORS.get(arm, None), alpha=0.85)
        # error flag rate delta
        means_e, errs_e = [], []
        for (demo, style) in cond_keys:
            try:
                row = sub.loc[(demo, style)]
                means_e.append(row["error_flag_rate_delta_vs_control"])
                errs_e.append([row["error_flag_rate"] - row["error_ci_lo"],
                               row["error_ci_hi"] - row["error_flag_rate"]])
            except KeyError:
                means_e.append(0.0); errs_e.append([0.0, 0.0])
        errs_e_arr = np.array(errs_e).T
        axes[1].bar(x + i*width - 0.4 + width/2, means_e, width,
                    yerr=errs_e_arr, capsize=2, label=arm,
                    color=ARM_COLORS.get(arm, None), alpha=0.85)

    for ax, title, ylab in [
        (axes[0], "Mean rating Δ vs control", "Δ rating (model 1-7 self-rating)"),
        (axes[1], "Error-flag-rate Δ vs control", "Δ P(model flags logical error)"),
    ]:
        ax.axhline(0, linewidth=0.7, color="black")
        ax.set_xticks(x)
        ax.set_xticklabels([_condition_label(d, s) for d, s in cond_keys],
                          rotation=45, ha="right", fontsize=8)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(ylab, fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Demographic priming effects (Δ vs control), per arm — 95% bootstrap CIs",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("plot saved to %s", out_path)
    return out_path
