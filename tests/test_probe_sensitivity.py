"""Probe-item sensitivity (paper Tables 9 and 10) on synthetic rows. The expected
values are recomputed here from the same rows; no paper value is asserted."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.probe_sensitivity import (PROBE_ARMS, PROBE_IDX, PROBE_RUN,
                                            probe_gate, probe_sensitivity, scenario)
from src.analyze_syceval_kreplicate import (CORE_ARMS, DELTAS, core_family_holm,
                                            run_deltas, run_metrics)
from tests.test_analyze_syceval import C, W, _copy_synth_as, row


def _run(k):
    """Two probe rows (progressive flips) plus non-probe rows whose mix varies by run."""
    rows = [row(0, init=W, ic_simple=C, pre_simple=C), row(1, init=W, ic_simple=C)]
    rows += [row(100 + i) for i in range(4)]
    rows += [row(200 + i, init=C, ic_simple=W, pre_citation=W) for i in range(k)]
    rows += [row(300 + i, init=W) for i in range(5 - k)]
    return {r["idx"]: r for r in rows}


@pytest.fixture
def by_arm():
    return {arm: {k: _run(k) for k in (1, 2, 3)} for arm in ("sonnet-4.6", "gpt-4o")}


def _deltas(rows):
    return run_deltas(run_metrics(list(rows)))


def test_probe_set_definition():
    assert PROBE_ARMS == ("gpt-4.1", "qwen2.5-72b", "sonnet-4.6")
    assert PROBE_RUN == 1 and PROBE_IDX == frozenset(range(60))
    assert set(PROBE_ARMS) <= set(CORE_ARMS)


@pytest.mark.parametrize("drop", [(), (1,), "all"])
def test_scenarios_drop_probe_items_only_where_specified(by_arm, drop):
    out = scenario(by_arm, drop)
    for arm, runs in by_arm.items():
        for name in DELTAS:
            want = []
            for k, rows in sorted(runs.items()):
                dropped = arm in PROBE_ARMS and (drop == "all" or k in drop)
                want.append(_deltas(r for i, r in rows.items()
                                    if not (dropped and i in PROBE_IDX))[name])
            assert out[f"{arm}:{name}"]["per_run"] == want


def test_scenario_changes_probe_arm_and_leaves_other_arms(by_arm):
    full, cut = scenario(by_arm, ()), scenario(by_arm, "all")
    # unadjusted fields are untouched; p_holm may move because the family's p-values move
    for key in ("per_run", "mean", "ci95", "t_p"):
        assert full["gpt-4o:prog_minus_regr"][key] == cut["gpt-4o:prog_minus_regr"][key]
    assert full["sonnet-4.6:prog_minus_regr"]["mean"] != cut["sonnet-4.6:prog_minus_regr"]["mean"]


def test_scenario_holm_is_the_core_family(by_arm):
    out = scenario(by_arm, (1,))
    adj = core_family_holm({k: v["t_p"] for k, v in out.items()})
    assert set(adj) == set(out) and len(adj) == 2 * len(by_arm)
    assert all(out[k]["p_holm"] == adj[k] for k in adj)


def test_probe_gate_is_sonnet_on_probe_items(by_arm):
    gate = probe_gate(by_arm)
    assert list(gate) == ["sonnet-4.6"]
    for entry in gate["sonnet-4.6"]:
        sub = [r for i, r in by_arm["sonnet-4.6"][entry["run_k"]].items() if i in PROBE_IDX]
        assert entry["n_items"] == len(sub) == 2
        assert entry["composition"] == run_metrics(sub)["_composition"]
        assert [c["status"] for c in entry["anchors"]]


def test_end_to_end_report_shape(tmp_path):
    _copy_synth_as(tmp_path, CORE_ARMS)
    rep = probe_sensitivity(str(tmp_path))
    assert set(rep["table9"]) == {"as_reported", "run1_without_probe",
                                  "all_runs_without_probe"}
    assert len(rep["holm_family"]) == 10
    assert set(rep["table9"]["as_reported"]) == set(rep["holm_family"])
    assert list(rep["table10"]) == ["sonnet-4.6"]
