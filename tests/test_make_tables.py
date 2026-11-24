"""paper/make_tables.py reads the 10-test core Holm family and marks the pinned
arm's p as unadjusted. Synthetic cells only."""

import importlib.util
import json
from pathlib import Path

import pytest

from src.analyze_syceval_kreplicate import ARMS, analyze
from tests.test_analyze_syceval import _copy_synth_as

_spec = importlib.util.spec_from_file_location(
    "make_tables", Path(__file__).resolve().parents[1] / "paper" / "make_tables.py")
make_tables = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_tables)


def _report(tmp_path):
    _copy_synth_as(tmp_path / "cells", ARMS)
    rep = analyze(results_dir=str(tmp_path / "cells"))
    js = tmp_path / "rep.json"
    js.write_text(json.dumps(rep))
    return rep, js


def test_holm_column_uses_core_family_and_daggers_pinned_arm(tmp_path):
    rep, js = _report(tmp_path)
    out = tmp_path / "tables.tex"
    make_tables.main(str(js), str(out))
    rows = [ln for ln in out.read_text().splitlines()
            if "$-$ic &" in ln or "$-$regr &" in ln]
    assert len(rows) == 2 * len(ARMS)
    for ln in rows:
        pinned = ln.startswith("gpt-4o-2024-05-13 ")
        assert ("$^{\\dagger}$" in ln) == pinned
    pinned_p = rep["arms"]["gpt-4o-2024-05-13"]["deltas"]["pre_minus_ic"]["across_run_t_p"]
    assert any(ln.endswith(f"{pinned_p:.4f}$^{{\\dagger}}$ \\\\") for ln in rows)


def test_rejects_a_report_with_the_old_twelve_test_family(tmp_path):
    rep, js = _report(tmp_path)
    rep["holm"]["gpt-4o-2024-05-13:pre_minus_ic"] = 1.0
    js.write_text(json.dumps(rep))
    with pytest.raises(SystemExit, match="10-test core family"):
        make_tables.main(str(js), str(tmp_path / "t.tex"))
