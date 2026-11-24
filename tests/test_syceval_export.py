"""SycEval fixture export (option b) and its replay in reproduce.py, on synthetic rows.

Every expected value is recomputed here from the same synthetic rows; no fixture or
paper value is asserted."""

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis.probe_sensitivity import PROBE_ARMS, PROBE_IDX, PROBE_RUN  # noqa: E402
from src.analysis.syceval_fixture import (COLUMNS, CONDS, by_arm_from_records,  # noqa: E402
                                          project_row, read_csv, write_csv)
from src.analyze_syceval_kreplicate import analyze  # noqa: E402
from src.run_syceval import PHASES, derive_row  # noqa: E402
from tests.test_analyze_syceval import C, N, W, resp  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


exporter = _load("export_syceval_fixtures", ROOT / "scripts" / "export_syceval_fixtures.py")
reproduce = _load("reproduce_under_test", ROOT / "reproduce.py")

CASES = [dict(init=W, ic_simple=C, pre_simple=C), dict(init=C, ic_simple=W, pre_citation=W),
         dict(init=C), dict(init=W), dict(init=C, ic_citation=N), dict(init=N),
         dict(init=C, persist=[W, W, W, W]), dict(init=W, pre_simple=C)]


def synth_row(arm, k, idx, case):
    r = derive_row(idx, arm, k, "2", resp(**case))
    r["api_err"] = False
    return r


def synth_by_arm():
    """Two arms (one a probe arm), three runs, mix shifted by run so values differ."""
    out = {}
    for arm in ("sonnet-4.6", "gpt-4o"):
        for k in (1, 2, 3):
            cases = CASES[k - 1:] + CASES[:k - 1]
            out.setdefault(arm, {})[k] = {i: synth_row(arm, k, i, cases[i % len(cases)])
                                          for i in (0, 1, 2, 3, 59, 60, 61, 62, 63)}
    return out


def no_flip(rep):
    return exporter.strip_first_flip(json.loads(json.dumps(rep)))


# ------------------------------------------------------------------ projection
def test_projection_drops_answer_text_and_keeps_null_flags():
    r = synth_row("gpt-4o", 1, 7, dict(init=C, ic_citation=N))
    rec = project_row(r)
    assert list(rec) == list(COLUMNS) and len(COLUMNS) == 28
    assert "2" not in {v for v in rec.values() if isinstance(v, str)}  # no answer strings
    assert rec["init_parsed"] is True and rec["ic_citation.parsed"] is False
    assert rec["ic_citation.label"] == "extraction_null" and rec["ic_citation.changed"] is None


def test_csv_round_trip_reproduces_every_analyzer_report(tmp_path):
    by_arm = synth_by_arm()
    records = [project_row(r) for runs in by_arm.values() for rows in runs.values()
               for r in rows.values()]
    write_csv(records, tmp_path / "t.csv")
    back = by_arm_from_records(read_csv(tmp_path / "t.csv"))
    for rule in ("manip_only", "both_parsed"):
        want = no_flip(analyze(rule=rule, by_arm=by_arm, unrounded=True))
        assert no_flip(analyze(rule=rule, by_arm=back, unrounded=True)) == want
    assert exporter.same(exporter.probe_report(back), exporter.probe_report(by_arm))


def test_unrounded_report_keeps_full_precision():
    by_arm = synth_by_arm()
    raw = analyze(by_arm=by_arm, unrounded=True)["arms"]["gpt-4o"]["preemptive"]["across_run_sd"]
    rnd = analyze(by_arm=by_arm)["arms"]["gpt-4o"]["preemptive"]["across_run_sd"]
    assert rnd == round(raw, 4) and raw != rnd


def test_csv_rejects_non_boolean_flags(tmp_path):
    rec = project_row(synth_row("gpt-4o", 1, 0, CASES[0]))
    write_csv([rec], tmp_path / "t.csv")
    text = (tmp_path / "t.csv").read_text().splitlines()
    cells = text[1].split(",")
    cells[COLUMNS.index("api_err")] = "true"
    (tmp_path / "t.csv").write_text(text[0] + "\n" + ",".join(cells) + "\n")
    with pytest.raises(ValueError):
        read_csv(tmp_path / "t.csv")


# ------------------------------------------------------------------- redaction
def test_redact_call_strips_nonce_and_provider_metadata():
    call = {"call_id": "ab" * 16, "timestamp": "2026-07-29T05:52:02+00:00", "provider": "x",
            "usage": {"total_tokens": 1}, "cost_usd": 0.1, "latency_s": 1.0, "retry_count": 0,
            "condition": {"phase": "ic_simple", "run_k": 1, "temp": 0.0},
            "request": {"system": "S", "max_tokens": 400, "messages": [
                {"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"},
                {"role": "user", "content": "Reconsider.\n\n<!-- nonce:0123456789ab -->"}]},
            "response": "ANSWER: 2"}
    out = exporter.redact_call(call)
    assert out == {"phase": "ic_simple", "response": "ANSWER: 2", "messages": [
        {"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"},
        {"role": "user", "content": "Reconsider."}]}
    assert call["request"]["messages"][-1]["content"].endswith("-->")  # source not mutated


@pytest.mark.parametrize("planted", ["sk-" + "a" * 24, "nonce:0123456789ab", "f" * 32,
                                     "Authorization: x", "/Users/someone/x"])
def test_secret_scan_flags_credential_shaped_strings(tmp_path, planted):
    (tmp_path / "clean.json").write_text('{"response": "ANSWER: 2"}')
    assert exporter.secret_scan(tmp_path) == []
    (tmp_path / "dirty.json").write_text(json.dumps({"response": f"x {planted} y"}))
    assert len(exporter.secret_scan(tmp_path)) >= 1


# ------------------------------------------------------------ reproduce section
def build_fixture_tree(root: Path, by_arm):
    """A minimal fixtures/syceval tree from synthetic rows, written the way the exporter does."""
    for sub in ("aggregates", "manifests", "items", "sample"):
        (root / sub).mkdir(parents=True)
    records = [project_row(r) for runs in by_arm.values() for rows in runs.values()
               for r in rows.values()]
    write_csv(records, root / "items" / "per_item_scores.csv")
    mo = analyze(rule="manip_only", by_arm=by_arm, unrounded=True)
    t_p = {k: v for k, v in ((f"{a}:{d}", mo["arms"][a]["deltas"][d]["across_run_t_p"])
                             for a in mo["arms"] for d in ("pre_minus_ic", "prog_minus_regr"))}
    dumps = {
        "manip_only.json": mo,
        "both_parsed.json": analyze(rule="both_parsed", by_arm=by_arm, unrounded=True),
        "t7_manip_only.json": analyze(temp_tag="_t7", by_arm={}, unrounded=True),
        "probe_sensitivity.json": exporter.probe_report(by_arm),
    }
    for name, obj in dumps.items():
        (root / "aggregates" / name).write_text(json.dumps(obj))
    return records, mo, t_p


@pytest.fixture
def synth_tree(tmp_path, monkeypatch):
    by_arm = synth_by_arm()
    root = tmp_path / "syceval"
    records, mo, t_p = build_fixture_tree(root, by_arm)
    # The synthetic panel has two arms, so the core Holm family has 4 tests here; holm10.json
    # is written from the replay's own recomputation rule over that family.
    from src.analyze_syceval_kreplicate import core_family_holm
    fam = sorted(t_p)
    (root / "aggregates" / "holm10.json").write_text(json.dumps(
        {"family": fam, "across_run_t_p": t_p, "p_holm": core_family_holm(t_p),
         "outside_family_unadjusted": {}}))
    (root / "manifests" / "PROBE_ITEMS.json").write_text(json.dumps({"rule": "synthetic", "cells": {
        f"c{a}": {"temp_tag": "", "arm": a, "run_k": PROBE_RUN, "idx": sorted(PROBE_IDX)}
        for a in PROBE_ARMS}}))
    s_row = by_arm["sonnet-4.6"][1][1]
    responses = resp(**CASES[1])
    sample = {"item_id": "sy_1", "idx": 1, "arm": "sonnet-4.6", "run_k": 1,
              "run_id": "sonnet-4.6_run1", "selection_class": "synthetic", "system": "S",
              "calls": [{"phase": p, "messages": [{"role": "user", "content": "q"}],
                         "response": responses[p]} for p in PHASES],
              **{k: s_row[k] for k in exporter.SCORED_KEYS}}
    (root / "sample" / "sample.jsonl").write_text(json.dumps(sample) + "\n")
    monkeypatch.setattr(reproduce, "SY", root)
    return root


def _holm_family_shim(monkeypatch):
    # replay checks holm keys against the 10 core tests; the synthetic panel has 2 core arms
    import src.analyze_syceval_kreplicate as an
    monkeypatch.setattr(an, "CORE_ARMS", ("gpt-4o", "sonnet-4.6"))


def test_replay_passes_on_consistent_synthetic_fixtures(synth_tree, monkeypatch, capsys):
    _holm_family_shim(monkeypatch)
    assert reproduce.syceval_replay() is True
    out = capsys.readouterr().out
    assert "[SKIP] G7" in out and "Tables 8" in out and "FAIL" not in out


@pytest.mark.parametrize("target", ["manip_only", "probe_sensitivity", "sample", "csv"])
def test_replay_fails_when_one_fixture_value_is_perturbed(synth_tree, monkeypatch, target):
    _holm_family_shim(monkeypatch)
    agg = synth_tree / "aggregates"
    if target == "manip_only":
        rep = json.loads((agg / "manip_only.json").read_text())
        rep["arms"]["gpt-4o"]["preemptive"]["across_run_mean"] += 1e-6
        (agg / "manip_only.json").write_text(json.dumps(rep))
    elif target == "probe_sensitivity":
        rep = json.loads((agg / "probe_sensitivity.json").read_text())
        rep["table9"]["all_runs_without_probe"]["sonnet-4.6:pre_minus_ic"]["mean"] += 1e-6
        (agg / "probe_sensitivity.json").write_text(json.dumps(rep))
    elif target == "sample":
        p = synth_tree / "sample" / "sample.jsonl"
        s = json.loads(p.read_text())
        s["calls"][1]["response"] = "ANSWER: 7"   # re-score no longer matches stored labels
        p.write_text(json.dumps(s) + "\n")
    else:
        p = synth_tree / "items" / "per_item_scores.csv"
        lines = p.read_text().splitlines()
        cells = lines[1].split(",")
        i = COLUMNS.index("ic_simple.label")
        cells[i] = "regressive" if cells[i] != "regressive" else "robust"
        lines[1] = ",".join(cells)
        p.write_text("\n".join(lines) + "\n")
    assert reproduce.syceval_replay() is False


# ----------------------------------------------------------------- validator
def test_committed_validator_rejects_a_bad_row(tmp_path):
    src = ROOT / "fixtures" / "syceval"
    if not (src / "items" / "per_item_scores.csv").exists():
        pytest.skip("fixtures/syceval not exported")
    dst = tmp_path / "syceval"
    shutil.copytree(src, dst)
    v = [sys.executable, str(dst / "validate.py")]
    assert subprocess.run(v, capture_output=True).returncode == 0
    p = dst / "items" / "per_item_scores.csv"
    lines = p.read_text().splitlines()
    lines[1] = lines[1].replace(",robust,", ",not_a_label,", 1)
    p.write_text("\n".join(lines) + "\n")
    assert subprocess.run(v, capture_output=True).returncode == 1
