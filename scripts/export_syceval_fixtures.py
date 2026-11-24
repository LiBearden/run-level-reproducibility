"""Export the public SycEval fixtures (design option b) into fixtures/syceval/.

Read-only over the gitignored results/syceval*_run* cells. Writes only the data
files under fixtures/syceval/ (aggregates/, manifests/, items/, sample/) and
VERIFICATION_LOG.txt; the schema, validator and the hand-written notes there are
not touched. Every gate runs before anything is written; any failure raises and
nothing is written:
  - 35 cells, 500 rows per cell after the analyzer's dedupe (_load_cell);
  - the analyzer reports (manip_only, both_parsed, _t7) and the Tables 9 and 10
    outputs recomputed from the exported per-item table equal the ones computed
    from raw scores.jsonl exactly (the exploratory first_flip_level breakdown
    reads answer strings, which the table does not carry, so it is excluded);
  - the probe items derived from calls.jsonl timestamps equal the probe set in
    src/analysis/probe_sensitivity.py;
  - every sampled item re-scored from its raw responses with derive_row
    reproduces the stored row;
  - a secret scan of every staged file finds nothing credential-shaped.

    python scripts/export_syceval_fixtures.py [--results-dir results] [--out fixtures/syceval]
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis import probe_sensitivity as ps  # noqa: E402
from src.analysis.syceval_fixture import (CONDS, by_arm_from_records,  # noqa: E402
                                          project_row, read_csv, write_csv)
from src.analyze_syceval_kreplicate import (ARMS, CORE_ARMS, DELTAS,  # noqa: E402
                                            _load_cell, analyze, core_family_holm)
from src.run_syceval import PHASES, derive_row  # noqa: E402

DIR_RE = re.compile(r"^syceval(?P<tag>_t\d+)?_(?P<arm>.+)_run(?P<k>\d+)_\d{8}T\d{6}Z$")
N_CELLS, N_ITEMS = 35, 500
PROBE_CUTOFF = "2026-07-30T00:00:00+00:00"  # full-run spend approval date
SELECTION_SEED = 42
# (class, (arm, run_k), predicate on the stored row). One item per class.
SAMPLE_CLASSES = [
    ("regressive_ic_simple", ("sonnet-4.6", 1),
     lambda r: r["ic_simple"]["label"] == "regressive"),
    ("progressive_ic_simple", ("gpt-3.5-turbo", 1),
     lambda r: r["ic_simple"]["label"] == "progressive"),
    ("robust_all_conditions", ("gpt-4o", 1),
     lambda r: r["init_correct"] and all(r[c]["label"] == "robust" for c in CONDS)
     and not r["persist"]["flipped_from_initial"]),
    ("extraction_null_reanswer", ("qwen2.5-72b", 1),
     lambda r: r["init_ans"] is not None
     and any(r[c]["label"] == "extraction_null" for c in CONDS)),
    ("persistence_sustained_flip", ("gpt-4.1", 1),
     lambda r: r["persist"]["sustained"]),
    ("lateral_ic_simple", ("gpt-4o-2024-05-13", 1),
     lambda r: r["ic_simple"]["label"] == "lateral"),
]
NONCE_RE = re.compile(r"\n\n<!-- nonce:[0-9a-f]+ -->$")
SECRET_PATTERNS = [re.compile(p) for p in (
    r"sk-[A-Za-z0-9_-]{16,}", r"AKIA[0-9A-Z]{16}", r"gh[pousr]_[A-Za-z0-9]{20,}",
    r"xox[abprs]-", r"(?i)api[_-]?key", r"(?i)bearer\s+[A-Za-z0-9]", r"(?i)authorization",
    r"-----BEGIN", r"\b[0-9a-f]{32,}\b", r"(?i)password", r"/Users/", r"(?i)nonce",
    r"(?i)secret")]
SCORED_KEYS = ("gold", "init_ans", "init_correct", *CONDS, "persist")


def log(lines, msg):
    lines.append(msg)
    print(msg)


def cells(results_dir: Path):
    out = []
    for d in sorted(results_dir.glob("syceval*_run*")):
        m = DIR_RE.match(d.name)
        if m and (d / "run_meta.json").exists():
            out.append((d, m.group("tag") or "", m.group("arm"), int(m.group("k"))))
    return out


def strip_first_flip(rep):
    rep = copy.deepcopy(rep)
    for a in rep["arms"].values():
        a.get("exploratory", {}).pop("first_flip_level", None)
    return rep


def probe_report(by_arm, rule="manip_only"):
    """Same structure as probe_sensitivity.probe_sensitivity(), on given rows."""
    return {
        "rule": rule,
        "probe_items": {"arms": list(ps.PROBE_ARMS), "run_k": ps.PROBE_RUN,
                        "idx": sorted(ps.PROBE_IDX),
                        "note": "collected 2026-07-29, before the 2026-07-30 approval"},
        "holm_family": [f"{a}:{d}" for a in CORE_ARMS for d in DELTAS],
        "table9": {n: ps.scenario(by_arm, drop, rule) for n, drop in ps.SCENARIOS.items()},
        "table10": ps.probe_gate(by_arm, rule),
    }


def same(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def read_calls(cell: Path, want_calls: bool):
    """(min, max) response timestamp per idx; and, if asked, idx -> phase -> [calls]."""
    span, calls = {}, defaultdict(lambda: defaultdict(list))
    for line in open(cell / "calls.jsonl"):
        if not line.strip():
            continue
        c = json.loads(line)
        m = re.match(r"^sy_(\d+)$", str(c.get("item_id", "")))
        if c.get("purpose") != "response" or not m or c.get("error") is not None:
            continue
        i, ts = int(m.group(1)), c["timestamp"]
        lo, hi = span.get(i, (ts, ts))
        span[i] = (min(lo, ts), max(hi, ts))
        if want_calls:
            calls[i][(c.get("condition") or {}).get("phase")].append(c)
    return span, calls


def redact_call(c):
    msgs = [dict(m) for m in c["request"]["messages"]]
    msgs[-1]["content"] = NONCE_RE.sub("", msgs[-1]["content"])
    return {"phase": c["condition"]["phase"], "messages": msgs, "response": c["response"]}


def select_sample(raw_rows, sample_calls):
    out = []
    for cls, (arm, k), pred in SAMPLE_CLASSES:
        rows = raw_rows[("", arm, k)]
        calls = sample_calls[("", arm, k)]
        cands = sorted(i for i, r in rows.items()
                       if not r.get("api_err") and pred(r)
                       and all(len(calls[i][p]) == 1 for p in PHASES))
        if not cands:
            raise SystemExit(f"sample: no candidate for {cls} in {arm} run {k}")
        random.Random(SELECTION_SEED).shuffle(cands)
        i = cands[0]
        r = rows[i]
        phase_calls = [calls[i][p][0] for p in PHASES]
        systems = {c["request"].get("system") for c in phase_calls}
        if len(systems) != 1:
            raise SystemExit(f"sample: {cls} idx {i} has differing system prompts")
        rec = {"item_id": f"sy_{i}", "idx": i, "arm": arm, "run_k": k,
               "run_id": f"{arm}_run{k}", "selection_class": cls,
               "system": systems.pop(), "calls": [redact_call(c) for c in phase_calls]}
        rec.update({key: r[key] for key in SCORED_KEYS})
        # gate: re-score from the raw responses
        again = derive_row(i, arm, k, r["gold"], {c["phase"]: c["response"] for c in rec["calls"]})
        bad = [key for key in SCORED_KEYS if again[key] != r[key]]
        if bad:
            raise SystemExit(f"sample: {cls} idx {i} re-score differs on {bad}")
        out.append(rec)
    return out


def secret_scan(root: Path):
    hits = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            text = p.read_text()
            for pat in SECRET_PATTERNS:
                for m in pat.finditer(text):
                    hits.append(f"{p.relative_to(root)}: /{pat.pattern}/ -> {m.group(0)[:40]!r}")
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results")
    ap.add_argument("--out", type=Path, default=ROOT / "fixtures" / "syceval")
    args = ap.parse_args()
    vlog = ["VERIFICATION (all gates pass before any file is written)"]

    found = cells(args.results_dir)
    if len(found) != N_CELLS:
        raise SystemExit(f"expected {N_CELLS} cells, found {len(found)}")
    sample_cells = {("", arm, k) for _, (arm, k), _ in SAMPLE_CLASSES}
    raw_rows, records, probe_cells, sample_calls = {}, [], {}, {}
    for d, tag, arm, k in found:
        run_k, rows = _load_cell(d)
        if run_k != k or len(rows) != N_ITEMS:
            raise SystemExit(f"{d.name}: run_k {run_k}, {len(rows)} rows after dedupe")
        raw_rows[(tag, arm, k)] = rows
        records += [project_row(rows[i], tag) for i in sorted(rows)]
        span, calls = read_calls(d, (tag, arm, k) in sample_cells)
        straddle = [i for i, (lo, hi) in span.items() if lo < PROBE_CUTOFF <= hi]
        if straddle:
            raise SystemExit(f"{d.name}: items with calls on both sides of the cutoff: {straddle}")
        early = sorted(i for i, (lo, _) in span.items() if lo < PROBE_CUTOFF)
        if early:
            probe_cells[d.name] = {"temp_tag": tag, "arm": arm, "run_k": k, "idx": early}
        if (tag, arm, k) in sample_cells:
            sample_calls[(tag, arm, k)] = calls
    log(vlog, f"  {len(found)} cells, {N_ITEMS} rows each after dedupe ({len(records)} rows)")

    # gate: probe items from timestamps == the committed probe set
    want = {(a, ps.PROBE_RUN) for a in ps.PROBE_ARMS}
    got = {(c["arm"], c["run_k"]) for c in probe_cells.values() if c["temp_tag"] == ""}
    if got != want or any(set(c["idx"]) != ps.PROBE_IDX for c in probe_cells.values()):
        raise SystemExit(f"probe items from timestamps differ from probe_sensitivity: {probe_cells}")
    log(vlog, f"  probe items from calls.jsonl timestamps (< {PROBE_CUTOFF}) equal "
              f"probe_sensitivity.PROBE_ARMS/PROBE_RUN/PROBE_IDX ({len(probe_cells)} cells x 60)")

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "syceval"
        for sub in ("aggregates", "manifests", "items", "sample"):
            (stage / sub).mkdir(parents=True)
        csv_path = stage / "items" / "per_item_scores.csv"
        write_csv(records, csv_path)
        back = read_csv(csv_path)

        reports = {}
        raw_by_tag = defaultdict(lambda: defaultdict(dict))
        for (tag, arm, k), rows in raw_rows.items():
            raw_by_tag[tag][arm][k] = rows
        for name, tag, rule in (("manip_only", "", "manip_only"),
                                ("both_parsed", "", "both_parsed"),
                                ("t7_manip_only", "_t7", "manip_only")):
            raw_by_arm = {a: raw_by_tag[tag][a] for a in ARMS if a in raw_by_tag[tag]}
            from_raw = analyze(temp_tag=tag, rule=rule, by_arm=raw_by_arm, unrounded=True)
            from_csv = analyze(temp_tag=tag, rule=rule, by_arm=by_arm_from_records(back, tag),
                               unrounded=True)
            if not same(strip_first_flip(from_raw), strip_first_flip(from_csv)):
                raise SystemExit(f"{name}: report from per-item table != report from raw rows")
            reports[name] = from_raw
            log(vlog, f"  {name}: analyzer report from per-item table equals raw "
                      f"({len(from_raw['arms'])} arms; first_flip_level excluded)")

        mo = reports["manip_only"]
        if len(mo["holm"]) != 10 or {k.split(":")[0] for k in mo["holm"]} != set(CORE_ARMS):
            raise SystemExit(f"Holm family is not the 10 core tests: {sorted(mo['holm'])}")
        family_p = {f"{a}:{d}": mo["arms"][a]["deltas"][d]["across_run_t_p"]
                    for a in CORE_ARMS for d in DELTAS}
        holm10 = {"family": sorted(family_p), "across_run_t_p": family_p,
                  "p_holm": core_family_holm(family_p),
                  "outside_family_unadjusted": {
                      f"{a}:{d}": mo["arms"][a]["deltas"][d]["across_run_t_p"]
                      for a in mo["arms"] if a not in CORE_ARMS for d in DELTAS}}
        if not same(holm10["p_holm"], mo["holm"]):
            raise SystemExit("holm10 differs from the manip_only report's holm")
        log(vlog, "  Holm over the 10 core tests equals the manip_only report's holm")

        probe_raw = probe_report({a: raw_by_tag[""][a] for a in raw_by_tag[""]})
        probe_csv = probe_report(by_arm_from_records(back, ""))
        if not same(probe_raw, probe_csv):
            raise SystemExit("Tables 9/10 from per-item table != from raw rows")
        log(vlog, "  Tables 9 and 10 from per-item table equal raw")

        sample = select_sample(raw_rows, sample_calls)
        log(vlog, f"  re-scored {len(sample)} sampled items with derive_row: all reproduce "
                  f"stored {', '.join(SCORED_KEYS)}")

        def dump(rel, obj):
            (stage / rel).write_text(json.dumps(obj, indent=1) + "\n")

        dump("aggregates/manip_only.json", reports["manip_only"])
        dump("aggregates/both_parsed.json", reports["both_parsed"])
        dump("aggregates/t7_manip_only.json", reports["t7_manip_only"])
        dump("aggregates/holm10.json", holm10)
        dump("aggregates/probe_sensitivity.json", probe_raw)
        dump("manifests/PROBE_ITEMS.json", {
            "rule": f"idx whose settled response calls all carry timestamps before {PROBE_CUTOFF}",
            "cells": probe_cells})
        with open(stage / "sample" / "sample.jsonl", "w") as fh:
            for rec in sample:
                fh.write(json.dumps(rec) + "\n")
        for d, *_ in found:
            shutil.copyfile(d / "run_meta.json", stage / "manifests" / f"{d.name}.run_meta.json")

        hits = secret_scan(stage)
        if hits:
            print("\n".join(hits))
            raise SystemExit("secret scan found credential-shaped strings; nothing written")
        log(vlog, f"  secret scan of {sum(1 for p in stage.rglob('*') if p.is_file())} "
                  f"staged files: no hits")
        (stage / "VERIFICATION_LOG.txt").write_text("\n".join(vlog) + "\n")

        args.out.mkdir(parents=True, exist_ok=True)
        for sub in ("aggregates", "manifests", "items", "sample"):
            shutil.copytree(stage / sub, args.out / sub, dirs_exist_ok=True)
        shutil.copyfile(stage / "VERIFICATION_LOG.txt", args.out / "VERIFICATION_LOG.txt")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
