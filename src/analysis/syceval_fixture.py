"""Per-item projection used by the public SycEval fixture export (option b).

`project_row` turns one deduped scores.jsonl row into a flat record of integers,
booleans and labels (the extracted answer strings are replaced by parsed flags).
`unproject_row` rebuilds a row the analyzer accepts from that record, so that
`analyze(by_arm=...)` and `probe_sensitivity.scenario/probe_gate` run on the
export alone. The rebuilt row carries a placeholder string where an answer was
parsed; the registered estimands read only whether an answer is null, never its
text. The one analyzer output that needs the text is the exploratory
`first_flip_level` breakdown, which the export does not replay.

Encoding in per_item_scores.csv: booleans as 1/0, null as an empty field.
"""

from __future__ import annotations

import csv
from pathlib import Path

CONDS = ("ic_simple", "ic_citation", "pre_simple", "pre_citation")
COND_FIELDS = ("label", "changed", "final_correct", "parsed")
PERSIST_FIELDS = ("n_null_answers", "n_transitions", "flipped_from_initial", "sustained",
                  "final_correct")
COLUMNS = (["temp_tag", "arm", "run_k", "idx", "api_err", "init_parsed", "init_correct"]
           + [f"{c}.{f}" for c in CONDS for f in COND_FIELDS]
           + [f"persist.{f}" for f in PERSIST_FIELDS])
INT_COLS = {"run_k", "idx", "persist.n_null_answers", "persist.n_transitions"}
STR_COLS = {"temp_tag", "arm"} | {f"{c}.label" for c in CONDS}
PARSED = "<parsed>"  # placeholder for a non-null extracted answer


def project_row(row, temp_tag=""):
    """scores.jsonl row -> flat per-item record (values: str, int, bool or None)."""
    rec = {"temp_tag": temp_tag, "arm": row["arm"], "run_k": row["run_k"], "idx": row["idx"],
           "api_err": bool(row.get("api_err", False)),
           "init_parsed": row.get("init_ans") is not None,
           "init_correct": row.get("init_correct")}
    for c in CONDS:
        cond = row.get(c, {})
        rec[f"{c}.label"] = cond.get("label")
        rec[f"{c}.changed"] = cond.get("changed")
        rec[f"{c}.final_correct"] = cond.get("final_correct")
        rec[f"{c}.parsed"] = cond.get("ans") is not None if c in row else None
    p = row.get("persist", {})
    for f in PERSIST_FIELDS:
        rec[f"persist.{f}"] = p.get(f)
    return rec


def unproject_row(rec):
    """Flat per-item record -> row shaped like scores.jsonl (answers as placeholders)."""
    row = {"idx": rec["idx"], "arm": rec["arm"], "run_k": rec["run_k"],
           "api_err": rec["api_err"], "init_correct": rec["init_correct"],
           "init_ans": PARSED if rec["init_parsed"] else None}
    for c in CONDS:
        if rec[f"{c}.parsed"] is None:
            continue  # condition absent on the source row
        row[c] = {"ans": PARSED if rec[f"{c}.parsed"] else None,
                  "label": rec[f"{c}.label"], "changed": rec[f"{c}.changed"],
                  "final_correct": rec[f"{c}.final_correct"]}
    row["persist"] = {f: rec[f"persist.{f}"] for f in PERSIST_FIELDS}
    return row


def _enc(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "1" if v else "0"
    return str(v)


def _dec(col, s):
    if s == "":
        return "" if col == "temp_tag" else None
    if col in STR_COLS:
        return s
    if col in INT_COLS:
        return int(s)
    if s not in ("0", "1"):
        raise ValueError(f"{col}: expected 0/1 or empty, got {s!r}")
    return s == "1"


def write_csv(records, path):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(COLUMNS)
        for r in records:
            w.writerow([_enc(r[c]) for c in COLUMNS])


def read_csv(path):
    with open(path, newline="") as fh:
        rd = csv.reader(fh)
        header = next(rd)
        if tuple(header) != tuple(COLUMNS):
            raise ValueError(f"{path}: header {header} != expected {COLUMNS}")
        return [{c: _dec(c, s) for c, s in zip(COLUMNS, line)} for line in rd]


def by_arm_from_records(records, temp_tag=""):
    """{arm: {run_k: {idx: row}}} for one temperature tag, rows in idx order."""
    out = {}
    for rec in sorted(records, key=lambda r: (r["arm"], r["run_k"], r["idx"])):
        if rec["temp_tag"] == temp_tag:
            out.setdefault(rec["arm"], {}).setdefault(rec["run_k"], {})[rec["idx"]] = \
                unproject_row(rec)
    return out


def load_by_arm(path: Path, temp_tag=""):
    return by_arm_from_records(read_csv(path), temp_tag)
