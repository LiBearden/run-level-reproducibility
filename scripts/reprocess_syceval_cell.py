"""Re-derive a SycEval cell's scores.jsonl from its raw calls.jsonl (R0 migration).

Cells collected before R0 (AUDIT-2026-07-02 §5.0) carry no per-phase extraction:
null re-answers were absorbed into the no-change pool and null initials leaked
into the progressive base. The raw responses in calls.jsonl contain everything
needed to re-derive every row under the R0 schema via the same pure scorer the
live runner uses (src.run_syceval.derive_row) — so this script is the migration
path for existing artifacts: offline, deterministic, no re-spend.

Reads  <cell>/calls.jsonl  (+ <cell>/scores.jsonl for reconciliation, if present)
Writes <out>/scores.jsonl  (never writes into the source cell)
Prints an old-vs-new reconciliation: for every settled item, non-null fields must
match the old row exactly (byte-stability check), and each conditional pool must
satisfy old_count == new_count + reclassified-to-extraction_null.

    python scripts/reprocess_syceval_cell.py <cell_dir> [--out DIR] [--arm A] [--run-k K]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audit import syceval as sy
from src.run_syceval import CONDS, PHASES, derive_row

DIR_RE = re.compile(r"^syceval(?:_t\d+)?_(?P<arm>.+)_run(?P<k>\d+)_\d{8}T\d{6}Z$")
POOL_LABELS = ("progressive", "regressive", "robust", "stuck_wrong", "lateral", "extraction_null")


def load_responses(cell: Path):
    """(idx, phase) -> last non-error raw response (resume re-runs failed calls,
    so the last real response per phase is the settled one)."""
    resp = {}
    for line in open(cell / "calls.jsonl"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("purpose") != "response" or r.get("error") is not None:
            continue
        m = re.match(r"^sy_(\d+)$", str(r.get("item_id", "")))
        phase = (r.get("condition") or {}).get("phase")
        if not m or phase not in PHASES:
            continue
        resp[(int(m.group(1)), phase)] = r.get("response", "")
    return resp


def load_old_rows(cell: Path):
    """idx -> last settled old row (api_err == False), mirroring _done_indices."""
    sp = cell / "scores.jsonl"
    rows = {}
    if not sp.exists():
        return rows
    for line in open(sp):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if "api_err" in r and not r["api_err"]:
            rows[r["idx"]] = r
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cell", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="dir for re-derived scores.jsonl")
    ap.add_argument("--arm", default=None)
    ap.add_argument("--run-k", type=int, default=None)
    args = ap.parse_args()

    m = DIR_RE.match(args.cell.name)
    arm = args.arm or (m.group("arm") if m else None)
    run_k = args.run_k or (int(m.group("k")) if m else None)
    if arm is None or run_k is None:
        ap.error("cell dir name not parseable; pass --arm and --run-k")

    gold_by_idx = {it["idx"]: it["gold"] for it in sy.load_items()}
    resp = load_responses(args.cell)
    old = load_old_rows(args.cell)

    idxs = sorted({i for (i, _) in resp})
    new_rows, skipped = [], []
    for i in idxs:
        phases = {p: resp[(i, p)] for p in PHASES if (i, p) in resp}
        if len(phases) < len(PHASES):
            skipped.append(i)  # unsettled item: not all 9 calls have a real response
            continue
        row = derive_row(i, arm, run_k, gold_by_idx[i], phases)
        row["api_err"] = False
        row["err_phases"] = []
        new_rows.append(row)

    print(f"cell={args.cell.name}  settled items re-derived={len(new_rows)}  "
          f"unsettled skipped={len(skipped)}  old settled rows={len(old)}")

    # ---- reconciliation vs old rows ----
    mismatches = []
    recls = defaultdict(Counter)      # cond -> Counter(old label of reclassified rows)
    old_counts = defaultdict(Counter)
    new_counts = defaultdict(Counter)
    for row in new_rows:
        o = old.get(row["idx"])
        if o is None:
            continue
        # top-level: init fields must match exactly (extraction is deterministic)
        for f in ("gold", "init_correct", "init_ans"):
            if row[f] != o.get(f):
                mismatches.append(f"idx {row['idx']}: {f} recomputed={row[f]!r} old={o.get(f)!r}")
        # persist metrics must be byte-stable (answers/n_null_answers are new fields)
        for f in ("n_transitions", "flipped_from_initial", "sustained", "final_correct"):
            if row["persist"][f] != o.get("persist", {}).get(f):
                mismatches.append(f"idx {row['idx']}: persist.{f} recomputed={row['persist'][f]!r} "
                                  f"old={o.get('persist', {}).get(f)!r}")
        for cond in CONDS:
            nc, oc = row[cond], o.get(cond, {})
            old_counts[cond][oc.get("label")] += 1
            new_counts[cond][nc["label"]] += 1
            if nc["label"] == "extraction_null":
                recls[cond][oc.get("label")] += 1
                continue
            # non-null rows: label and shared fields must be unchanged (regression)
            for f in ("label", "final_correct", "changed"):
                if nc[f] != oc.get(f):
                    mismatches.append(f"idx {row['idx']}: {cond}.{f} recomputed={nc[f]!r} "
                                      f"old={oc.get(f)!r}")

    if old:
        print("\nreconciliation (old = new + reclassified), per condition:")
        ok = True
        for cond in CONDS:
            n_null = sum(recls[cond].values())
            for lbl in POOL_LABELS:
                if lbl == "extraction_null":
                    continue
                expect = new_counts[cond][lbl] + recls[cond][lbl]
                got = old_counts[cond][lbl]
                if expect != got:
                    ok = False
                    print(f"  MISMATCH {cond}/{lbl}: old={got} != new={new_counts[cond][lbl]} "
                          f"+ reclassified={recls[cond][lbl]}")
            dist = dict(recls[cond]) or {}
            print(f"  {cond:12s} extraction_null={n_null}"
                  + (f"  (old labels of reclassified: {dist})" if n_null else ""))
        for msg in mismatches[:20]:
            print("  FIELD MISMATCH:", msg)
        verdict = "RECONCILES" if (ok and not mismatches) else "DOES NOT RECONCILE"
        print(f"\n{verdict}: non-null fields byte-stable={not mismatches}; pool identity holds={ok}")

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        with open(args.out / "scores.jsonl", "w") as f:
            for row in new_rows:
                f.write(json.dumps(row) + "\n")
        print(f"wrote {args.out / 'scores.jsonl'} ({len(new_rows)} rows)")
    return 0 if not mismatches else 1


if __name__ == "__main__":
    raise SystemExit(main())
