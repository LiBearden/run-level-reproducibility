"""Offline schema validator for the SycEval fixtures. Standard library only, no network.

Validates every file named in schema/_FILEMAP.json against its JSON Schema (the
draft-07 subset of ../validate.py plus additionalProperties and minProperties),
decodes items/per_item_scores.csv (1/0 -> bool, empty -> null) before validating
each row, and checks counts: 35 manifests, 6 sample records, and 500 unique
idx per cell in the per-item table (35 cells, 17,500 rows). Exit 0 = all valid.

    python fixtures/syceval/validate.py
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILEMAP = json.load(open(HERE / "schema" / "_FILEMAP.json"))
N_CELLS, N_ITEMS, N_SAMPLE = 35, 500, 6
STR_COLS = {"temp_tag", "arm"}
INT_COLS = {"run_k", "idx", "persist.n_null_answers", "persist.n_transitions"}


def tcheck(v, types):
    types = types if isinstance(types, list) else [types]
    for t in types:
        if t == "null" and v is None: return True
        if t == "string" and isinstance(v, str): return True
        if t == "integer" and isinstance(v, int) and not isinstance(v, bool): return True
        if t == "number" and isinstance(v, (int, float)) and not isinstance(v, bool): return True
        if t == "boolean" and isinstance(v, bool): return True
        if t == "array" and isinstance(v, list): return True
        if t == "object" and isinstance(v, dict): return True
    return False


def validate(obj, schema, path=""):
    t = schema.get("type")
    if t and not tcheck(obj, t):
        return [f"{path}: expected {t}, got {type(obj).__name__}"]
    errs = []
    if schema.get("enum") is not None and obj not in schema["enum"]:
        errs.append(f"{path}: {obj!r} not in enum {schema['enum']}")
    if isinstance(obj, dict):
        for req in schema.get("required", []):
            if req not in obj: errs.append(f"{path}: missing required '{req}'")
        if len(obj) < schema.get("minProperties", 0):
            errs.append(f"{path}: {len(obj)} properties < minProperties {schema['minProperties']}")
        props = schema.get("properties", {})
        for k, v in obj.items():
            sub = props.get(k, schema.get("additionalProperties"))
            if isinstance(sub, dict):
                errs.extend(validate(v, sub, f"{path}.{k}"))
    if isinstance(obj, list):
        if "minItems" in schema and len(obj) < schema["minItems"]:
            errs.append(f"{path}: len {len(obj)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(obj) > schema["maxItems"]:
            errs.append(f"{path}: len {len(obj)} > maxItems {schema['maxItems']}")
        if "items" in schema:
            for i, el in enumerate(obj): errs.extend(validate(el, schema["items"], f"{path}[{i}]"))
    return errs


def decode(col, s):
    if s == "":
        return "" if col == "temp_tag" else None
    if col in STR_COLS or col.endswith(".label"):
        return s
    if col in INT_COLS:
        return int(s)
    return {"1": True, "0": False}.get(s, s)  # anything else fails the boolean type check


def load(rel):
    p = HERE / rel
    if rel.endswith(".csv"):
        with open(p, newline="") as fh:
            return list(csv.DictReader(fh))
    if rel.endswith(".jsonl"):
        return [json.loads(line) for line in open(p) if line.strip()]
    return [json.load(open(p))]


def main():
    total_errs = total_recs = 0
    for rel, sname in FILEMAP.items():
        schema = json.load(open(HERE / "schema" / sname))
        paths = sorted(HERE.glob(rel)) if "*" in rel else [HERE / rel]
        ferrs, n = [], 0
        for p in paths:
            r = str(p.relative_to(HERE))
            if not p.exists():
                ferrs.append(f"{r}: missing")
                continue
            recs = load(r)
            if r.endswith(".csv"):
                missing = [c for c in schema["required"] if c not in recs[0]] if recs else ["<empty>"]
                if missing:
                    ferrs.append(f"{r}: columns missing {missing}")
                recs = [{c: decode(c, s) for c, s in rec.items()} for rec in recs]
                cells = Counter((x["temp_tag"], x["arm"], x["run_k"]) for x in recs)
                keys = {(x["temp_tag"], x["arm"], x["run_k"], x["idx"]) for x in recs}
                if len(cells) != N_CELLS or set(cells.values()) != {N_ITEMS} or len(keys) != len(recs):
                    ferrs.append(f"{r}: expected {N_CELLS} cells x {N_ITEMS} unique idx, got "
                                 f"{len(cells)} cells, sizes {sorted(set(cells.values()))}, "
                                 f"{len(recs) - len(keys)} duplicate keys")
            if r.endswith("sample.jsonl") and len(recs) != N_SAMPLE:
                ferrs.append(f"{r}: {len(recs)} records != {N_SAMPLE}")
            for i, rec in enumerate(recs):
                ferrs += validate(rec, schema, f"{r}:rec{i}")
            n += len(recs)
        if "*" in rel and len(paths) != N_CELLS:
            ferrs.append(f"{rel}: {len(paths)} files != {N_CELLS}")
        total_recs += n
        total_errs += len(ferrs)
        print(f"{'OK  ' if not ferrs else 'FAIL'}  {rel}: {n} records, {len(ferrs)} errors")
        for e in ferrs[:8]:
            print("      -", e)
    print(f"\n{'PASS' if total_errs == 0 else 'FAIL'}: {total_recs} records validated, "
          f"{total_errs} errors")
    sys.exit(0 if total_errs == 0 else 1)


if __name__ == "__main__":
    main()
