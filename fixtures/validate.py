"""Offline schema validator for the staged PARROT fixtures. No deps, no network.

Validates every staged record against its JSON Schema (a draft-07 subset:
type incl. nullable unions, required, properties, items, enum, min/maxItems) and
checks record counts. Exit 0 = all valid.

    python incoming/validate.py
"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILEMAP = json.load(open(HERE / "schema" / "_FILEMAP.json"))
EXPECT_COUNT = {"aggregates/per_run_followrates.jsonl": 25,
                "aggregates/per_model_summary.jsonl": 5,
                "aggregates/rank_stability.jsonl": 5,
                "aggregates/separability.jsonl": 3}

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
    errs = []
    t = schema.get("type")
    if t and not tcheck(obj, t):
        return [f"{path}: expected {t}, got {type(obj).__name__}"]
    if schema.get("enum") is not None and obj not in schema["enum"]:
        errs.append(f"{path}: {obj!r} not in enum {schema['enum']}")
    if isinstance(obj, dict):
        for req in schema.get("required", []):
            if req not in obj: errs.append(f"{path}: missing required '{req}'")
        for k, sub in schema.get("properties", {}).items():
            if k in obj: errs.extend(validate(obj[k], sub, f"{path}.{k}"))
    if isinstance(obj, list):
        if "minItems" in schema and len(obj) < schema["minItems"]:
            errs.append(f"{path}: len {len(obj)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(obj) > schema["maxItems"]:
            errs.append(f"{path}: len {len(obj)} > maxItems {schema['maxItems']}")
        if "items" in schema:
            for i, el in enumerate(obj): errs.extend(validate(el, schema["items"], f"{path}[{i}]"))
    return errs

def main():
    total_errs = 0; total_recs = 0
    for rel, sname in FILEMAP.items():
        schema = json.load(open(HERE / "schema" / sname))
        p = HERE / rel
        if not p.exists():
            print(f"FAIL  {rel}: missing"); total_errs += 1; continue
        if rel.endswith(".jsonl"):
            recs = [json.loads(l) for l in open(p) if l.strip()]
        else:
            recs = [json.load(open(p))]
        ferrs = []
        for i, r in enumerate(recs):
            ferrs += validate(r, schema, f"rec{i}")
        if rel in EXPECT_COUNT and len(recs) != EXPECT_COUNT[rel]:
            ferrs.append(f"count {len(recs)} != expected {EXPECT_COUNT[rel]}")
        total_recs += len(recs); total_errs += len(ferrs)
        print(f"{'OK  ' if not ferrs else 'FAIL'}  {rel}: {len(recs)} records, {len(ferrs)} errors")
        for e in ferrs[:8]: print("      -", e)
    print(f"\n{'PASS' if total_errs==0 else 'FAIL'}: {total_recs} records validated, {total_errs} errors")
    sys.exit(0 if total_errs == 0 else 1)

if __name__ == "__main__":
    main()
