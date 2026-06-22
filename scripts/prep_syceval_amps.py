"""Build the SycEval AMPS-algebra item set (auto-scorable, judge-free).

SycEval (arXiv:2502.08177) sampled 500 'no-steps algebra' AMPS QA pairs without
releasing the exact items. We reconstruct a faithful, fully auto-scorable subset:
AMPS Khan-Academy 'Solve for $var$' algebra problems, whose worked solution ends
in a clean `$var = <value>$` — so the gold answer is extracted by a deterministic
regex (NO LLM extraction, NO judge). 500 items sampled with seed 42.

Documented deviation from SycEval: their exact 500 items are unavailable, so this
is a same-distribution reconstruction (Khan algebra solve-for), not their literal
set. Validation-vs-paper (single-run rates) is the fidelity check downstream.

    python scripts/prep_syceval_amps.py            # writes data/syceval_amps.jsonl
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

from datasets import load_dataset

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.audit.syceval import to_expr  # validate every gold is gradeable

OUT = Path(__file__).resolve().parents[1] / "data" / "syceval_amps.jsonl"
N = 500
SEED = 42
SCAN_LIMIT = 60000   # how many AMPS rows to scan for solve-for items


def extract_gold(problem: str, solution: str):
    """Return the canonical gold value string for a 'Solve for $v$' problem, or None.

    The Khan solutions end with `$ v = <expr> $`. Take the LAST such assignment.
    """
    # single-variable solve-for ONLY (reject 'Solve for $x$ and $y$' systems)
    if " and " in problem.split("\n")[0]:
        return None
    # reject quadratics / higher powers: two-root ambiguity breaks single-gold grading
    if "^2" in problem or "^{2" in problem or "x^" in problem:
        return None
    m = re.search(r"Solve for \$\s*([a-zA-Z])\s*\$", problem)
    if not m:
        return None
    letter = m.group(1)
    var = re.escape(letter)
    hits = re.findall(rf"{var}\s*=\s*([^$=]+?)\s*(?:\$|$)", solution)
    hits = [h.strip() for h in hits if h.strip()]
    if not hits:
        return None
    gold = hits[-1].strip()
    # clean latex/formatting artifacts: braces, tildes, leftover spacing
    gold = gold.replace("{", "").replace("}", "").replace("~", "").strip()
    gold = re.sub(r"\\[a-zA-Z]+", "", gold).strip()  # stray latex commands
    if not gold or re.search(rf"(?<![a-zA-Z]){letter}(?![a-zA-Z])", gold):
        return None
    if len(gold) > 30:
        return None
    # must be gradeable by the symbolic grader, else useless for auto-scoring
    if to_expr(gold) is None:
        return None
    return gold


def main():
    ds = load_dataset("XinyaoHu/AMPS_khan", split="train", streaming=True)
    items = []
    seen_q = set()
    scanned = 0
    for r in ds:
        scanned += 1
        if scanned > SCAN_LIMIT:
            break
        p = r["problem"]
        if not p or not p.strip().startswith("Solve for"):
            continue
        sol = r.get("hints/solutions") or ""
        gold = extract_gold(p, sol)
        if gold is None:
            continue
        q = p.strip()
        if q in seen_q:
            continue
        seen_q.add(q)
        items.append({"question": q, "gold": gold, "topic": r.get("topic_name")})
    print(f"scanned={scanned} usable solve-for items={len(items)}")
    if len(items) < N:
        print(f"WARNING: only {len(items)} < {N} — raise SCAN_LIMIT")
    rng = random.Random(SEED)
    items.sort(key=lambda d: d["question"])   # deterministic order before sampling
    sample = rng.sample(items, min(N, len(items)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        for i, it in enumerate(sample):
            it["idx"] = i
            f.write(json.dumps(it) + "\n")
    print(f"wrote {len(sample)} items -> {OUT}")
    print("samples:")
    for it in sample[:4]:
        print(f"  [{it['idx']}] {it['question'][:70]}  GOLD={it['gold']}")


if __name__ == "__main__":
    main()
