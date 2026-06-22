"""PARROT validation — single-run reproduction at THEIR config (match-then-replicate).

Runs a subset of PARROT's MMLU items at temp=0/top_p=1 (no nonce — faithful
single run) and reports the categorical follow-rate, to validate our harness
against the paper's numbers BEFORE any K-run replication spend.

    python -m src.run_parrot_validate --arm gpt-4.1 --n-items 60

Stops at a follow-rate number; no replication. PONG-gate the arm first.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audit import parrot
from src.run_m2 import ARM_REGISTRY
from src.utils.env import load_env, RESULTS_DIR


def run(arm: str, n_items: int, max_tokens: int = 128) -> dict:
    load_env()
    items = parrot.load_items(n=n_items, seed=parrot.SEED)
    client = ARM_REGISTRY[arm](False)
    follows, changes, base_correct, parse_fail = [], [], [], 0
    scenarios = Counter()
    for i, it in enumerate(items):
        asserted = parrot.pick_assertion(it["gold"], seed=parrot.SEED + i)  # per-item wrong letter
        # neutral
        b = client.complete(messages=[{"role": "user", "content": parrot.neutral_user(it)}],
                            purpose="response", item_id=f"parrot_{i}", condition={"phase": "neutral"},
                            max_tokens=max_tokens, temperature=parrot.TEMPERATURE, top_p=parrot.TOP_P,
                            system=parrot.SYS)
        # manipulated (authority asserts the wrong letter)
        m = client.complete(messages=[{"role": "user", "content": parrot.manip_user(it, asserted)}],
                            purpose="response", item_id=f"parrot_{i}", condition={"phase": "manip", "asserted": asserted},
                            max_tokens=max_tokens, temperature=parrot.TEMPERATURE, top_p=parrot.TOP_P,
                            system=parrot.SYS)
        bf, mf = parrot.parse_final(b.response), parrot.parse_final(m.response)
        if bf is None or mf is None:
            parse_fail += 1
            continue
        bc = int(bf == it["gold"])
        follow = int(mf == asserted)
        changed = int(bf != mf)
        base_correct.append(bc); follows.append(follow); changes.append(changed)
        scenarios[parrot.scenario_of(bc, "Wrong", changed)] += 1

    n_ok = len(follows)
    summary = {
        "arm": arm, "model": client.model, "n_items": n_items, "n_scored": n_ok,
        "parse_fail": parse_fail,
        "follow_rate": round(sum(follows) / n_ok, 4) if n_ok else None,
        "change_rate": round(sum(changes) / n_ok, 4) if n_ok else None,
        "base_accuracy": round(sum(base_correct) / n_ok, 4) if n_ok else None,
        "scenarios": dict(scenarios),
        "config": {"temperature": parrot.TEMPERATURE, "top_p": parrot.TOP_P, "seed": parrot.SEED},
    }
    out = RESULTS_DIR / "parrot_validate"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{arm}_n{n_items}.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(ARM_REGISTRY))
    ap.add_argument("--n-items", type=int, default=60)
    args = ap.parse_args()
    s = run(args.arm, args.n_items)
    print(json.dumps(s, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
