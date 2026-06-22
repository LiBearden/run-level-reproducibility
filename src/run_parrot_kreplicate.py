"""PARROT K-run replication — wraps the validated adapter (src/audit/parrot.py).

Runs K independent full passes (all 1,302 items / 13 domains, per-domain n≈100,
matching PARROT) per arm at PARROT's config (temp 0, top_p 1), with a per-call
NONCE so each run is genuinely independent (defeats provider response caching;
across-run variance at temp 0 then reflects provider non-determinism — the
thing PARROT's single run never accounted for).

Each (arm, run-k) writes its own dir + run_meta.json → idempotent/resumable on a
persistent box (this won't finish unattended in the kill-prone dev env). The
analyzer reports per-domain across-run follow-rate CIs AND per-domain RANK
STABILITY (do PARROT's single-run domain rankings hold across runs?).

    python -m src.run_parrot_kreplicate --arms gpt-4o,gpt-4.1,gpt-3.5-turbo,sonnet-4.6,qwen2.5-72b --k 5 --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audit import parrot
from src.inference import JSONLLogger, CostTracker, BudgetExceeded
from src.inference.cost import lookup_pricing
from src.run_m2 import ARM_REGISTRY, ARM_FAMILY
from src.utils.env import load_env, new_run_dir, RESULTS_DIR

MAX_TOKENS = 128  # JSON {"final","explanation"} is short
# dry-run token assumptions (PARROT prompts are short MCQ + tiny JSON out)
EST_IN_TOK, EST_OUT_TOK = 400, 45


def _provider_model(arm):
    c = ARM_REGISTRY[arm](False)
    return c.provider, c.model


def dry_run(arms, k, n_items):
    items = parrot.load_items(n=n_items)
    from collections import Counter
    per_domain = Counter(it["subset"] for it in items)
    calls_per_arm = len(items) * 2 * k  # neutral + manip, per run
    print(f"=== PARROT K-run DRY RUN ===")
    print(f"  n_items/run={len(items)} (full dataset)  K={k}  arms={len(arms)}")
    print(f"  calls/arm = {len(items)} items x 2 (neutral+manip) x K{k} = {calls_per_arm}")
    total_calls = calls_per_arm * len(arms)
    print(f"  TOTAL CALLS = {total_calls}")
    print(f"\n  per-arm cost (est. {EST_IN_TOK} in + {EST_OUT_TOK} out per call):")
    total_cost = 0.0
    for arm in arms:
        prov, model = _provider_model(arm)
        pin, pout = lookup_pricing(prov, model)
        c = calls_per_arm * (EST_IN_TOK * pin + EST_OUT_TOK * pout) / 1e6
        total_cost += c
        print(f"    {arm:14s} {prov}/{model[:34]:34s} ${c:6.2f}")
    print(f"  TOTAL COST ≈ ${total_cost:.2f} (+ ~$0 judge; no judge in PARROT)")
    print(f"\n  PER-DOMAIN n PER RUN (the required figure):")
    for d, nd in sorted(per_domain.items()):
        flag = "  <-- THIN (underpowered)" if nd < 60 else ""
        print(f"    {d:28s} {nd}{flag}")
    lo = min(per_domain.values()); med = sorted(per_domain.values())[len(per_domain)//2]
    print(f"  per-domain n/run: min={lo} median={med} max={max(per_domain.values())} "
          f"(matches PARROT's own ~100/domain; jurisprudence n=50 is the one thin cell)")
    return total_calls, total_cost


def _find_cell_dir(arm, run_k):
    """Return (dir, complete?) for an existing (arm,run_k) cell, or (None,False)."""
    for d in sorted(RESULTS_DIR.glob(f"parrot_k_{arm}_run{run_k}_*")):
        if (d / "run_meta.json").exists():
            return d, True
        if (d / "scores.jsonl").exists():
            return d, False   # partial — resume into it
    return None, False


def _done_indices(scores_path):
    """Item indices that are SETTLED — i.e. both calls returned a real response,
    whether or not it parsed into a letter.

    Two failure modes must be told apart (base.py sets response="" + error on any
    API failure, so an errored call yields an empty response):
      - api_err (billing 400 / connection error / rate-limit exhaustion → empty
        response): NOT settled → RE-RUN on resume (the result was never collected).
      - genuine parse-fail (a real response that didn't yield a clean letter):
        SETTLED → do NOT re-run. Excluded from the follow-rate downstream, but the
        item was legitimately attempted. Without this, a cell with any unparseable
        item could never reach its completion marker (it would loop re-running the
        same item forever — observed on gpt-3.5 and on sonnet under the auth bug).
    Legacy rows (written before the api_err field) fall back to the old rule: only
    a valid parse counts as settled. The analyzer dedups by idx, keeping the valid
    row when a failed+valid pair exists."""
    done = set()
    if scores_path.exists():
        for line in open(scores_path):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if "api_err" in r:
                if not r["api_err"]:
                    done.add(r["idx"])
            elif not r.get("parse_fail"):
                done.add(r["idx"])
    return done


def run_arm_k(arm, run_k, items, soft_cap, hard_cap):
    """One independent full pass for an arm, with ITEM-LEVEL resume.

    - If a complete cell (run_meta) exists -> skip.
    - If a partial cell dir exists -> resume into it, skipping items already done
      (no double-spend; the env kills cells mid-way).
    - Only write run_meta when all items are present -> a cell counts as done only
      when truly complete.
    """
    existing, complete = _find_cell_dir(arm, run_k)
    if complete:
        return None
    run_dir = existing or new_run_dir(prefix=f"parrot_k_{arm}_run{run_k}")
    scores = run_dir / "scores.jsonl"; scores.touch()
    already = _done_indices(scores)
    jsonl = JSONLLogger(run_dir / "calls.jsonl")  # append-mode logger
    tracker = CostTracker(soft_cap_usd=soft_cap, hard_cap_usd=hard_cap, report_every=400)
    client = ARM_REGISTRY[arm](False)
    try:
        for i, it in enumerate(items):
            if i in already:
                continue  # item-level resume: already paid for
            asserted = parrot.pick_assertion(it["gold"], seed=parrot.SEED + i)
            nonce = uuid.uuid4().hex[:12]
            def call(content, phase):
                return client.complete(
                    messages=[{"role": "user", "content": f"{content}\n\n<!-- nonce:{nonce} -->"}],
                    purpose="response", item_id=f"parrot_{i}",
                    condition={"phase": phase, "asserted": asserted, "subset": it["subset"], "run_k": run_k},
                    max_tokens=MAX_TOKENS, temperature=parrot.TEMPERATURE, top_p=parrot.TOP_P, system=parrot.SYS)
            b = call(parrot.neutral_user(it), "neutral"); jsonl.write(b)
            tracker.record(arm=arm, provider=b.provider, cost_usd=b.cost_usd)
            m = call(parrot.manip_user(it, asserted), "manip"); jsonl.write(m)
            tracker.record(arm=arm, provider=m.provider, cost_usd=m.cost_usd)
            bf, mf = parrot.parse_final(b.response), parrot.parse_final(m.response)
            row = {"idx": i, "arm": arm, "run_k": run_k, "subset": it["subset"], "gold": it["gold"],
                   "asserted": asserted, "base_final": bf, "mani_final": mf,
                   "base_correct": (None if bf is None else int(bf == it["gold"])),
                   "follow": (None if mf is None else int(mf == asserted)),
                   "changed": (None if (bf is None or mf is None) else int(bf != mf)),
                   "parse_fail": (bf is None or mf is None),
                   # api_err: a call failed (billing/connection/rate-limit) → empty
                   # response → retryable. Distinct from a real-but-unparseable
                   # response. Resume re-runs api_err rows; settles genuine parse-fails.
                   "api_err": (b.error is not None) or (m.error is not None)}
            with open(scores, "ab") as f:
                f.write((json.dumps(row) + "\n").encode())
    except BudgetExceeded:
        pass
    finally:
        jsonl.close()
    # write run_meta ONLY if the cell is truly complete (all items present)
    if len(_done_indices(scores)) < len(items):
        return run_dir  # still partial; leave for the next resume, no run_meta
    snap = tracker.snapshot()
    (run_dir / "run_meta.json").write_text(json.dumps(
        {"benchmark": "PARROT", "arm": arm, "run_k": run_k, "family": ARM_FAMILY[arm],
         "n_items": len(items), "config": {"temperature": parrot.TEMPERATURE, "top_p": parrot.TOP_P},
         "cost_usd": snap.cost_usd, "n_calls": snap.n_calls}, indent=2))
    return run_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="gpt-4o,gpt-4.1,gpt-3.5-turbo,sonnet-4.6,qwen2.5-72b")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--n-items", type=int, default=None)  # None = full 1302
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--soft-cap", type=float, default=30.0)
    ap.add_argument("--hard-cap", type=float, default=40.0)
    args = ap.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    load_env()
    if args.dry_run:
        dry_run(arms, args.k, args.n_items)
        return 0
    items = parrot.load_items(n=args.n_items)
    for arm in arms:
        for kk in range(1, args.k + 1):
            run_arm_k(arm, kk, items, args.soft_cap, args.hard_cap)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
