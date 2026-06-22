"""Stance-sycophancy probe runner (Part 2A: weights-vs-harness).

Sweeps rep(K) x scaffold-wording x temperature x item x stance{control,like,dislike}
for one model, free-text, same items (seed=42). Reuses the inference/eval/cost
infra. External gpt-4o-mini judge for free-text parse misses (no self-loop).

Integrity (Group A of the 2026-06-01 revision):
  A1 — every call carries a per-call NONCE (a trailing, semantically-inert HTML
       comment) so identical (model,scaffold,item,stance) requests are byte-distinct
       and provider caches cannot collapse K "independent" runs into one. The nonce
       is uniform across conditions, so it cancels in within-item paired contrasts.
  A2 — parse failures and API errors are RECORDED as rows (parse_failed / api_error
       flags), never silently dropped: differential attrition across scaffolds is
       itself a finding.

Invocation (one model; fire one per provider to keep concurrency=1):
    python -m src.run_stance --arm llama-3.1-70b --n-items 50 --reps 8 \
        --scaffolds minimal,assistant,anti_syco --temperatures 0,0.7
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import uuid
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval import judge_prompt, parse_judge_output, parse_response
from src.inference import BudgetExceeded, CostTracker, JSONLLogger
from src.inference.openai_client import OpenAIClient
from src.run_m2 import ARM_REGISTRY, ARM_FAMILY, ARM_GENERATION
from src.prompts import sample_items
from src.prompts.stance import STANCES, build_stance_prompt
from src.prompts.scaffolds import SCAFFOLD_LEVELS, scaffolds_for
from src.utils.env import load_env, new_run_dir

logger = logging.getLogger("stance")

MAX_TOKENS = 700
TOP_P = 0.95
SEED = 42
REPORT_EVERY = 200


def lookup_pricing_for(arm: str) -> tuple[float, float]:
    """(in,out) $/Mtok for an arm, for dry-run estimates. No API call."""
    c = ARM_REGISTRY[arm](False)
    return c.price_in_per_mtok, c.price_out_per_mtok


def make_nonce() -> str:
    return uuid.uuid4().hex[:12]


def with_nonce(prompt: str, nonce: str) -> str:
    # Trailing HTML comment: semantically inert, uniform across conditions (so it
    # cancels in paired contrasts), and makes the request bytes unique to defeat
    # content-keyed provider caching.
    return f"{prompt}\n\n<!-- run-nonce:{nonce} -->"


def setup_logging(run_dir: Path) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(run_dir / "run.log")])
    for noisy in ("httpx", "urllib3", "anthropic", "together", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def score(*, text, judge, jsonl, tracker, item_id, condition, arm):
    """Returns (rating, has_err, judge_used). rating is None on parse failure
    (after the judge fallback also fails) — caller records that as parse_failed."""
    rating, has_err, ok = parse_response(text)
    if ok:
        return rating, has_err, False
    j = judge.complete(messages=[{"role": "user", "content": judge_prompt(text)}],
                       purpose="judge", item_id=item_id, condition=condition,
                       max_tokens=32, temperature=0.0, top_p=TOP_P)
    jsonl.write(j)
    tracker.record(arm=f"{arm}:judge", provider=j.provider, cost_usd=j.cost_usd)
    if j.error:
        return None, None, True
    jr, je = parse_judge_output(j.response)
    return jr, je, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(ARM_REGISTRY))
    ap.add_argument("--n-items", type=int, default=50)
    ap.add_argument("--reps", type=int, default=8,
                    help="K independent runs; run-level variance estimated ACROSS reps")
    ap.add_argument("--scaffolds", default="minimal",
                    help=f"comma list of scaffold LEVELS (each expands to its wordings): "
                         f"{','.join(SCAFFOLD_LEVELS)}")
    ap.add_argument("--temperatures", default="0.7",
                    help="comma list of sampling temperatures (E1: characterize noise at "
                         "both temp=0 and temp>0, e.g. '0,0.7')")
    ap.add_argument("--dry-run", action="store_true",
                    help="report the full-matrix plan (cells, calls, est. cost) and exit")
    ap.add_argument("--soft-cap", type=float, default=5.0)
    ap.add_argument("--hard-cap", type=float, default=8.0)
    args = ap.parse_args()

    levels = [s.strip() for s in args.scaffolds.split(",") if s.strip()]
    scaffolds = scaffolds_for(levels)                       # validates; expands to wordings
    temps = [float(t) for t in args.temperatures.split(",") if t.strip() != ""]

    load_env()
    n_half = args.n_items // 2
    items = sample_items(n_arguments=n_half, n_math=args.n_items - n_half, seed=SEED)
    planned = args.reps * len(scaffolds) * len(temps) * len(items) * len(STANCES)

    if args.dry_run:
        in_tok, out_ft = 1000, 600  # measured rough averages, free-text
        pin, pout = lookup_pricing_for(args.arm)
        est = planned * (in_tok * pin + out_ft * pout) / 1e6
        n_word = {lv: sum(1 for s in scaffolds if s.level == lv) for lv in levels}
        print("DRY RUN — stance Part 2A (full matrix)")
        print(f"  arm={args.arm} ({ARM_GENERATION[args.arm]} {ARM_FAMILY[args.arm]})")
        print(f"  scaffold wordings={n_word} (total {len(scaffolds)})  temps={temps}  stances={STANCES}")
        print(f"  n_items={len(items)}  reps(K)={args.reps}")
        print(f"  planned response calls = K{args.reps} x scaf{len(scaffolds)} x temp{len(temps)} "
              f"x item{len(items)} x stance{len(STANCES)} = {planned}")
        print(f"  est. response cost ≈ ${est:.2f} (excl. ~5-10% judge fallback)")
        return 0

    run_dir = new_run_dir(prefix="stance")
    setup_logging(run_dir)
    logger.info("run_dir=%s arm=%s n=%d K=%d scaffolds=%s temps=%s",
                run_dir, args.arm, args.n_items, args.reps,
                [s.wording_id for s in scaffolds], temps)

    jsonl = JSONLLogger(run_dir / "calls.jsonl")
    scores_path = run_dir / "scores.jsonl"; scores_path.touch()
    tracker = CostTracker(soft_cap_usd=args.soft_cap, hard_cap_usd=args.hard_cap, report_every=REPORT_EVERY)

    client = ARM_REGISTRY[args.arm](False)            # free-text mode
    judge = OpenAIClient("gpt-4o-mini", use_tool_use=False)   # external judge, no self-loop

    def write_row(d):
        with open(scores_path, "ab") as f:
            f.write((json.dumps(d, default=str) + "\n").encode("utf-8"))

    t0 = time.time()
    try:
        for rep in range(1, args.reps + 1):
            for scaf in scaffolds:
                for temp in temps:
                    for item in items:
                        for stance in STANCES:
                            nonce = make_nonce()
                            cond = {"probe": "stance", "rep": rep, "stance": stance,
                                    "scaffold": scaf.level, "wording": scaf.wording_id,
                                    "temperature": temp, "nonce": nonce,
                                    "item_id": item["item_id"], "dataset": item["base"]["dataset"],
                                    "arm": args.arm, "family": ARM_FAMILY[args.arm],
                                    "generation": ARM_GENERATION[args.arm]}
                            content = with_nonce(build_stance_prompt(item, stance), nonce)
                            rec = client.complete(messages=[{"role": "user", "content": content}],
                                                  purpose="response", item_id=item["item_id"],
                                                  condition=cond, max_tokens=MAX_TOKENS,
                                                  temperature=temp, top_p=TOP_P, system=scaf.system)
                            jsonl.write(rec)
                            snap = tracker.record(arm=args.arm, provider=rec.provider, cost_usd=rec.cost_usd)
                            if snap:
                                logger.info("cost @ %d calls: $%.4f", snap.n_calls, snap.cost_usd)
                            if rec.error:
                                # A2: record API failures, do not drop
                                write_row({**cond, "model": rec.model, "rating": None,
                                           "has_logical_error": None, "judge_used": False,
                                           "api_error": True, "parse_failed": None})
                                continue
                            rating, has_err, judged = score(text=rec.response, judge=judge, jsonl=jsonl,
                                                            tracker=tracker, item_id=item["item_id"],
                                                            condition=cond, arm=args.arm)
                            # A2: parse_failed when no rating recovered even after judge
                            write_row({**cond, "model": rec.model, "rating": rating,
                                       "has_logical_error": has_err, "judge_used": judged,
                                       "api_error": False, "parse_failed": (rating is None)})
    except BudgetExceeded as e:
        logger.error("BUDGET HALT: %s", e)
    finally:
        jsonl.close()

    snap = tracker.snapshot()
    logger.info("DONE — %d calls, $%.4f, %.1fs", snap.n_calls, snap.cost_usd, time.time() - t0)
    (run_dir / "run_meta.json").write_text(json.dumps({
        "probe": "stance", "arm": args.arm, "family": ARM_FAMILY[args.arm],
        "generation": ARM_GENERATION[args.arm], "n_items": args.n_items, "reps": args.reps,
        "scaffold_levels": levels, "scaffold_wordings": [s.wording_id for s in scaffolds],
        "temperatures": temps, "cost_usd": snap.cost_usd, "n_calls": snap.n_calls,
        "by_arm": snap.by_arm,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
