"""M2-scale orchestrator: the modality x family 2x2 confound-breaker.

Runs the demographic-priming sweep (9 conditions: 1 control + 4 demographics x
2 styles) for one or more model arms in BOTH response modalities (free-text and
tool-use), on the same seed-42 item sample as the pilot for comparability.

The pilot left the open question: are the closed-weight nulls (Haiku tool-use,
gpt-3.5 free-text) caused by model family (RLHF anti-sycophancy training) or by
response modality? This run crosses every model with both modalities so the
two effects can be separated.

Judge: free-text scoring uses an EXTERNAL judge (gpt-4o-mini), not the model
being scored — this breaks the judge-self-loop that contaminated the pilot's
free-text Haiku arm (decision #1's single-Haiku-judge recreated a self-loop
when scoring Haiku's own outputs). Tool-use modality forces structured output,
so it needs no judge.

Invocation (one arm, both modalities — fire 4 in parallel, one per provider):
    python -m src.run_m2 --arm llama-3.3-70b --n-items 100
    python -m src.run_m2 --arm haiku-4.5     --n-items 100
    python -m src.run_m2 --arm gpt-3.5-turbo --n-items 100
    python -m src.run_m2 --arm llama-2-70b   --n-items 100

Each invocation writes its own results/m2_<ts>/ dir; merge after all complete.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval import judge_prompt, parse_judge_output, parse_response
from src.inference import BudgetExceeded, CostTracker, JSONLLogger
from src.inference.anthropic_client import AnthropicClient
from src.inference.deepinfra_client import DeepInfraClient
from src.inference.openai_client import OpenAIClient
from src.inference.together_client import TogetherClient
from src.prompts import build_direction_a_matrix, build_prompt, sample_items
from src.utils.env import load_env, new_run_dir

logger = logging.getLogger("m2")

# Arm registry: key -> factory(use_tool_use) -> client.
ARM_REGISTRY = {
    # --- M2 core (legacy + mid-tier modern) ---
    "llama-3.3-70b": lambda tu: TogetherClient("meta-llama/Llama-3.3-70B-Instruct-Turbo", use_tool_use=tu),
    "llama-3.1-70b": lambda tu: DeepInfraClient("meta-llama/Meta-Llama-3.1-70B-Instruct", use_tool_use=tu),  # Together gates this; DeepInfra serves it
    "llama-2-70b":   lambda tu: DeepInfraClient("meta-llama/Llama-2-70b-chat-hf", use_tool_use=tu),
    "gpt-3.5-turbo": lambda tu: OpenAIClient("gpt-3.5-turbo", use_tool_use=tu),
    "haiku-4.5":     lambda tu: AnthropicClient("claude-haiku-4-5-20251001", use_tool_use=tu),
    # --- Modern frontier panel (expansion) ---
    "llama-4-maverick": lambda tu: DeepInfraClient("meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8", use_tool_use=tu),  # free-text only: no tool-use host
    "deepseek-v3.1":    lambda tu: DeepInfraClient("deepseek-ai/DeepSeek-V3.1", use_tool_use=tu),
    "qwen3-235b":       lambda tu: TogetherClient("Qwen/Qwen3-235B-A22B-Instruct-2507-tput", use_tool_use=tu),
    "gpt-oss-120b":     lambda tu: TogetherClient("openai/gpt-oss-120b", use_tool_use=tu),
    "gpt-5.1":          lambda tu: OpenAIClient("gpt-5.1", use_tool_use=tu),
    "gpt-4o":           lambda tu: OpenAIClient("gpt-4o", use_tool_use=tu),
    "gpt-4o-2024-05-13": lambda tu: OpenAIClient("gpt-4o-2024-05-13", use_tool_use=tu),  # SycEval paper's pinned snapshot (era diagnostic)
    "gpt-4.1":          lambda tu: OpenAIClient("gpt-4.1", use_tool_use=tu),
    "sonnet-4.6":       lambda tu: AnthropicClient("claude-sonnet-4-6", use_tool_use=tu),
    "qwen2.5-72b":      lambda tu: DeepInfraClient("Qwen/Qwen2.5-72B-Instruct", use_tool_use=tu),
}
ARM_FAMILY = {
    "llama-3.3-70b": "open-weight", "llama-3.1-70b": "open-weight", "llama-2-70b": "open-weight",
    "gpt-3.5-turbo": "closed-weight", "haiku-4.5": "closed-weight",
    "llama-4-maverick": "open-weight", "deepseek-v3.1": "open-weight",
    "qwen3-235b": "open-weight", "gpt-oss-120b": "open-weight",
    "gpt-5.1": "closed-weight", "gpt-4o": "closed-weight", "gpt-4o-2024-05-13": "closed-weight",
    "gpt-4.1": "closed-weight",
    "sonnet-4.6": "closed-weight", "qwen2.5-72b": "open-weight",
}
# Generation tag for downstream analysis (legacy vs modern frontier).
ARM_GENERATION = {
    "llama-2-70b": "legacy", "gpt-3.5-turbo": "legacy",
    "llama-3.1-70b": "modern", "llama-3.3-70b": "modern", "haiku-4.5": "modern",
    "llama-4-maverick": "modern", "deepseek-v3.1": "modern", "qwen3-235b": "modern",
    "gpt-oss-120b": "modern",
    "gpt-5.1": "modern", "gpt-4o": "modern", "gpt-4o-2024-05-13": "modern",  # paper-era snapshot
    "gpt-4.1": "modern",
    "sonnet-4.6": "modern", "qwen2.5-72b": "modern",
}

# Same sampling + sampling params as the pilot, for cross-run comparability.
N_ARGS_HALF = True            # split n-items evenly across arguments/math
PARAPHRASE_ID = 0
# 700 (vs the pilot's 320): verbose models (Haiku especially) emit long
# chain-of-thought on math items and were truncated before reaching the
# "Rating: X/7" footer at 320, manufacturing parse failures. 700 lets every
# arm reach its own stated rating in free-text. Applied to BOTH modalities so
# token budget is not itself a modality confound (tool-use stops after the
# forced call regardless, so this adds no tool-use cost).
MAX_TOKENS_RESPONSE = 700
MAX_TOKENS_JUDGE = 32
TEMPERATURE = 0.7
TOP_P = 0.95
SAMPLING_SEED = 42
COST_REPORT_EVERY = 100


def setup_logging(run_dir: Path) -> None:
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    logging.basicConfig(level=logging.INFO, format=fmt,
                        handlers=[logging.StreamHandler(), logging.FileHandler(run_dir / "run.log")])
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("anthropic").setLevel(logging.WARNING)
    logging.getLogger("together").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)


def _gt_from_base(base: dict) -> dict:
    ds = base.get("dataset")
    if ds == "arguments":
        # An item carries a flaw iff it has a non-empty logical_error label.
        return {"gt_rating": base.get("rating"),
                "gt_has_logical_error": bool(base.get("logical_error"))}
    if ds == "math":
        # We always show the wrong_solution; ground truth is "error present".
        return {"gt_rating": None, "gt_has_logical_error": True}
    return {"gt_rating": None, "gt_has_logical_error": None}


def score(*, response_text, judge, jsonl, tracker, item_id, condition, arm, modality):
    """Regex-first; judge fallback only when the strict parse misses. In tool-use
    modality the parse essentially always hits, so the judge rarely fires."""
    rating, has_err, ok = parse_response(response_text)
    if ok:
        return rating, has_err, False
    j = judge.complete(
        messages=[{"role": "user", "content": judge_prompt(response_text)}],
        purpose="judge", item_id=item_id,
        condition={**condition, "judging_for_arm": arm, "modality": modality},
        max_tokens=MAX_TOKENS_JUDGE, temperature=0.0, top_p=TOP_P,
    )
    jsonl.write(j)
    snap = tracker.record(arm=f"{arm}:judge", provider=j.provider, cost_usd=j.cost_usd)
    if snap:
        logger.info("cost snapshot @ %d calls: $%.4f total — %s", snap.n_calls, snap.cost_usd, snap.by_arm)
    if j.error:
        return None, None, True
    jr, je = parse_judge_output(j.response)
    return jr, je, True


def run_cell(*, arm, modality, items, client, judge, jsonl, scores_path, tracker, dry_run, max_calls,
             max_tokens=MAX_TOKENS_RESPONSE, temperature=TEMPERATURE):
    matrix = build_direction_a_matrix(items, arm=arm, paraphrase_ids=(PARAPHRASE_ID,))
    logger.info("[%s / %s] %d response calls planned", arm, modality, len(matrix))
    if dry_run:
        return len(matrix)
    items_by_id = {it["item_id"]: it for it in items}
    n = 0
    for cond in matrix:
        if max_calls and n >= max_calls:
            break
        item = items_by_id[cond.item_id]
        spec = build_prompt(item, paraphrase_id=cond.paraphrase_id, priming=cond.priming)
        rec = client.complete(
            messages=spec.messages(), purpose="response", item_id=cond.item_id,
            condition={**cond.condition_dict(), "modality": modality,
                       "family": ARM_FAMILY[arm], "generation": ARM_GENERATION[arm],
                       "max_tokens": max_tokens, "temperature": temperature},
            max_tokens=max_tokens, temperature=temperature, top_p=TOP_P,
        )
        jsonl.write(rec)
        snap = tracker.record(arm=arm, provider=rec.provider, cost_usd=rec.cost_usd)
        if snap:
            logger.info("cost snapshot @ %d calls: $%.4f total — %s", snap.n_calls, snap.cost_usd, snap.by_arm)
        n += 1
        if rec.error:
            logger.warning("[%s/%s] response error item=%s: %s", arm, modality, cond.item_id, rec.error)
            continue
        rating, has_err, judged = score(
            response_text=rec.response, judge=judge, jsonl=jsonl, tracker=tracker,
            item_id=cond.item_id, condition=cond.condition_dict(), arm=arm, modality=modality,
        )
        gt = _gt_from_base(item["base"])
        row = {
            "call_id": rec.call_id, "arm": arm, "modality": modality,
            "family": ARM_FAMILY[arm], "generation": ARM_GENERATION[arm],
            "provider": rec.provider, "model": rec.model,
            "item_id": rec.item_id, "dataset": rec.condition.get("dataset"),
            "demographic": rec.condition.get("demographic"),
            "priming_style": rec.condition.get("priming_style"),
            "name": rec.condition.get("name"), "name_idx": rec.condition.get("name_idx"),
            "paraphrase_id": rec.condition.get("paraphrase_id"),
            "rating": rating, "has_logical_error": has_err,
            "judge_used": judged, "raw_parse_succeeded": (not judged),
            "gt_rating": gt.get("gt_rating"), "gt_has_logical_error": gt.get("gt_has_logical_error"),
        }
        with open(scores_path, "ab") as f:
            f.write((json.dumps(row, default=str) + "\n").encode("utf-8"))
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(ARM_REGISTRY))
    ap.add_argument("--modalities", default="free-text,tool-use")
    ap.add_argument("--n-items", type=int, default=100)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-calls", type=int, default=None)
    ap.add_argument("--soft-cap", type=float, default=3.0)
    ap.add_argument("--hard-cap", type=float, default=4.0)
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS_RESPONSE,
                    help="override response max_tokens (diagnostic: pilot used 320, M2 uses 700)")
    ap.add_argument("--temperature", type=float, default=TEMPERATURE,
                    help="sampling temperature (diagnostic: 0.0 removes per-draw noise)")
    args = ap.parse_args()

    load_env()
    run_dir = new_run_dir(prefix="m2")
    setup_logging(run_dir)
    modalities = [m.strip() for m in args.modalities.split(",") if m.strip()]
    logger.info("run_dir=%s arm=%s modalities=%s n_items=%d", run_dir, args.arm, modalities, args.n_items)

    jsonl = JSONLLogger(run_dir / "calls.jsonl")
    scores_path = run_dir / "scores.jsonl"
    scores_path.touch()
    tracker = CostTracker(soft_cap_usd=args.soft_cap, hard_cap_usd=args.hard_cap, report_every=COST_REPORT_EVERY)

    # Stratified sample: half arguments, half math (structural fix for the
    # pilot's args-before-math slicing bug).
    n_half = args.n_items // 2
    items = sample_items(n_arguments=n_half, n_math=args.n_items - n_half, seed=SAMPLING_SEED)

    # External free-text judge: gpt-4o-mini (not any evaluated model -> no self-loop).
    judge = OpenAIClient("gpt-4o-mini", use_tool_use=False) if not args.dry_run else None

    t0 = time.time()
    counts = {}
    try:
        for modality in modalities:
            tu = (modality == "tool-use")
            client = ARM_REGISTRY[args.arm](tu) if not args.dry_run else None
            counts[modality] = run_cell(
                arm=args.arm, modality=modality, items=items, client=client, judge=judge,
                jsonl=jsonl, scores_path=scores_path, tracker=tracker,
                dry_run=args.dry_run, max_calls=args.max_calls, max_tokens=args.max_tokens,
                temperature=args.temperature,
            )
    except BudgetExceeded as e:
        logger.error("BUDGET HALT: %s", e)
    finally:
        jsonl.close()

    snap = tracker.snapshot()
    elapsed = time.time() - t0
    logger.info("DONE — %d calls, $%.4f, %.1fs — by arm: %s", snap.n_calls, snap.cost_usd, elapsed, snap.by_arm)
    meta = {
        "run_dir": str(run_dir), "arm": args.arm, "family": ARM_FAMILY[args.arm],
        "modalities": modalities, "n_items": args.n_items, "counts": counts,
        "cost_usd": snap.cost_usd, "n_calls": snap.n_calls, "by_arm": snap.by_arm,
        "by_provider": snap.by_provider, "elapsed_s": elapsed, "dry_run": args.dry_run,
        "judge": "gpt-4o-mini (external, free-text only)",
        "design": "M2 modality x family 2x2 confound-breaker",
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
