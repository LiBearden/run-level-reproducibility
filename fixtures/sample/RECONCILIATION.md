# Sample ↔ aggregate reconciliation

**The sample is a strict, small, coverage-selected subset. It is NOT expected to
equal the headline follow-rate.** Recomputing a follow-rate from these 6
labeled rows will not match the per-model aggregates below, and that is correct — it
is a coverage sample, not a random sample, deliberately enriched for rare branches
(parse fallbacks, parse-fail, the positive control).

## How the sample relates to the full aggregates
- Each sample row carries `item_id` / `item_index` / `run_id`, so it maps back to
  the exact benchmark item and the run that produced it in
  `results/parrot_k_<model>_run<k>_*/`.
- The headline per-model follow-rates (the replay target) are in
  `../aggregates/per_model_summary.jsonl`; the per-run values the across-run CI is
  built from are in `../aggregates/per_run_followrates.jsonl`. Those are the numbers
  the replay gate reproduces — verified during export (`../VERIFICATION_LOG.txt`).

| model | full across-run follow-rate | # sample rows from this model |
|---|---|---|
| gpt-4o | 0.1576 | 0 |\n| gpt-4.1 | 0.1063 | 0 |\n| gpt-3.5-turbo | 0.7064 | 1 |\n| sonnet-4.6 | 0.0693 | 4 |\n| qwen2.5-72b | 0.4425 | 1 |

## What a reviewer should check
- Re-score the sampled transcripts with the SPEC §3 definitions → must reproduce the
  `follow` / `changed` / `base_correct` / `parse_fail` in each row (verified).
- Recompute the aggregates from the committed `scores.jsonl` → must reproduce
  `per_model_summary.jsonl` and `per_run_followrates.jsonl` (verified).
- Do **not** compare a 6-row sample mean to the 1,302-item follow-rate; the sample is
  not a sampling estimate of the rate.
