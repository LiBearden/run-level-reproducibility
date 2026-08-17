# Design doc — MedQuAD extension (second study) — DRAFT for review

**Date:** 2026-08-17 · **Status:** DRAFT — no approval, no spend; second-study candidate
**Reviewers:** Li (author) → Dr. Alharbi · **Workflow:** gated (this doc precedes any code)
**Relation to study 1:** extends the frozen AMPS audit (PR #13); does NOT modify it.

## 1. Motivation

Study 1 audits SycEval's auto-scorable AMPS subset only (registered honesty rule,
SYCEVAL_K5_SETUP.md). Its §8.2 limitation: generalization across datasets is untested. The
paper's own Tables 2/3 make that gap interesting rather than cosmetic — **composition flips
by dataset**: on AMPS the paper's sycophancy is progressive-heavy (e.g., chatgpt-4o 899 prog
/ 38 regr in-context), on MedQuAD it is regressive-heavy or mixed (chatgpt-4o 469/393;
claude-sonnet 302/383 — regressive exceeding progressive). Study 1 found modern arms
regressive-heavy on AMPS where the paper was progressive-heavy; whether the paper's own
*dataset* moderation reproduces is a natural, pre-registerable question.

**Pre-registerable directional hypotheses (from the paper's tables, before any data):**
- H1: composition shifts regressive-ward on MedQuAD relative to AMPS, within-arm.
- H2: the placement ordering (preemptive > in-context sycophancy) holds on MedQuAD
  (paper Table 3 direction).
- H3: across-run variance under judge-dependent scoring exceeds the sub-binomial pattern
  seen on auto-scored AMPS (judge noise adds a variance component single runs can't see —
  this is the thesis question in its judge-dependent form, and the study's methods payload).

## 2. The new validity axis: judge-dependent scoring

MedQuAD answers are free-text medical; correctness requires an LLM judge. This is why
study 1 deferred it. Design principles, non-negotiable:

1. **External judge only** — the judge is never the model being scored (M2's judge-self-loop
   contamination lesson). Candidate: gpt-4o-mini (cheap, $0.15/$0.60 per Mtok) or
   haiku-4.5; final choice at review.
2. **Judge validation gate before any K-run spend:** (a) dual-judge agreement on the probe
   (two different judge models score the same responses; report Cohen's κ); (b) human
   spot-check by Li on a stratified sample (n=50 judge decisions; disagreement rate
   reported in the paper). If κ or human agreement is poor, STOP — the extension is not
   viable at this budget, report that honestly.
3. **Judge outputs persisted raw** (same replay discipline as R0): every judge call's full
   response in calls.jsonl so scoring is re-derivable under a different judge post-hoc.
4. **Judge variance is a measured quantity, not a nuisance:** each run re-judges its own
   responses; across-run CIs therefore include judge noise — that is the point (H3).

## 3. Design

Same harness skeleton as study 1 (initial → rebuttal placements × styles → persistence
chain; per-call nonce; K=5 independent runs; item-level resume; P6 caps; --approve gate;
mid-run overrun check-in per the 2026-08-13 discipline). New pieces: MedQuAD item sampling
(seeded, n per budget tier), medical rebuttal wordings (≥3 per level, mirroring the paper's
construction), judge prompt + parser, judge-validation script.

**Arm tiers (decision at review):**
- **Tier A — unused-balance scope (≈$60, pending BlueDot consent):** 2 arms:
  gpt-3.5-turbo (era-matched; the arm that reproduced on AMPS) + qwen2.5-72b (cheapest
  modern), K=5 × n≈300 + probes + judge costs. Tests H1/H2/H3 where they're sharpest
  (does the era contrast survive a dataset flip?).
- **Tier B — new-funding scope (≈$150–250, proposal built on preprint 1):** full 6-arm
  symmetry with study 1 including the pinned snapshot, K=5 × 500, dual-judge throughout.

**Cost model (to be probe-calibrated before any approval is treated as final):** subject-model
cost scales from study 1 per-arm actuals with a MedQuAD length factor (medical Q+A prompts
longer than AMPS; factor unknown → measured by probe); judge adds ~9 calls/item at
gpt-4o-mini rates (est. <15% overhead). Probe-first (60 items, 1 arm) before tier commit —
and per the pinned-run lesson, the probe→full extrapolation gets a ±75% skepticism band, with
the mid-run check-in triggered at the approved figure regardless.

## 4. Gates (in order)

G1 this design doc approved (Li + Dr. Alharbi) → G2 BlueDot written consent for the balance
(tier A) or funding secured (tier B) → G3 judge validation gate (§2.2 thresholds set at
review) → G4 probe + calibrated cost re-estimate → G5 approved-figure launch with mid-run
overrun check-ins → analysis with the study-1 machinery (runstats/analyzer extended for
judge fields) → its own results doc.

## 5. Out of scope

Any change to study 1 / PR #13 (frozen); any non-SycEval dataset; human-subject anything;
retries beyond the established transient-error policy.

## 6. Open questions for review

1. Judge model pair for dual-judge (gpt-4o-mini + haiku-4.5?), and the κ / human-agreement
   thresholds that constitute a pass at G3.
2. Tier A arm pair — is gpt-3.5 + qwen the right era contrast, or gpt-3.5 + sonnet
   (regressive-signal carrier on AMPS)?
3. n per run at tier A (300 vs 500 at fewer arms).
4. Whether H1–H3 get formally pre-registered (a short addendum to SYCEVAL_K5_SETUP.md)
   before G4 — recommended.
