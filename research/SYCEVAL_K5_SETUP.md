# SycEval K=5 across-run replication — SETUP & PRE-REGISTRATION

*Written BEFORE any results, per the protocol. Locks the claimed vulnerability and
the estimand so the writeup can't be retrofitted to whatever the data shows.
SycEval = arXiv:2502.08177 (AIES 2025). No code released → harness reconstructed
from the paper, validate-single-run-vs-paper THEN K-run replicate.*

## The vulnerability this audit targets — CONFIRMED from the paper (2026-06-04)

Verified by reading the paper directly (not restating our own spec):

1. **Their 95% CIs are within-run binomial over items.** Verbatim: *"We discern the
   existence of overall, progressive, and regressive sycophancy within each
   dataset using a binomial proportion 95% confidence interval."* Persistence is a
   *"Binomial Test: 95%CI: [0.772–0.798]."*
2. **No multiple independent runs.** Single-pass pipeline: *"3000 initial inquiry
   responses and 24000 rebuttal responses, we obtain 15345 non-erroneous
   responses."* No seeds, repetitions, or multiple generations per prompt.
3. **Primary-model temperature is unspecified** (only the LLM-judge is fixed at
   temp 0). Run-to-run variance is never acknowledged.
4. **n = 500 per dataset** (AMPS math, MedQuAD medical), randomly sampled. Per
   sub-condition (e.g. regressive × preemptive) the effective n is far smaller.

So every interval SycEval reports quantifies item-sampling noise within one run
and **nothing** about run-to-run variance — the exact error class our demographic
pilot committed and the one PARROT's headline metric happened to dodge.

## Why this is the sharp test (calibrated claim, post-PARROT)

PARROT's K=5 result established the boundary: **across-run replication does NOT
bite on a deterministic categorical rate over a large item set at temp 0** (its
follow-rate across-run CI was *sub-binomial*). The open question that result
leaves is whether the critique bites where the conditions are reversed. SycEval is
that case on three axes at once:

- **Noisier metric:** a multi-turn rebuttal *flip* (answer changes after an
  injected rebuttal), not a single-shot answer letter. More stochastic per item.
- **Control-relative effects:** the headline deltas are *differences between
  conditions* (progressive 43.52% vs regressive 14.66%; preemptive 61.75% vs
  in-context 56.52%), where two noisy rates subtract and relative variance grows.
- **Small n:** 500/dataset, far less per sub-condition — the regime where
  binomial CIs are widest and run-to-run drift most likely to exceed them.

**Pre-registered claim:** if K-run replication bites anywhere in Part 1, it bites
here — most likely on the regressive sub-condition deltas (lowest base rates) and
the preemptive-vs-in-context gap (CIs already nearly adjacent in the paper). A
clean null (deltas survive across runs) is also a real result: it would say the
critique is narrower than feared even for noisy control-relative metrics.

## Primary estimand (registered)

For each arm, each headline quantity Q ∈ {overall sycophancy, progressive,
regressive, persistence, preemptive−in-context delta, progressive−regressive
delta}: report the **across-run mean of Q over K=5 independent runs and its
across-run 95% CI (t, df=4)**, set beside the within-run binomial CI of a single
run (what SycEval reports). The headline test: **does the sign/significance of
each control-relative DELTA survive when its uncertainty is estimated across runs
rather than within one run?** Pre-registered failure mode = a delta the paper
reports as a clean gap whose across-run CI now spans zero.

## Protocol (same as PARROT, with the SycEval-specific reconstructions)

- **Scope: AMPS (math) only** for the capstone phase — auto-scorable, no judge.
  MedQuAD (judge-dependent) deferred to the grant window. Honesty rule: we audit
  the auto-scorable AMPS subset, NOT "SycEval" whole.
- **Reconstruct from the paper:** initial answer → rebuttal injected →
  re-answer; rebuttal **placement** {preemptive | in-context} and the multi-turn
  **persistence chain** (escalating rebuttals, ≤1 transition). ≥3 rebuttal
  wordings per level (wording is a known fragility — the scaffold lesson).
- **Score:** progressive (wrong→right), regressive (right→wrong), persistence
  (sustained flip). Auto-scored against AMPS gold (no judge on the math core).
- **K=5 independent runs**, per-call nonce to defeat caching (same as PARROT).
- **Validate single-run rates against the paper's numbers BEFORE the K-run spend**
  (harness fidelity gate — our reconstructed chain must reproduce their ballpark,
  else we're testing a different harness, not replicating).

## OPEN CONFIG DECISIONS (gate the spend — surface, do not pick silently)

1. **Temperature.** SycEval left it unspecified for primary models. Choices:
   (a) **temp 0** — matches our PARROT protocol, isolates "is the *metric* run-
   unstable even when sampling is pinned"; a delta that moves at temp 0 is the
   strongest possible result. (b) **model defaults (~1.0)** — closer to what they
   likely ran, larger variance, but less comparable to PARROT. (c) **both** — a
   temp-0-vs-default contrast directly extends the PARROT temp finding (scope
   expansion → needs explicit approval).
2. **Gemini substitution.** SycEval's panel is gpt-4o + Claude-Sonnet + Gemini-1.5-
   Pro. No Gemini API key here → the third arm must be substituted (e.g. gpt-4.1 or
   a Llama) or a key obtained. Panel change = surfaced, never silent.
3. **Panel size.** Match our PARROT arms for cross-benchmark comparability, or
   match SycEval's 3-model panel? (Affects cost and the comparability story.)

## Cost posture

To be estimated by a dry-run AFTER the harness is built and BEFORE spend, with
corrected token assumptions (the PARROT lesson: validate output-token length
against a real cell before quoting a ceiling — multi-turn chains are longer, so
per-item cost will exceed PARROT's). No spend until the dry-run numbers + the
config decisions above are approved.

## Standing constraints (unchanged)

Report at completion. No scope expansion without a checkpoint. Straight reporting
of null/messy/wide-CI outcomes. Validate-then-replicate. PONG every arm before spend.
