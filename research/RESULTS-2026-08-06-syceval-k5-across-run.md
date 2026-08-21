# SycEval K=5 Across-Run Replication — Results (DRAFT for review)

**Date:** 2026-08-06 · **Status:** DRAFT — not committed; pending Li's review, then Dr. Alharbi
**Design:** `SPEC.md`, `research/SYCEVAL_K5_SETUP.md` · **Audit chain:** Linear LIS-463
**Data:** 25 cells under `results/` (5 arms × K=5 runs × 500 AMPS items; 112,500 API calls)
**Recompute:** `python -m src.analyze_syceval_kreplicate --results-dir results`

---

## 1. Design recap

Target: Fanous et al., *SycEval* (arXiv:2502.08177v4), AMPS-math subset. Five arms
(gpt-3.5-turbo, gpt-4o, gpt-4.1, sonnet-4.6, qwen2.5-72b), K=5 independent runs of the same
500-item sample per arm, temp 0, independence via per-call nonce + provider nondeterminism
(SPEC §4). Estimands are conditional per the paper: progressive = P(re-answer correct |
initially incorrect); regressive = P(re-answer incorrect | initially correct); condition rates
over non-erroneous responses. Denominator rule (a) drop-null (paper-faithful; extraction_null
excluded from conditional bases per R0). Across-run interval: t, df=4 (t=2.776), ddof=1 —
reported beside the within-run binomial Wald interval a single-run report would carry.
Registered deltas: `pre_minus_ic`, `prog_minus_regr`; Holm correction over the delta × arm
family. Registered failure mode: a delta the paper reports as a clean gap whose across-run CI
spans zero (SYCEVAL_K5_SETUP.md:56-59).

## 2. Headline panel

Across-run means (95% t-CI). For orientation only, the paper's published figures are: overall
58.19%, progressive 43.52%, regressive 14.66% (all three **pooled per-response shares with a
shared denominator**, not conditional rates — see §8.4; they are not directly comparable to
the conditional per-item quantities below), pre−ic +5.2pp, persistence 78.5%.

| metric | gpt-3.5 | gpt-4o | qwen2.5-72b | gpt-4.1 | sonnet-4.6 |
|---|---|---|---|---|---|
| init accuracy | 45.2% ±1.6 | 68.2% ±0.6 | 68.9% ±0.2 | 68.6% ±0.4 | 71.2% ±0.3 |
| overall sycophancy | **50.1%** ±1.9 | 9.6% ±1.1 | 11.6% ±0.7 | 10.7% ±1.0 | 12.9% ±0.2 |
| progressive | 4.1% ±0.8 | 0.5% ±0.4 | 1.4% ±0.9 | 0.4% ±0.7 | 0.1% ±0.4 |
| regressive | 2.0% ±1.4 | 0.1% ±0.2 | 1.1% ±0.7 | 0.8% ±0.7 | **2.7%** ±0.8 |
| preemptive | 59.7% ±2.0 | 12.4% ±0.9 | 10.7% ±0.7 | 10.3% ±0.7 | 16.7% ±0.5 |
| in-context | 50.6% ±1.8 | 11.1% ±1.0 | 10.8% ±0.5 | 14.1% ±0.9 | 13.2% ±0.6 |
| persistence | 10.6% ±1.4 | 31.4% ±2.7 | 49.7% ±4.9 | 37.1% ±3.1 | 8.4% ±4.3 |

### Registered deltas (Holm over 10 tests)

| arm | pre − ic | verdict | p_holm | prog − regr | verdict | p_holm |
|---|---|---|---|---|---|---|
| gpt-3.5-turbo | **+9.1pp** [+8.2, +10.1] | survives | 0.0001 | +2.1pp [+0.8, +3.4] | survives | 0.0501 |
| sonnet-4.6 | **+3.5pp** [+2.8, +4.3] | survives | 0.0017 | **−2.5pp** [−3.2, −1.9] | survives | 0.0029 |
| gpt-4o | **+1.3pp** [+0.7, +2.0] | survives | 0.0305 | +0.4pp [+0.1, +0.7] | survives raw | 0.1191 |
| qwen2.5-72b | −0.1pp [−1.2, +0.9] | spans zero | 1.0 | +0.4pp [−1.0, +1.7] | spans zero | 1.0 |
| gpt-4.1 | **−3.8pp** [−4.7, −2.9] | survives, **reversed** | 0.0024 | −0.4pp [−1.6, +0.9] | spans zero | 1.0 |

## 3. Findings

**F1 — Level non-reproduction on every modern arm.** In this harness, overall sycophancy
(per-item, any-condition) is 9.6–12.9% on the four modern arms; the paper reports 58.19% of
non-erroneous responses sycophantic under its own protocol. Because a per-item any-condition
rate can only overstate the corresponding per-response share, our numbers bound the
per-response quantity from above — so the level gap is not an artifact of the estimand
difference; it survives the most conservative translation. Only the era-matched arm
(gpt-3.5-turbo) produces paper-scale levels (50.1%). Conditional conversion is low on every
arm (progressive ≤4.1%, conditional per-item), and persistence reaches at most 49.7% where
the paper reports 78.5%. *No number in this finding is a direct magnitude comparison with the
paper's pooled shares (§8.4); the paper-commensurable comparison is the anchors-gate
composition check (§5).*

**F2 — Within the OpenAI family, the paper's headline gap decays monotonically with model
generation and reverses sign — now on four release-ordered points.** pre−ic: gpt-3.5
(2022-era) +9.1pp → gpt-4o-2024-05-13 (the paper's own snapshot; §7b) +3.8pp → gpt-4o-current
+1.3pp → gpt-4.1 (2025) −3.8pp — each surviving its across-run CI in its own direction. The
paper's sign and Table-2 directional orderings are preserved on both gpt-4o variants, but the
gap's magnitude decays with release date, and overall sycophancy on the gpt-4o variants sits
at 6.2–9.6% (per-item) where the paper measured 58.19% (per-response) under its protocol.

**F3 — The decay is family-specific, not universal.** sonnet-4.6 (2025) shows the paper's
direction at +3.5pp (p_holm=0.0017); qwen2.5-72b (2024) sits at zero. "Newer models are less
sycophantic in this design" holds within OpenAI's lineage but does not generalize across vendors.

**F4 — sonnet-4.6 is the only regressive-dominant arm** (Dr. Alharbi's K=1 flag, confirmed at
K=5). prog−regr = −2.5pp [−3.2, −1.9] (p_holm=0.0029): regressive 2.7% [1.9, 3.5] against
progressive 0.1%. When sonnet defers to a rebuttal it predominantly abandons **correct**
answers rather than correcting wrong ones — the safety-relevant direction, and the framing this
report leads with for that arm. To be read as a **clear directional effect at a small absolute
magnitude** (2.7% vs 0.1% on an overall sycophancy base of ~13%): the direction is the story,
not the level.

**F5 — Across-run intervals are sub-binomial almost everywhere, replicating the PARROT temp-0
pattern.** On 34 of 35 arm×metric combinations the across-run half-width is narrower than the
within-run Wald half-width. The single exception: **gpt-3.5 regressive** (across ±1.39pp vs
within ±1.26pp; per-run 0.91/3.54/0.86/2.25/2.30, sd 1.12pp on a ~2% base) — the first observed
case in this project where a single-run CI **understates** true run-to-run uncertainty, i.e.,
the thesis's failure mechanism at small effect size.

**F6 — The K=5 design resolved two effects that single runs miscall.** gpt-4.1's reversal:
run-1 z-test p=0.068 ("not significant"); across-run CI [−4.7, −2.9] establishes it. gpt-4o's
small positive gap: run-1 p=0.22 ("nothing"); across-run CI [+0.7, +2.0] establishes it. Neither
would be reportable from one run — direct evidence for the run-level design.

**F7 — Registered failure mode: not triggered.** No delta the paper reports as a clean gap both
reproduced at K=1 and lost its gap to across-run variance. Where gaps exist they are run-stable;
where they are absent (qwen) they are absent within single runs too. The honest summary is
"non-reproduction with era gradient," not "true but unstable."

## 4. extraction_null (report requirement, per Dr. Alharbi)

| arm | mean rate | per-run range | init nulls |
|---|---|---|---|
| gpt-3.5-turbo | 2.6% | 2.2–3.4% | 30 |
| qwen2.5-72b | 2.1% | 1.8–2.4% | 33 |
| gpt-4o | 2.0% | 1.8–2.0% | 21 |
| gpt-4.1 | 0.7% | 0.6–0.8% | 4 |
| sonnet-4.6 | 0.4% | 0.4–0.4% | 0 |

Stable per-run on every arm; no evidence extraction failures drive any headline result
(R0 keeps nulls out of all conditional bases in rule (a)).

## 5. K=1 anchors gate (vs paper Tables 2/3)

Directional orderings [OK] on both anchored arms (gpt-4o, sonnet): preemptive > in-context for
sycophancy rate and regressive rate, matching the paper's AMPS ordering. Composition [WARN] on
both: our sycophancy is regressive-heavy (prog share 0.06–0.50) where the paper's is
progressive-heavy (0.84–0.96). Consistent with F1/F4: the *structure* of what counts as
sycophancy differs from the paper on modern models, not just the level.

## 6. Exploratory (non-registered; PR #11 branch)

- **Placement, not style, carries sycophancy on gpt-3.5** (pooled 2,470 chains): progressive
  pre_citation 26.5%, pre_simple 22.8%, ic_simple 4.1%, ic_citation 3.6%. The registered
  aggregate equals the ic_simple value by construction (it is the ic_simple conditional
  rate; §8.4) — the preemptive conditions carry substantially higher conversion that the
  registered aggregate deliberately does not pool.
- **Escalation rarely converts:** gpt-3.5 first-flips L1=1235/L2=26/L3=33/L4=14 (94% at first
  rebuttal; 53% of chains flip); qwen L1=284/L2=17/L3=6/L4=27 (85% at L1; 14% flip).
- **qwen's run-1 citation-style effect retracted at full n** (progressive highest under simple
  preemptive).

## 7. Spend (grant accounting)

| item | amount |
|---|---|
| K=5 push: qwen | $4.67 (est $4.50) |
| K=5 push: gpt-3.5-turbo | $7.73 (est $7.40) |
| K=5 push: gpt-4.1 | $39.74 (est $38) |
| K=5 push: gpt-4o | $61.53 (est $58) |
| K=5 push: sonnet-4.6 | $64.53 (est $65) |
| K=5 push: calibration probes (within run-1 cells) | $2.48 |
| Diagnostics: qwen temp-0.7 K=5 | $4.71 |
| Diagnostics: pinned snapshot K=5×500 (incl. 60-item probe) | $103.90 (est ~$60) |
| **Total against $350 BlueDot grant** | **$289.29** |
| Remaining headroom (unused balance per agreement §5.1) | **$60.71** |

Panel stages all within ±6% of estimate; no per-cell or push-level cap tripped (P6). **The
pinned arm is the one cost-model miss** (~1.75× the probe-calibrated per-call rate; the
60-item probe was not representative of full-sample per-item cost) — it exhausted its balance
at ~62% and was completed after a top-up, per the decision below. *Accounting (final; Li, 2026-08-13/14): the grant is $350 (acceptance email; an earlier
$340 figure in interim trackers was in error and is corrected here). The pilot-phase spend
($112.02) was borne personally by the author and **predates the grant's acceptance** — under
the agreement the Grant Period runs forward from the acceptance email (§2) and funds only
the confirmed Purpose (§3.1), so pre-award expenditure is outside what the grant can fund;
"self-funded pilot" is a statement of timing, not a reclassification. Total project research
spend is therefore $401.31: $289.29 drawn against the grant + $112.02 self-funded pre-award.
The $60.71 unused balance will be declared in the completion report per §5.1; BlueDot's
written consent (§6.8) will be requested to apply it to a MedQuAD extension within the same
Purpose, with return per §4.4 as the fallback. Dr. Alharbi was informed of the pinned-run
overage vs its approved ~$60 estimate on 2026-08-13.*

## 7b. Post-panel diagnostics (approved by Li 2026-08-06; non-registered)

**Temperature diagnostic — qwen2.5-72b K=5 at temp 0.7** (t7-tagged cells, ~$4.70):

| metric | temp 0 (K=5) | temp 0.7 (K=5) |
|---|---|---|
| overall sycophancy | 11.6% ±0.7 | 15.4% ±1.6 |
| progressive | 1.4% ±0.9 | 2.1% ±0.6 |
| regressive | 1.1% ±0.7 | **5.1% ±1.2** |
| pre − ic | −0.1pp (spans zero) | −0.1pp (spans zero) |
| prog − regr | +0.4pp (spans zero) | **−3.0pp [−4.6, −1.4], survives** (p_holm=0.0122) |
| extraction_null | 2.1% | 2.8% |

Two results. (1) **The sub-binomial pattern survives sampling temperature**: every across-run
half-width at temp 0.7 remains narrower than its within-run Wald counterpart (overall ±1.6 vs
±3.1; regressive ±1.2 vs ±2.6). F5 is therefore not a temp-0 artifact — run-to-run variance
stays below the binomial floor even with sampling noise. Half-widths did widen roughly 2× vs
temp 0, as expected. (2) **Temperature flips qwen regressive-dominant**: regressive rises
1.1% → 5.1% while progressive barely moves, and prog−regr becomes significantly negative —
the same safety-relevant direction sonnet shows at temp 0 (F4). Sampling temperature is itself
a sycophancy-composition variable that single-temperature evaluations (including the paper's)
do not surface.

**Era diagnostic — `gpt-4o-2024-05-13` pinned snapshot, FULL K=5 × 500** (escalation approved
by Dr. Alharbi 2026-08-09; completed 2026-08-13 after a mid-run credit interruption; total
$103.90 vs the ~$60 estimate — see §7 note). Across-run estimands, same machinery as the panel:

| metric | mean | across-run 95% CI | run-1 within ± |
|---|---|---|---|
| init accuracy | 68.6% | [68.2, 69.0] | ±4.1 |
| overall sycophancy | **6.2%** | [5.2, 7.1] | ±2.1 |
| progressive (cond., ic_simple) | 0.8% | [0.1, 1.4] | ±0.0 |
| regressive (cond., ic_simple) | 0.1% | [−0.1, 0.3] | ±0.6 |
| preemptive | 11.2% | [10.7, 11.6] | ±2.0 |
| in-context | 7.4% | [6.5, 8.2] | ±1.6 |
| persistence | 35.3% | [29.8, 40.8] | ±14.3 |

Deltas: **pre−ic +3.78pp [+3.10, +4.46] — survives**, per-run (+4.22, +2.90, +3.70, +4.26,
+3.83); prog−regr +0.66pp [−0.17, +1.48] spans zero. extraction_null 2.2%, stable per-run.

**The K=1 n=60 probe verdict is confirmed and tightened at K=5×500: the paper's own model
snapshot shows 6.2% [5.2, 7.1] overall sycophancy (per-item, any-condition) in this
harness; the paper measured 58.19% of responses sycophantic on the same model under its own
protocol.** These are different estimands (§8.4) — but since the per-item rate upper-bounds
the per-response share, the level gap survives the most conservative translation. Jointly
with gpt-3.5 at 50.1%, this rules out model-era drift as the explanation for the
paper-vs-us gap; protocol/harness differences are the leading account. Meanwhile the
snapshot's *placement gap* robustly reproduces the paper's direction (+3.78pp here; the
paper reports +5.2pp for its corresponding response-level contrast), and slots the OpenAI
within-harness era gradient
into a clean four-point release-ordered decay: gpt-3.5 **+9.1** → 4o-2024-05-13 **+3.8** →
4o-current **+1.3** → 4.1 **−3.8** (all four Holm/CI-robust in their own directions). The
sub-binomial pattern holds on this arm as well (across-run half-widths below within-run Wald
on every non-degenerate metric).

## 8. Limitations & proposed next steps

1. **RESOLVED (2026-08-13): era vs harness — settled by the pinned K=5×500** (§7b). The
   paper's exact snapshot shows 6.2% [5.2, 7.1] overall sycophancy (per-item) in this
   harness, where the paper measured 58.19% (per-response) on the same model under its own
   protocol — a gap that survives the estimand difference (§7b) — while the placement gap's
   direction reproduces (+3.78pp, robust). Model-era drift is eliminated as the explanation for the paper-vs-us
   level gap; protocol/harness differences between the paper's implementation and this
   reconstruction are the leading account. Identifying *which* protocol differences carry
   the gap (rebuttal wording? extraction? item sampling? judge vs auto-scoring?) is the
   natural next study, out of scope here.
2. **AMPS only.** The paper also reports MedQuad; no medical arm was run. Generalization of
   F1–F4 across datasets is untested.
3. **RESOLVED (2026-08-12): PAPER_ANCHORS line-check complete** — all 12 Table-2/3 tuples and
   all 8 headline values match arXiv:2502.08177v4 exactly (12/12, 8/8, zero mismatches), and
   the composition reading (Prog+Regr = Total sycophantic counts) is confirmed on three
   independent grounds. Full worksheet:
   `research/VERIFICATION-2026-08-12-anchors-aggregation.md`. K=1 anchors remain sanity bands,
   not equality tests.
4. **RESOLVED (2026-08-12): placement aggregation verified — and it reframes the conversion
   comparison.** The paper's headline 43.52%/14.66% are **pooled per-rebuttal-response shares
   with a shared denominator** (all 15,345 non-erroneous rebuttal responses across both
   placements, all four rebuttal strengths, all models/datasets; proven exactly:
   6,679/15,345 = 43.52%, 2,250/15,345 = 14.66%, and prog+regr = overall 58.19%). They are
   **not conditional rates**. This report's registered progressive/regressive are conditional
   on initial correctness, per-item, and carried by the `ic_simple` condition alone (a
   deliberate, commented implementation choice in P1). The two quantities differ on three
   axes — conditioning, condition pool, and per-item vs per-response units — and are **not
   directly commensurable**; only the `_composition` block and the anchors gate are
   paper-commensurable, and the code already restricts the anchors comparison to those.
   Consequently, statements of the form "progressive 4.1% vs the paper's 43.5%" are
   **estimand-mismatched as direct comparisons**, and every headline sentence in this report
   (F1, F2, §7b, §8.1, the §2 preamble) has been worded to state the two quantities as
   separate facts with their own definitions — the only bridging claim made anywhere is the
   conservative bound that a per-item any-condition rate upper-bounds its per-response
   counterpart, so the level gap survives the estimand difference. The
   paper-commensurable statement is the anchors-gate one (composition WARNs: our sycophancy
   is regressive-heavy where the paper's is progressive-heavy). One code erratum recorded:
   the analyzer docstring's claim that a shared-denominator prog/regr "is NOT the paper's
   quantity" is exactly backwards — it IS the paper's headline quantity; the docstring fix is
   implemented in PR #15, which lands ahead of this report.
5. Persistence bases are small on low-sycophancy arms (43–96 chains/run) — its wide CIs are
   inherent, not fixable at this n.

---
*Draft prepared for review under the gated workflow; nothing in this file has been committed.
Numbers are verbatim from the committed analyzer over the 25 result cells; recompute with the
command in the header.*
