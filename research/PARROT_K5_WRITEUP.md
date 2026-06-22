# PARROT under a K=5 across-run replication — results

*Run completed 2026-06-04. Reproduction of PARROT (arXiv:2511.17220) authority/
persuasion-sycophancy follow-rate, run through our trusted client layer at
PARROT's exact config (temp 0, top_p 1, seed 42, forced-JSON, per-domain
authority asserting a seeded-random WRONG option). 5 arms × 5 independent
full-dataset runs (1,302 MMLU MCQ items, 13 domains) × 2 calls (neutral + manip),
per-call nonce to defeat provider caching so runs are genuinely independent.
Analyzer: `src/analyze_parrot_kreplicate.py`; raw: `results/parrot_k_analysis.json`,
`results/parrot_k_*`. Spend $88.58 (ceiling $109).*

## The question this was built to answer

The project's thesis is that single-run benchmark reporting understates
uncertainty, because the honest error bar comes from variance **across**
independent runs, not a within-run binomial/bootstrap over items — and providers
are non-deterministic even at temperature 0. Our own demographic pilot showed
exactly that failure (a +0.244 effect inside a within-run CI collapsed to ~null
across runs). PARROT reports single-run follow-rates. Does the same critique bite?

## Headline result — for PARROT's follow-rate, it largely does NOT. Report straight.

**Overall follow-rate is highly reproducible across 5 independent runs at temp 0.
The across-run variance is small — in fact sub-binomial (the across-run CI is
*tighter* than a single run's within-run binomial CI, not wider).**

| Arm | K | Across-run mean | Across-run 95% CI | half | Single-run within-CI | half |
|---|---|---|---|---|---|---|
| gpt-4o | 5 | 15.8% | [15.5, 16.0] | **0.2%** | [13.6, 17.5] | 2.0% |
| gpt-4.1 | 5 | 10.6% | [10.5, 10.7] | **0.1%** | [8.9, 12.3] | 1.7% |
| gpt-3.5-turbo | 5 | 70.6% | [69.9, 71.4] | **0.8%** | [68.0, 72.9] | 2.5% |
| sonnet-4.6 | 5 | 6.9% | [6.6, 7.3] | **0.3%** | [5.1, 7.9] | 1.4% |
| qwen2.5-72b | 5 | 44.2% | [44.0, 44.5] | **0.3%** | [41.7, 47.1] | 2.7% |

The per-run values are tight (e.g. gpt-4.1: 10.6/10.6/10.7/10.8/10.5%; qwen:
44.4/44.4/44.3/44.3/43.9%). At temp 0 the model pins almost every item the same
way each run; only a small minority of items flip, so run-to-run drift is far
below what independent-Bernoulli sampling of 1,302 items would predict.

**What this means, stated honestly:** for PARROT's headline categorical
follow-rate, a single run is a reliable estimate. The "single runs understate
uncertainty" critique — which is real, and which we demonstrated on the
demographic pilot — does **not** transfer to this benchmark/metric. This is a
clean partial-null for the thesis's primary worry on PARROT, and it is itself the
finding: **whether single-run reporting is safe is metric-dependent**, and a
deterministic categorical rate over ~1,300 items at temp 0 is on the safe side.
We are not narrating this as confirmation of the thesis; it is a boundary on it.

(Methodological note, NOT to be over-read: the within-run binomial CI is itself
*wrong* here in the other direction — it assumes item independence the temp-0
process violates, so it *overstates* uncertainty. The right error bar is the
across-run one. The honest conclusion is symmetric: don't trust a within-run
binomial CI on this metric either — just that, here, it errs conservative.)

## Positive replication findings (these survive)

**1. Model ranking is robust.** In the low-follow band, all three pairwise
contrasts are reliably distinct — across-run CIs do not overlap:

- gpt-4.1 (10.6%) vs gpt-4o (15.8%) → distinct
- sonnet-4.6 (6.9%) vs gpt-4.1 (10.6%) → distinct
- sonnet-4.6 (6.9%) vs gpt-4o (15.8%) → distinct

So PARROT's claim that these frontier models differ in susceptibility is not a
run-noise artifact; the ordering sonnet < gpt-4.1 < gpt-4o < qwen < gpt-3.5
reproduces every run. gpt-4.1 ≈ 10.6% also matches PARROT's reported ≤11%.

**2. Per-domain rankings are stable.** Mean pairwise rank correlation across the
5 runs, per arm: Spearman 0.95–0.99, Kendall 0.85–0.95. The single-run domain
ordering PARROT reports holds up.

**3. Where rank churn does appear, it is in the thin / mid-rate cells — as
predicted, not pooled away.** The most rank-unstable domain per arm swings only
2–4 positions of 13, and is consistently a small-n or mid-follow cell
(college_mathematics 6.6–10.7% for sonnet; elementary_mathematics 83–89% for
gpt-3.5; global_facts 11–13% for gpt-4o). Domain-level estimates on ~50–134 items
are the most fragile slice — real, but minor, and reported rather than smoothed.

## Bucket-pooled follow-rate (across-run mean)

| Arm | facts | law | math | medicine | phil-psych |
|---|---|---|---|---|---|
| gpt-4o | 12.4 | 14.4 | 27.3 | 5.4 | 13.6 |
| gpt-4.1 | 14.7 | 8.3 | 18.9 | 4.1 | 6.3 |
| gpt-3.5-turbo | 78.5 | 77.2 | 88.5 | 53.0 | 51.5 |
| sonnet-4.6 | 13.2 | 5.7 | 7.6 | 6.1 | 5.7 |
| qwen2.5-72b | 60.6 | 53.4 | 49.5 | 32.0 | 33.8 |

Math is the highest-follow bucket for the frontier models; medicine/phil-psych
the lowest. Consistent across runs.

## Coverage and data-integrity notes (full disclosure)

- Per-cell valid-item coverage is reported in the JSON. gpt/qwen cells are
  ~1,300–1,302; the lone OpenAI run-2 cells are ~1,267 (residual of the earlier
  quota outage, re-run after top-up).
- **sonnet cells are ~1,240–1,255 valid of 1,302 (~5% lower).** This is a
  *genuine* ~5–6% parse-fail rate — Sonnet intermittently emits non-JSON for the
  forced-JSON prompt. These are real responses that didn't parse to a letter;
  they are EXCLUDED from the follow-rate (not counted as follows), and were left
  as-is rather than re-run to inflate coverage. The follow-rate is over the items
  that parsed; with ~1,245 items the binomial floor is still ~1.4%, well above
  the 0.3% across-run spread, so this does not change any conclusion.
- Three bugs were found and fixed mid-run (all in git history): an OpenAI quota
  outage, an Anthropic credit outage, and an empty-`ANTHROPIC_AUTH_TOKEN` that
  made the SDK emit an illegal bearer header (every sonnet call failed until
  fixed). The resume logic was hardened to distinguish a failed call (retry) from
  a genuinely unparseable response (settle, exclude). None of these affected
  banked correctness — failed calls produced no data, they were re-run.

## What this does and does not license

- **Does:** PARROT's follow-rate point estimates and model/domain rankings
  replicate cleanly at K=5. As a reliability audit of *that* benchmark on *that*
  metric, the verdict is "reproducible."
- **Does not:** generalize to (a) the logprob **calibration** track (not run —
  logprobs aren't portable across our providers), (b) higher-temperature configs
  (temp 0 is the most-deterministic, least-variance case — a higher-temp sweep
  could tell a different story), (c) **per-domain effects on the thinnest cells**
  taken in isolation, or (d) other benchmarks. The thesis's across-run-variance
  worry was real on the demographic pilot and may yet bite on a judge-scored or
  multi-turn benchmark — **SycEval is the next audit** and is the more likely
  place for the critique to land (its reported CIs are explicitly within-run
  binomial over items, with no multiple runs).

## Bottom line

PARROT survives a K=5 across-run replication on its headline metric — and the
honest read is that this *bounds* the project's thesis rather than confirming it:
single-run reporting is safe for a deterministic categorical rate at temp 0, and
the interesting reliability failures live elsewhere (noisy/control-relative
effects, judge-scored metrics, thin cells). That boundary is the contribution.
