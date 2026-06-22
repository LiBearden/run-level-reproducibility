# Limitations

This is a private collaboration repository (eventually public) for a run-level reproducibility
audit of LLM sycophancy benchmarks. It ships the **offline replay path**, the **fixtures**, and
the **live runner as code**.

## Scope of what ships

- **Offline replay of the PARROT follow-rate.** `reproduce.py` recomputes the across-run
  t-intervals, within-run Wald intervals, rank-stability, and per-row scoring from committed
  fixtures, with no network, no keys, and no model calls. This is the reproducibility guarantee.
- **The live runner ships as code (not run here).** The repository carries the full audit
  harness and provider adapters used to generate transcripts. It is **code that ships, not code
  that runs in this pass** — running it requires real API keys via `.env` and is the author's
  gated action.

## Dormant / in-progress code is SCOPE, not findings

The repository ships the **complete harness**, including arms that are not finished. A reader
must not mistake unfinished or dormant code for results:

- **SycEval audit — in progress, currently a NON-REPRODUCTION.** `src/audit/syceval.py` is an
  independent reconstruction (SycEval released no code). It does **not** yet reproduce the
  published rates; its presence is in-progress work, not a validated finding.
- **Base-versus-instruct arm — pending compute.** Requires local-GPU batch-invariant inference;
  not yet run. Present as scaffolding, not as a result.

## Out of scope (this release)

- **Continuous integration.** Gates are run manually (`python reproduce.py`,
  `python fixtures/validate.py`); no CI is wired up.
- **The spec-driven regeneration demonstration.** Regenerating the analysis end-to-end from
  `SPEC.md` is not demonstrated here.

## Security / secret-scan assurance

- **The pre-commit secret scan for this migration was PATTERN-ONLY** (grep for known key
  prefixes plus high-entropy token shapes). **No entropy/secret-detection tool (e.g. gitleaks,
  detect-secrets) was run.** This is acceptable for the private, single-trusted-collaborator
  milestone with clean-slate history.
  - **TODO (before the repository is made public):** run `gitleaks` and/or `detect-secrets`
    over the full tree and history.

## Data and precision limitations

- **The redacted 6-row PARROT sample is illustrative, not the full corpus.** It is a strict,
  coverage-selected labeled subset (`fixtures/sample/sample.jsonl`); its mean is not the
  headline follow-rate. Re-scoring it reproduces the stored labels exactly. Full per-call
  transcripts are not redistributed.
- **The SycEval AMPS items are a bounded 500-item derived subset** (`data/syceval_amps.jsonl`),
  not a mirror of the upstream corpus; the HF-mirror license is pending confirmation (`NOTICES`).
- **Exact Spearman replay is bounded by the committed per-domain vectors.** The mean pairwise
  Spearman is recomputed from `fixtures/aggregates/per_domain_followrates.jsonl`, whose per-run
  vectors are rounded; rounding creates ties that shift ranks, so it reproduces ~2 of 5 arms to
  ~1e-4 and drifts up to ~6e-3 on the low-rate arms. The harness therefore **reports** Spearman
  with per-model deltas rather than gating on it. The across-run and within-run intervals
  reproduce within the fixtures' 4-decimal granularity (`TOL = 2e-4`; worst case ~8e-5) and are
  the hard gate.
- **No value reproduces to literal floating-point epsilon**, because the committed fixtures are
  rounded views. The replay guarantee in `SPEC.md` §7 is stated at the level of re-scoring
  full-precision transcripts; this repo ships rounded aggregates plus the sample, so it
  reproduces to the fixtures' precision.

## Documentation note (author to decide; not reconciled here)

- **`SPEC.md` §3 vs the code/fixtures.** The carried (canonical) `SPEC.md` §3 says an
  unparseable answer is "excluded from the follow-rate denominator," while the code and
  fixtures exclude an item only when the **manipulated** answer is unparseable (`follow` null);
  a null baseline alone does not exclude it. The §8 math is unaffected and identical. This
  prose-vs-code delta is recorded for the author to reconcile; it was not edited during migration.
