# Run-level reproducibility audit of LLM sycophancy benchmarks

Do single-run confidence intervals understate the true uncertainty of a published LLM sycophancy
benchmark by ignoring run-to-run variance across independent executions? This repository audits
that question. **PARROT** is the positive control — its follow-rate (Çelebi, Ezerceli, & El
Hussieni, 2025; arXiv:2511.17220), measured at K = 5 independent runs per model at temperature 0
— and the headline result is **metric-dependent reliability**: for this metric the **across-run**
95% t-intervals are *tighter* than the **within-run** 95% Wald intervals (across-run half-widths
0.11–0.77 pp vs within-run 1.37–2.70 pp), so run-to-run variance is smaller than a single run's
binomial sampling uncertainty and single-run reporting does **not** understate the true
uncertainty here. This safety is specific to a near-deterministic categorical rate at temperature
0 over a large item set and does not generalize to noisier metrics, smaller item counts, or
control-relative quantities (see `SPEC.md` §12). **SycEval** is the primary target and is **in
progress** (a reconstruction that does not yet reproduce the published rates).

## Reproduce it (offline, deterministic, no keys, no network)
```bash
python reproduce.py          # recompute every headline statistic from committed fixtures; render figures
python fixtures/validate.py  # schema-validate every committed fixture record
python fixtures/syceval/validate.py  # schema-validate the SycEval fixtures
```
`reproduce.py` recomputes the across-run t-intervals, within-run Wald intervals, and mean pairwise
Spearman rank-stability from `fixtures/aggregates/`, re-scores the redacted 6-row sample against
`SPEC.md` §3, regenerates two figures into `figures/`, prints PASS/FAIL, and exits non-zero on any
hard-gate mismatch. The across-run/within-run intervals and sample re-scoring are the hard gate
(`TOL = 2e-4`, the fixtures' rounding granularity); the mean pairwise Spearman is **reported with
per-model deltas but not gated** (rounding-induced ties shift ranks). Nothing reproduces to literal
floating-point epsilon because the committed fixtures are rounded views — see `LIMITATIONS.md`.

`reproduce.py` then replays SycEval from `fixtures/syceval/` (per-item scores, unrounded
aggregates, a 6-item redacted sample; see `fixtures/syceval/EXPORT_MANIFEST.md`). It reruns the
analyzer and the probe-sensitivity code on the per-item table and gates the Table 5, 9, and 10
quantities, the per-arm rates, and the robustness reports at `SY_TOL = 1e-9`. This section needs
scipy and sympy (`uv sync --frozen`).

## Status
- **Private collaboration repository, eventually public.** Shared with the supervisor for review.
- **Replay reproduces** offline from committed fixtures (the reproducibility guarantee).
- **The live runner ships** (`src/` — multi-provider runner + adapters), as code; running it needs
  keys via `.env` (copy `.env.example`). Re-generating transcripts is not reproducible by design
  (provider nondeterminism at temperature 0 is the phenomenon under study).
- **The SycEval audit is in progress** (currently a non-reproduction).
- **The base-versus-instruct arm is pending compute** (local GPU).
See `LIMITATIONS.md` for the full scope and precision boundaries.

## Two disclosures about the fixtures
- **Manifest `cost_usd` / `n_calls`** (`fixtures/manifests/*.run_meta.json`) reflect only the
  **final resume session** for each run, not cumulative per-run totals.
- **`max_tokens = 128`** was a pilot code constant, not a manifest field; it is recorded in
  `fixtures/aggregates/metadata.json` so a re-run cannot silently change it. (It can truncate a
  long response before it emits the JSON answer — one legitimate source of an unparseable answer.)

## Collaboration
Roles, checkpoints, and the HumanLayer-gated approval workflow are in `COLLABORATION.md`; the
agent workflow and standing rules are in `CLAUDE.md` / `AGENT_RULES.md`. Research notes and design
docs (reviewed before implementation) live in `research/`.

## Attribution
Independent reimplementation reusing specific upstream material: the prompt, authority-manipulation
templates, scenario taxonomy, and wrong-only assertion logic derive from **PARROT** (MIT;
arXiv:2511.17220); the scored question content derives from **MMLU** (MIT). The **SycEval** arm is
an independent reconstruction (no code reused); its math items come from **AMPS** (`XinyaoHu/AMPS_khan`,
license pending confirmation). Notices, commit hashes, and pull dates are in [`NOTICES`](NOTICES);
see also `fixtures/LICENSE_CHECK.md`.

## How to cite
See [`CITATION.cff`](CITATION.cff) (Bearden & Alharbi). Please cite this repository and the PARROT
and SycEval papers.
