# CLAUDE.md — project context & gated workflow

## What this repo is
A run-level reproducibility audit of published LLM **sycophancy** benchmarks. The question:
do single-run confidence intervals understate a benchmark's true uncertainty by ignoring
run-to-run variance across independent executions? **PARROT** is the positive control
(reproduced; across-run CIs tighter than within-run Wald). **SycEval** is the primary target
(K = 5 runs complete on five core arms; the published rates and the Qwen2.5-72B placement gap
did not reproduce; see `research/RESULTS-2026-08-06-syceval-k5-across-run.md` and the paper).
The repo also ships the **live runner** used to
generate transcripts. Authoritative research design is in `SPEC.md`.

## Standing rules (binding)
Follow [`AGENT_RULES.md`](AGENT_RULES.md) at all times: implement only what is specified;
invent no results; never hardcode expected numbers; `fixtures/` is immutable; surface failures;
make no research-design decisions (those live in `SPEC.md`); the live runner is code that ships,
not code to run unbidden; secrets never enter the tree.

## Gated workflow (research artifacts and design docs are reviewed BEFORE implementation)
1. **Clarify** — resolve ambiguous requirements with the author before acting.
2. **Research** — write findings/notes into `research/` for human + agent comment.
3. **Design doc with review** — non-trivial changes get a short design doc in `research/`,
   reviewed (see `COLLABORATION.md`) before code is written.
4. **Phased plan** — break the work into reviewable phases with explicit gates.
5. **Implement** — only after the design doc / plan is approved.

## Approval-required (HumanLayer gate) — see `COLLABORATION.md`
Changes to `SPEC.md`, `fixtures/`, `NOTICES`, methodology, anything affecting reported results,
introduction of new external data, or anything touching credentials require approval. Only the
project lead merges/pushes.

## Reproduce / validate (offline, no keys, no network)
- `python reproduce.py` — recompute every headline statistic from committed fixtures; render figures.
- `python fixtures/validate.py` — schema-validate every committed fixture record.

## Layout
`SPEC.md` (research design) · `src/` (live runner, adapters, PARROT + SycEval audit, analyzer) ·
`fixtures/` (immutable verified aggregates, manifests, schema, validator, redacted sample) ·
`reproduce.py` + `figures/` (offline replay) · `research/` (notes & design docs) · `tests/` ·
`data/syceval_amps.jsonl` (bounded SycEval sample). Attribution in `NOTICES`; cite via `CITATION.cff`.
