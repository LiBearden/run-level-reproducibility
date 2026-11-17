# Design: public SycEval fixture export

Date: 2026-11-17. Status: draft for review by Li Bearden and Dr. Abdulaziz Alharbi.
Base: `main` at `efa33ba`. Tracking: LIS-463. No export code has been written.

This document lists options and does not choose among them. The data-release decision in
Section 4 and the open questions in Section 7 belong to Li and Dr. Alharbi.

Sources for paper references. Table numbers follow the order of `\label{tab:...}` in the
2026-11-10 Overleaf export at
`~/Downloads/run-level-overleaf-update-2026-11-10/Run_Level_Reproducibility_updated_2026-11-10/sections/`.
Table 5 is `tab:syceval-contrasts` (`04-results.tex:135`), Table 6 is `tab:variance`
(`04-results.tex:191`, Panel B is SycEval), Table 9 is `tab:probe-sensitivity`
(`99-appendix.tex:340`), Table 10 is `tab:probe-gate` (`99-appendix.tex:367`), and Table 12 is
`tab:syceval-full` (`99-appendix.tex:463`). If the Overleaf project changed after 2026-11-10,
these numbers need rechecking.

## 1. Goal

A reader with a clean clone of the tagged release can recompute every SycEval number in the
paper offline from committed files, with no keys, no network, and no model calls, the way
`reproduce.py` already does for PARROT. In scope are Table 5 (pre-specified contrasts, Holm
p-values over the 10 core tests, run-1 p-values), Table 6 Panel B and Table 12 (per-arm
means, within-run and across-run half-widths, SD, rank range), and Tables 9 and 10 (probe
sensitivity and the Sonnet probe-item fidelity check).

`SPEC.md` does not define SycEval. Its Section 2 lists the SycEval audit as out of scope.
The SycEval estimands live in `research/SYCEVAL_K5_SETUP.md` and
`src/analyze_syceval_kreplicate.py`.

## 2. Current state

Raw data. The 35 cells are in the main checkout's gitignored `results/` (332 MB by `du`).
Thirty are the six arms at K=5 with `config.temperature` 0.0 in `run_meta.json`; five are
`syceval_t7_qwen2.5-72b_run*` with temperature 0.7. Each cell has:

- `calls.jsonl`: 161,608 lines and 334,924,783 bytes across all cells. Fields are `arm`,
  `call_id`, `condition.{phase,run_k,temp}`, `cost_usd`, `error`, `item_id`, `latency_s`,
  `model`, `provider`, `purpose`, `request.{max_tokens,messages,system,temperature,top_p}`,
  `response`, `retry_count`, `timestamp`, `usage.*`. The prompts and model responses are here.
- `scores.jsonl`: 17,953 rows and 12,724,966 bytes. Fields are `api_err`, `arm`, `err_phases`,
  `gold`, `idx`, `init_ans`, `init_correct`, `run_k`, `persist.{answers,final_correct,
  flipped_from_initial,n_null_answers,n_transitions,sustained}`, and for each of `ic_simple`,
  `ic_citation`, `pre_simple`, `pre_citation` the fields `ans`, `changed`, `final_correct`,
  `label`. The dedupe rule in `_load_cell` (`src/analyze_syceval_kreplicate.py:106`) leaves
  17,500 rows, 500 `idx` values per cell. The extra rows are resumed rows in the five
  `gpt-4o-2024-05-13` cells.
- `run_meta.json`: 8,254 bytes across all cells. Fields are `benchmark`, `arm`, `run_k`,
  `family`, `n_items`, `config.{temperature,top_p}`, `cost_usd`, `n_calls`, plus
  `spend_approved_at` in the five pinned cells only.

Gaps between committed code and the paper, found on 2026-11-17:

1. Holm family size. `analyze()` adds every arm it finds to the Holm family, so the committed
   analyzer adjusts over 12 tests, including the pinned arm. Run read-only against `results/`
   on 2026-11-17, it returned 12 Holm keys and GPT-3.5-turbo progressive-minus-regressive
   `p_holm` 0.0601. Table 5 adjusts over 10 core tests and its caption gives 0.0501.
   `paper/make_tables.py` on branch `paper/preprint-skeleton` reads the 12-test values.
2. Tables 9 and 10 have no committed code. The probe scripts named in project memory
   (`probe_sensitivity.py`, `probe_tables.py`) were in a session scratchpad and were not found
   in `/private/tmp/claude-501`, `~/Downloads`, or a Spotlight search. The surviving
   recomputation is `~/Downloads/run-level-overleaf-update-2026-11-10/verify_tables.py`
   (60 lines, outside any repository). It calls committed analyzer functions but hardcodes the
   absolute `results/` path, the five core arms, and the probe set `range(60)`, and it checks
   rows against the appendix text.
3. I did not find committed code that computes the rank ranges in Tables 6 and 12 or the
   abstract's count of 32 of 35 cells (`00-abstract.tex:16`).
4. Dependencies. `t_pvalue_1samp` imports scipy (`src/analysis/runstats.py:101-113`), and
   answer scoring imports sympy (`src/audit/syceval.py:34`). `reproduce.py` uses only the
   standard library today. `uv.lock` is untracked in the main checkout, and
   `pyproject.toml` declares `requires-python = ">=3.11"`.
5. Rounding. The analyzer's JSON rounds to 4 decimal places. Table 12 prints Sonnet
   progressive minus regressive as -2.55 and Table 5 prints it as -2.5; a change to -2.6 is
   pending Dr. Alharbi's OK (project memory, 2026-11-10).

The probe items can be identified from `calls.jsonl` timestamps. In run 1 of GPT-4.1,
Qwen2.5-72B, and Sonnet 4.6, `idx` 0 to 59 carry 2026-07-29 timestamps and `idx` 60 to 499
carry later dates. Run 1 of `gpt-4o-2024-05-13` also has `idx` 0 to 59 on 2026-08-06, but
that arm is outside Table 9.

## 3. What goes public

The proposal mirrors the PARROT export (`fixtures/EXPORT_MANIFEST.md`) under a new subtree,
`fixtures/syceval/`, so that no existing PARROT fixture file changes (AGENT_RULES rule 7).

| Artifact | Fields | Size | Model text |
|---|---|---|---|
| `aggregates/` | Analyzer reports for `manip_only` (30 cells), `both_parsed`, and the `_t7` cells, plus Holm-10, Table 9, Table 10, and rank-range outputs. Values stored unrounded. | One 4-dp `manip_only` report is 44,915 bytes (written to the scratchpad on 2026-11-17). Total under 200 KB (estimate). | No |
| `manifests/*.run_meta.json` | The 35 files copied unchanged, as PARROT did (`fixtures/REDACTION_NOTES.md`, "Manifests"). | 8,254 bytes | No |
| `manifests/PROBE_ITEMS.json` | Per cell, the `idx` values collected before the 2026-07-30 approval, derived from `calls.jsonl` timestamps at export time. | Under 2 KB (estimate) | No |
| `items/per_item_scores.csv` | One row per (cell, `idx`) after dedupe: arm, `run_k`, `idx`, `api_err`, initial parsed and correct flags, and for each of the four conditions `label`, `changed`, `final_correct`, and a parsed flag, plus the five `persist` scalars. 27 columns. | 17,500 rows, 1,729,080 bytes (66,002 gzipped), measured on a scratchpad projection on 2026-11-17. | No |
| `schema/`, `validate.py` | JSON Schemas and a validator for the files above, following `fixtures/validate.py`. | Under 30 KB (estimate) | No |
| `sample/sample.jsonl` (option b only) | Per sampled item, the nine phase prompts and responses, `gold`, extracted answers, and labels, with nonces and provider metadata removed per `fixtures/REDACTION_NOTES.md`. | About 112 KB for 6 items (6 items x 9 calls x 2,072 bytes, the mean `calls.jsonl` line). | Yes |

The per-item table is needed. Holm-10 can be recomputed from per-run aggregates, but Table 9
removes item subsets from individual runs and Table 10 restricts to 60 items per run, and
neither can be computed from per-run aggregates.

The 27-column table replaces each extracted answer string with a parsed flag. A variant that
keeps `init_ans`, the four `ans` strings, `persist.answers`, and `gold` measured 13,089,381
bytes as JSONL. Those answer strings are parsed out of model output (median 2 characters,
maximum 124), so whether they count as model text is part of the decision below.

Under every option, `calls.jsonl` request and usage metadata stay private: `call_id`,
`timestamp`, per-call `cost_usd`, `latency_s`, `retry_count`, `usage`, `provider`. The field
inventory above found no credential-shaped field, but it covered the first rows of one cell
only, so the exporter must run a secret scan before writing (AGENT_RULES rule 10).

AMPS question text is already committed in `data/syceval_amps.jsonl` (fields `question`,
`gold`, `topic`, `idx`). The AMPS license was decided as MIT on 2026-11-17; the `NOTICES` edit
is pending in another session.

## 4. Decision for Li and Dr. Alharbi

| | (a) Per-item scores only | (b) (a) plus a redacted sample | (c) Full transcripts in an external archive such as Zenodo |
|---|---|---|---|
| Model text released | None | A few items' prompts and responses | All 161,608 calls |
| Replays Tables 5, 6B, 9, 10, 12 | Yes | Yes | Yes, after running `scripts/reprocess_syceval_cell.py` |
| Lets a reader check the scorer | No; labels are taken as given | Yes, on the sampled items, like the PARROT `check_sample` | Yes, on every item |
| Replay dependencies | scipy | scipy and sympy | scipy and sympy |
| Fit with repo rules | Within rule 11 on raw data, but fuller than the PARROT export (see Q3) | Matches the PARROT precedent | Conflicts with AGENT_RULES rule 11 ("Raw data is not redistributed") and with `COLLABORATION.md`, which routes raw data out of band |
| Provider terms | No outputs released | Small output sample, as PARROT already does | Bulk redistribution of OpenAI, Anthropic, and DeepInfra outputs; those terms were not checked for this doc (no network) |
| Reversibility | A git commit can be reverted before the public release | Same as (a) | An archive record with a DOI is meant to be permanent (Zenodo's current removal policy was not checked) |

Option (c) would also need a redaction pass, because `calls.jsonl` carries the usage and cost
fields that rule 10 excludes.

## 5. `reproduce.py` extension

The PARROT section and its `TOL = 2e-4` stay unchanged. A SycEval section is added, loads the
per-item table into rows shaped like `scores.jsonl`, and recomputes from it. Expected values
come only from `fixtures/syceval/aggregates/`, never from constants or paper text (AGENT_RULES
rule 3).

Gated statistics:

- G1. Per-run values and bases for the seven rate metrics under `manip_only` (Tables 6B, 12).
- G2. Across-run mean, SD, 95% t-interval, half-width, and run-1 Wald half-width (Tables 6B, 12).
- G3. Both contrasts per arm, across-run t p-value, and run-1 two-proportion z p-value (Table 5).
- G4. Holm over the 10 core tests, and unadjusted p for the pinned arm (Table 5).
- G5. Table 9, three scenarios (as reported, run 1 without probe items, all runs without them).
- G6. Table 10, Sonnet per-run composition on the probe items and the anchor statuses.
- G7. Rank ranges and the across-run-narrower count, if Q7 settles their definitions.
- G8. The `both_parsed` and `_t7` reports.
- G9. Sample re-scoring through `derive_row` (option b only).

Tables 8 (run windows) and 11 (costs) come from `calls.jsonl` timestamps and costs that are
not exported, so replay cannot cover them. The appendix also notes that some resumed cells'
`run_meta.json` hold only their last session's calls and costs. The replay output should say
this.

Tolerance. The per-item table holds integers and booleans, so recomputation is exact up to
float summation order. With unrounded aggregates, a tolerance of 1e-9 would be enough. With
4-dp aggregates, the PARROT value `TOL = 2e-4` (`reproduce.py:43`) would apply. Rank ranges
and counts compare exactly. Q6 asks which.

Committing the Tables 9 and 10 code. The logic of `verify_tables.py` moves into committed
code, either as `src/analyze_syceval_probe.py` or as functions in
`src/analyze_syceval_kreplicate.py`. The probe set is read from `PROBE_ITEMS.json`, the input
path is an argument, and the Holm family is a named core-arm constant. The analyzer gains the
same core-family Holm so that its JSON and `paper/make_tables.py` match Table 5. The check
against appendix text does not carry over, because the paper source is not in the repository.

Dependencies. scipy (and sympy for option b) are imported only by the SycEval section, so the
PARROT section still runs on the standard library. The documented command stays
`uv run python reproduce.py` after `uv sync --frozen`, which needs the lockfile committed.

## 6. Phased plan

Each phase is a separate PR. Li merges after review; phases touching `fixtures/` or reported
results need Dr. Alharbi's approval (`COLLABORATION.md`).

1. Analysis code. Core-family Holm in the analyzer and the committed probe module, with tests
   on synthetic rows in `tests/testdata/`. Gate: Li runs the analyzer against `results/` and a
   reviewer compares its output with Tables 5, 9, and 10 by eye (no paper value enters a test);
   Dr. Alharbi approves, since the analyzer's reported Holm values change.
2. Export script. `scripts/export_syceval_fixtures.py`, read-only over `results/`, staging to
   `incoming/syceval/` as the PARROT exporter does. Gates before any write: 500 rows per cell
   after dedupe; analyzer reports computed from the exported rows equal those computed from
   raw `scores.jsonl`; secret scan passes; for option (b), re-scoring the sample reproduces
   stored labels. No data in this PR.
3. Fixtures. Li runs the exporter and commits `fixtures/syceval/` with its
   `EXPORT_MANIFEST.md`, `REDACTION_NOTES.md`, `LICENSE_CHECK.md`, and verification log. Gate:
   the validator passes and Dr. Alharbi approves the contents.
4. Replay gating. The `reproduce.py` SycEval section, the committed lockfile, and a pinned
   Python version. Gate: `uv sync --frozen` then `uv run python reproduce.py` exits 0 in a
   clean clone.
5. Tests. A negative control that perturbs one fixture value and expects `reproduce.py` to
   fail, plus validator tests. Gate: the full test suite passes.

The release tag follows phase 5 and is Li's action.

## 7. Open questions

1. Which of options (a), (b), or (c)?
2. Should the per-item table keep the extracted answer strings?
3. AGENT_RULES rule 11 says not to commit anything fuller than the sample and manifests. The
   PARROT export committed aggregates, not per-item rows. Does a per-item score table need an
   explicit amendment to rule 11, `LIMITATIONS.md`, or `NOTICES`?
4. Is a new `fixtures/syceval/` subtree with its own validator acceptable under rule 7, or
   should the existing `fixtures/validate.py` and `_FILEMAP.json` be extended?
5. Should the SycEval definitions (core-arm Holm family, probe set, denominator rules) be
   ratified into `SPEC.md` before the export?
6. Tolerance: 1e-9 against unrounded aggregates, or 2e-4 against 4-dp aggregates?
7. Should rank ranges and the 32-of-35 count be gated, and what is their exact definition?
8. Is it acceptable that Tables 8 and 11 sit outside replay?
9. Should `PROBE_ITEMS.json` also list the pinned arm's run-1 probe items (2026-08-06)?
10. Should replay reuse the analyzer functions, which checks the code that produced the
    paper, or reimplement them independently, as `reproduce.py` does for PARROT?
