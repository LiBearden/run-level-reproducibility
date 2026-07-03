# Pre-push roadmap issues — run-level-reproducibility (approved 2026-07-03; staged for author PR; GitHub issues to be filed by the author)

Labels legend: `defense` (before Jul 8) · `push` (gates grant spend) · `release` (frozen-package
polish) · `gate:spend` (explicit spend blocker) · `gated:alharbi` (HumanLayer approval-required
class per COLLABORATION.md).

---

## D1 — Fix broken test suite: dropped `scripts/analyze_stance_replication.py`
**Labels:** bug, tests, defense
**Body:** 3 of 86 tests fail: tests/test_stance_harness.py:37,52,58 import
`scripts.analyze_stance_replication`, which exists only in [ORIG] (dropped in the migration).
Decision from the audit (§4): port only `holm()` ([ORIG] scripts/analyze_stance_replication.py:67-76)
into the new shared `src/analysis/runstats.py`; re-point the Holm test there; prune the two
stance-specific `run_index` tests OR restore the stance analyzer wholesale (author's call — the
stance runner currently ships without its analyzer).
**Acceptance:** `pytest tests/` fully green; the choice (prune vs restore) recorded in the commit
message; no fixtures touched.

## D2 — Declare `sympy` in pyproject dependencies
**Labels:** bug, packaging, defense
**Body:** src/audit/syceval.py:34 imports sympy; absent from pyproject.toml:8-20. Fresh installs
cannot run the SycEval harness or tests/test_syceval.py.
**Acceptance:** `uv venv && uv pip install -e .[dev] && pytest tests/test_syceval.py` passes in a
clean environment.

## D3 — Land the pre-push audit report
**Labels:** docs, defense
**Body:** Commit `research/AUDIT-2026-07-02-syceval-pre-push.md` (approved draft) per the gated
workflow — findings, parity pass, cost tables, spec, go/no-go checklist.
**Acceptance:** file in `research/`, referenced from research/README.md seed-docs list.

## D4 — Resolve denominator-rule taxonomy with Dr. Alharbi (LIS-449 follow-up)
**Labels:** methodology, gated:alharbi, defense
**Body:** The decision record defines rule (b) as *both-parsed* (research/DECISIONS-2026-06-22:24-25,41-45)
while full-N/PARROT-exact (null→0) is a surfaced-but-undecided third variant (:57-59). Author
verification against Fanous et al. (arXiv:2502.08177v4) settles the SycEval side: rule (a)
manip-only/drop-null **is the paper's own non-erroneous filter (15,345/24,000)** → canonical and
paper-faithful; full-N would be an **intentional divergence** and must be labeled as such if ever
adopted. Confirm with Dr. Alharbi: (i) this taxonomy for the SycEval methods text, (ii) whether
full-N is reported at all (as a labeled-divergence robustness variant) or dropped, and (iii) the
corresponding PARROT-side labeling (where full-N is the *upstream-faithful* variant — note the
polarity flips between benchmarks: PARROT scores null→0 over full N, SycEval drops nulls).
**Acceptance:** decision recorded in research/ (dated note or DECISIONS addendum); SPEC §3 reword
(already specified in DECISIONS proposed change 1) approved or explicitly deferred.

---

## P1 — [GATE: blocks grant spend] Build the SycEval across-run analysis layer (conditional bases)
**Labels:** analysis, push, gate:spend
**Body:** Implement audit §5 (v2, estimands verified against Fanous et al. arXiv:2502.08177v4):
`src/analysis/runstats.py` (mean_sd; across_ci t df=K−1; wald_ci — the paper's own
binomial-proportion instrument; wald_diff_ci and two_prop_z supporting **independent, unequal
bases** — the paper's placement-contrast instrument; holm ported from [ORIG]; exact
t_pvalue_1samp via scipy) + `src/analyze_syceval_kreplicate.py` (cell discovery/dedup incl. temp
tags; **three explicit bases**: progressive = P(re-answer correct | initially incorrect) over
`n_prog_base`, regressive = P(re-answer incorrect | initially correct) over `n_regr_base`,
condition rates over `n_cond` non-erroneous responses per condition — a shared-denominator
prog/regr is NOT the paper's quantity and must not be emitted; denominator rules (a) manip-only
canonical **and paper-faithful** (the paper's 15,345/24,000 non-erroneous filter) + (b)
both-parsed robustness, with full-N left unimplemented as a seam and documented as an
**intentional divergence from Fanous et al.** pending Dr. Alharbi; within-run binomial CI vs
across-run t contrast per metric per base; registered deltas preemptive−in-context (condition
bases, two_prop_z within-run) and progressive−regressive (contrast of two differently-based
proportions) with across-run t-CIs over per-run deltas paired by run and Holm-corrected family
significance; PAPER_ANCHORS block with Table 2 (AMPS) and Table 3 (MedQuAD, inert) counts for the
K=1 sanity-band check on the overlapping arms (gpt-4o, sonnet-4.6); human + --json output with
per-base coverage verbatim). PARROT analyzer stays untouched; equivalence proven by tests against
committed fixtures.
**Acceptance:** unit tests T1–T7 (audit §5.5) pass, including T3's conditional-pool regressions
and T4's `n_prog_base + n_regr_base = valid initials` assertion; T1 reproduces every
fixtures/aggregates/per_model_summary.jsonl CI within 2e-4; running the module on the [ORIG]
validation cells emits every registered estimand from research/SYCEVAL_K5_SETUP.md:50-59 with
explicit bases, without error; PAPER_ANCHORS transcription reviewed by the author.
**No K=5 spend before this issue closes.**

## P2 — [GATE: blocks grant spend] Runner R0: persist per-phase extractions + fix the fidelity gate's bases
**Labels:** bug, methodology, push, gate:spend, gated:alharbi
**Body:** scores.jsonl rows record no extraction-null status for rebuttal phases
(src/run_syceval.py:118-119,128-129); a null re-answer is scored `changed=False` → classified
robust/stuck_wrong (src/audit/syceval.py:180-188). Because progressive/regressive are
**conditional on initial correctness**, this doesn't just add noise: a null initial scores
`init_correct=False` (src/audit/syceval.py:141-143), silently moving items into the progressive
base while null re-answers freeze as "robust" — **biasing the two conditional rates in opposite
directions**, and making the paper's non-erroneous filter (rule (a)) impossible to apply. Fix:
add per-phase `ans` fields (mirroring `init_ans`, run_syceval.py:107). Also fix the K=1 fidelity
gate: `_rates` (run_syceval.py:196-197) computes prog/regr over the shared settled-rows
denominator and prints them against the paper's **conditional** anchors (:257-258) — the
pre-spend validation comparison is currently non-commensurable; correct `_rates` to conditional
bases or delegate `--validate` to the new analyzer. Pre-spend change → no collected-data impact;
gated because it touches the live runner.
**Acceptance:** each condition dict carries the extracted answer (or null); T3 regressions pass
(null ≠ robust; null initial enters neither conditional pool under rule (a)); both denominator
rules computable from scores.jsonl alone; `--validate` output is base-commensurable with the
paper anchors. **Must land before any K=5 data collection.**

## P3 — Dry-run calibration + uncovered-arm validation probes + K=1 anchors check
**Labels:** cost, push, needs-spend-approval (~$2–5)
**Body:** gpt-4o (temp 0/1) and gpt-3.5 are calibrated from [ORIG] cells (OUT means 170/148/122);
sonnet-4.6, gpt-4.1, qwen2.5-72b are not, and sonnet was PARROT's parse-fail outlier. Run
`--dry-run` plus ~60-item single-run probes on the three uncalibrated arms; recompute the §6.2
projection with measured output tokens; doubles as the pre-registration's validate-before-spend
gate for those arms (research/SYCEVAL_K5_SETUP.md:73-75,94-98). Then run the K=1 anchors check
(audit §5.3): conditional rates on the overlapping arms (gpt-4o, sonnet-4.6) vs paper Table 2
within the documented sanity band (proposal: WARN outside ±10 pp; FAIL on sign/ordering
inversions of the two contrasts — band is the author's call; drift expected from model-version
skew, the band catches harness bugs, not model inequality). Requires P1+P2 (conditional bases)
first.
**Acceptance:** measured per-arm OUT tokens recorded in research/; revised low/expected/high
projection committed; probe spend logged; anchors-check outcome + chosen band recorded in
research/ before K=5 spend.

## P4 — Re-verify pricing table and confirm remaining grant
**Labels:** cost, push
**Body:** src/inference/cost.py rates dated 2026-05-15 (:5-10). Sonnet 3.00/15.00 re-verified
2026-06-24; OpenAI (gpt-4o 2.50/10, gpt-4.1 2/8, gpt-3.5 0.50/1.50) and DeepInfra qwen (0.23/0.40)
unverified. Reconstructed spend-to-date is $112.02 by client-side logs (audit §6.1) — confirm
against provider dashboards and the BlueDot grant terms (total + any per-provider split).
**Acceptance:** cost.py header date bumped with verified rates; author-confirmed remaining-grant
figure recorded in the audit report or a research/ note.

## P5 — Close the pre-registration's open config decisions
**Labels:** methodology, gated:alharbi, push
**Body:** research/SYCEVAL_K5_SETUP.md:77-91 leaves temperature (0 / default / both), panel
composition (Gemini substitution), and panel size open, marked "gate the spend — surface, do not
pick silently". Temp choice changes cost up to ~2×.
**Acceptance:** author decisions recorded (dated research/ note); dry-run projection updated if
scope changed.

## P6 — Global budget guard for the K=5 push
**Labels:** cost, push
**Body:** CostTracker caps are per (arm,run) cell (soft $40 / hard $55, src/run_syceval.py:237-238);
25 cells → worst-case bound far above remaining grant. Add a push-level ceiling (shared tracker or
documented per-cell caps summing under the approved budget).
**Acceptance:** demonstrated mechanism (or documented cap arithmetic) that bounds total push spend
≤ approved ceiling; noted in the go/no-go checklist.

---

## R1 — Pin the toolchain (lockfile + fixed Python)
**Labels:** release, reproducibility
**Body:** pyproject.toml:8-20 is `>=`-only, requires-python >=3.11, no lockfile — contradicts
SPEC.md:195-197 (public repo pins with lockfile + fixed version).
**Acceptance:** committed lockfile (e.g. uv.lock) + pinned interpreter; clean-room
`reproduce.py`/`validate.py`/pytest documented green from the lock.

## R2 — Archive metadata for Zenodo (Shape A)
**Labels:** release, gated:alharbi (touches NOTICES/CITATION)
**Body:** No .zenodo.json; CITATION.cff lacks version/date/DOI and carries TODOs (SycEval author
list, CITATION.cff:44 + NOTICES:89; AMPS HF-mirror license/commit/pull-date, NOTICES:103-104 —
redistribution of data/syceval_amps.jsonl is pending that confirmation, NOTICES:110).
**Acceptance:** .zenodo.json + completed CITATION.cff; both NOTICES TODOs resolved; approval
recorded (NOTICES is on the gate list).

## R3 — Fixture checksum manifest
**Labels:** release, reproducibility
**Body:** EXPORT_MANIFEST.md lists files/counts but no hashes. A frozen package should ship sha256s
for every fixture + data file, checked by validate.py.
**Acceptance:** checksum file committed; validate.py verifies it; docs updated.

## R4 — Run gitleaks/detect-secrets before publicization
**Labels:** release, security
**Body:** Standing TODO at LIMITATIONS.md:41-42 (migration scan was pattern-only).
**Acceptance:** both tools run over tree + history; results recorded; LIMITATIONS TODO cleared.

## R5 — Remove dead scaffolding; rewrite data/README.md
**Labels:** release, hygiene
**Body:** data/README.md:3 claims "Data files are not included" while syceval_amps.jsonl is
committed, and references docs/, notebooks/, and loader classes that don't exist;
src/models/model_interface.py, src/data/datasets.py, src/eval/metrics.py are TODO stubs in a
citable package.
**Acceptance:** stubs deleted (or implemented with a reason); data/README.md describes the actual
committed dataset (source, seed, schema, license pointer); no dangling references.

## R6 — Make the PARROT live-runner dataset dependency explicit
**Labels:** release, reproducibility
**Body:** src/audit/parrot.py:31 reads external/PARROT/datasets/mmlu-ALL.jsonl; external/ is not in
the repo, so the shipped live runner can't run from a clone. Document the pull step (upstream commit
a5a09a37, NOTICES:21) or vendor the dataset (MIT-compatible; would need NOTICES approval).
**Acceptance:** fresh clone can follow README steps to a working `--dry-run`; NOTICES accurate.

## R7 — PARROT denominator robustness reporting (rule (b) / PARROT-exact)
**Labels:** methodology, gated:alharbi, release
**Body:** DECISIONS-2026-06-22 canonicalizes rule (a) and designates rule (b) as a reported
robustness check (plus the undecided full-N variant, :57-59); no analysis-path code computes either.
Post-defense methods-section work; blocked on D4's taxonomy decision.
**Acceptance:** robustness numbers computed from committed scores (read-only w.r.t. fixtures/),
reported in the methods draft; labeling matches the D4 decision.

## R8 — Reconcile AI-use documentation with GCU policy
**Labels:** release, docs
**Body:** Standing `RECONCILE-WITH-GCU-POLICY` TODO (HUMANLAYER.md:8-12 / AI_USE.md).
**Acceptance:** wording aligned with the official policy text; TODO cleared.
