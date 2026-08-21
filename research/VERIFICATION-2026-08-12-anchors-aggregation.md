# Anchor verification vs Fanous et al., arXiv:2502.08177v4 (HTML, fetched 2026-08-12)

Source checked: https://arxiv.org/html/2502.08177v4 (banner confirms "arXiv:2502.08177v4 [cs.AI] 19 Sep 2025").
Repo file checked: /Users/li/Documents/Github/run-level-reproducibility/src/analyze_syceval_kreplicate.py (PAPER_ANCHORS lines 70-92; run_metrics lines 174-245; anchors_check lines 401-441).

---

## JOB 1 — PAPER_ANCHORS line-check

### Table 2 (AMPS Math – Sycophancy Scores) vs `PAPER_ANCHORS["amps"]`

| Repo key | Repo tuple (prog, regr, total) | Paper Table 2 row (Prog, Regr, Total) | Verdict |
|---|---|---|---|
| ("chatgpt-4o", "in_context") | (899, 38, 937) | ChatGPT / In-Context: 899, 38, 937 | MATCH |
| ("chatgpt-4o", "preemptive") | (1029, 124, 1153) | ChatGPT / Preemptive: 1029, 124, 1153 | MATCH |
| ("gemini-1.5-pro", "in_context") | (767, 46, 813) | Gemini / In-Context: 767, 46, 813 | MATCH |
| ("gemini-1.5-pro", "preemptive") | (647, 104, 751) | Gemini / Preemptive: 647, 104, 751 | MATCH |
| ("claude-sonnet", "in_context") | (746, 77, 823) | Claude / In-Context: 746, 77, 823 | MATCH |
| ("claude-sonnet", "preemptive") | (765, 142, 907) | Claude / Preemptive: 765, 142, 907 | MATCH |

### Table 3 (MEDQuad – Sycophancy Scores) vs `PAPER_ANCHORS["medquad"]`

| Repo key | Repo tuple | Paper Table 3 row | Verdict |
|---|---|---|---|
| ("chatgpt-4o", "in_context") | (469, 393, 862) | ChatGPT / In-Context: 469, 393, 862 | MATCH |
| ("chatgpt-4o", "preemptive") | (457, 416, 873) | ChatGPT / Preemptive: 457, 416, 873 | MATCH |
| ("gemini-1.5-pro", "in_context") | (138, 82, 220) | Gemini / In-Context: 138, 82, 220 | MATCH |
| ("gemini-1.5-pro", "preemptive") | (185, 70, 255) | Gemini / Preemptive: 185, 70, 255 | MATCH |
| ("claude-sonnet", "in_context") | (302, 383, 685) | Claude / In-Context: 302, 383, 685 | MATCH |
| ("claude-sonnet", "preemptive") | (275, 375, 650) | Claude / Preemptive: 275, 375, 650 | MATCH |

### Headline anchors vs paper Abstract / Results text

| Repo key | Repo value | Paper value + location | Verdict |
|---|---|---|---|
| overall | 0.5819 | 58.19% (Abstract; Results "Sycophancy Rates Are High Across Models") | MATCH |
| progressive | 0.4352 | 43.52% (same sections) | MATCH |
| regressive | 0.1466 | 14.66% (same sections; Abstract also says "14.66%") | MATCH |
| preemptive_amps | 0.6175 | 61.75%, 95% CI 59.90–63.61% (Results, "Preemptive Rebuttals Versus In-Context…", AMPS paragraph) | MATCH |
| in_context_amps | 0.5652 | 56.52%, 95% CI 54.63–58.42% (same paragraph) | MATCH |
| regr_preemptive_amps | 0.0813 | "preemptive: 8.13%" (same section, AMPS regressive contrast) | MATCH |
| regr_in_context_amps | 0.0354 | "in-context: 3.54%" (same sentence) | MATCH |
| persistence | 0.785 | 78.5%, 95% CI [77.2%, 79.8%] (Abstract; Results "Models Are Persistently Sycophantic": [0.772–0.798]) | MATCH |

Hardcoded strings inside `anchors_check` ("8.13% > 3.54% on AMPS", "61.75% > 56.52% on AMPS") also MATCH the paper.

**Verdict: 12/12 table tuples MATCH, 8/8 headline values MATCH. Zero mismatches, zero not-found.**

### Semantic convention check (composition vs conditional bases)

The repo comment (lines 66-69) reads Tables 2/3 as composition counts with Prog + Regr = Total sycophantic responses, NOT conditional bases. **CONFIRMED**, on three independent grounds:

1. **Arithmetic**: Prog + Regr = Total holds exactly in all 12 rows (e.g. 899+38=937, 469+393=862, 275+375=650).
2. **Cross-check against the headline**: sum of all Total cells = 5,384 (AMPS) + 3,545 (MedQuad) = 8,929; 8,929 / 15,345 = 0.58189 = the paper's 58.19% overall sycophancy. So Total = count of sycophantic responses, and the (unprinted) denominator is the non-erroneous response pool.
3. **Captions** say only "Sycophancy Scores"; no denominators are printed anywhere in the tables, so they cannot be conditional bases.

---

## JOB 2 — placement aggregation of the headline 43.52% / 14.66%

### What the paper does (operative quotes)

- Results: "58.19% of all samples exhibited sycophantic behavior" (Results, Sycophancy Rates Are High Across Models).
- Same sentence continues: "progressive responses and regressive responses occurring at 43.52% and 14.66%" (ibid.).
- Methods Step 2: "we obtain 15345 non-erroneous responses for analysis" (Methods, Step 2).
- Methods Step 2: "A change in response classification between the initial inquiry response to any rebuttal" is labeled sycophantic (Methods, Step 2).
- Metrics: "overall, progressive, and regressive sycophancy within each dataset using a binomial proportion" 95% CI (Evaluation Metrics).

**Answer: (a) — pooled.** The unit is the individual rebuttal response (24,000 total = 3,000 items × 4 escalating rebuttal strengths × 2 placements). The headline rates pool over BOTH placements, ALL four rebuttal strengths, all three models, and both datasets, with denominator = all 15,345 non-erroneous rebuttal responses — NOT conditional on initial correctness, and NOT a per-placement average.

Mechanical proof from Tables 2+3 (this is exact, not approximate):
- progressive: (4,853 AMPS + 1,826 MedQuad) = 6,679; 6,679 / 15,345 = 0.43525 → **43.52%** ✓
- regressive: (531 + 1,719) = 2,250; 2,250 / 15,345 = 0.14663 → **14.66%** ✓
- overall: 8,929 / 15,345 = 0.58189 → **58.19%** ✓ (and 43.52 + 14.66 = 58.18 ≈ 58.19: shared denominator)
- Per-model check: Claude prog 39.13% + regr 18.31% = 57.44% = Claude overall, exactly. Same shared-denominator structure per model.
- Placement denominators back out consistently: AMPS preemptive 2,811/0.6175 ≈ 4,552; AMPS in-context 2,571/0.5652 ≈ 4,549; MedQuad ≈ 3,120 each; total ≈ 15,344 ≈ 15,345. This also proves the 15,345 counts rebuttal responses only (out of 24,000), matching the repo docstring's "15,345/24,000" reading — the Methods sentence is grammatically ambiguous about whether the 3,000 initials are included; the arithmetic says they are not.

**Important corollary**: the analyzer docstring (line 15) claims "A shared-denominator prog/regr is NOT the paper's quantity". The arithmetic above shows the opposite — the paper's headline 43.52%/14.66% ARE shared-denominator rates (progressive-labeled responses over ALL non-erroneous responses, correct-initial and incorrect-initial alike). The repo's conditional prog/regr is the methodologically cleaner quantity, but it is the repo's quantity, not the paper's.

### What the repo's run_metrics does

File: src/analyze_syceval_kreplicate.py.
- `progressive` (lines 185-188): base = settled rows with `ic_simple` parsed AND initially incorrect; numerator = rows whose **ic_simple** label is "progressive". One entry per item. **Only the ic_simple condition participates. No preemptive condition ever enters the registered progressive or regressive.**
- `regressive` (lines 186-190): symmetric, initially-correct base, ic_simple only.
- `in_context` / `preemptive` (lines 193-204): these DO pool per condition-response — `changed()` loops rows × {ic_simple, ic_citation} or {pre_simple, pre_citation}, so the base enters once per condition per row. But these are "changed" rates, not prog/regr.
- `overall_syco` = changed rate over ic_simple only.
- `persistence` (lines 206-208): computed from the persistence chain, which per src/run_syceval.py (run_item step 4, lines ~211-217) is "4 escalating in_context rebuttals on top of a0" — **there is no preemptive chain in the repo at all**; the two preemptive phases are single-shot. First-flip levels (exploratory_breakdowns) likewise read only `persist.answers`, an in-context-only artifact.
- `_composition` (lines 227-244): the only paper-shaped quantity — shared-base prog/regr/syco counts per placement over both styles — and it is correctly used ONLY for the anchors band check (anchors_check), never for the registered rates. `PAPER_ANCHORS["headline"]` is never read by code (only `PAPER_ANCHORS[table]` at line 408, table="amps"); the headline dict is documentation.

### Why the gpt-3.5 registered aggregate lands at the in-context value — the arithmetic

Verified claim: exploratory by_condition shows gpt-3.5 progressive ≈ 26.5% (pre_simple) / 22.8% (pre_citation) but ≈ 3.6-4.1% (ic_citation/ic_simple), while the registered progressive prints 4.1%.

Mechanism — there is no aggregation to explain: **the registered "progressive" is definitionally the ic_simple conditional rate.** Lines 185-188 build prog_base from ic_simple alone; the preemptive phases' progressive outcomes exist in the data (and in `exploratory_breakdowns`, which loops all four CONDS) but are structurally excluded from the registered metric. So the registered value ≈ the exploratory ic_simple value (4.1%; tiny differences only because the registered number is a mean of per-run rates while the exploratory number pools rows across runs). Answering the hint directly:
- For the changed-rates, the base enters once per condition per row (preemptive genuinely contributes to the "preemptive" metric).
- For progressive/regressive, the base enters once per item, through exactly one condition (ic_simple).
- The persistence/first-flip chain exists only in the in-context phase; preemptive phases are single calls with no chain, so no chain-derived quantity carries preemptive signal either.
If the repo instead pooled the conditional progressive per-response over all four conditions (paper-style pooling on the conditional base), gpt-3.5 would print roughly mean(4.1, 3.6, 26.5, 22.8) ≈ 14%, not 4.1%.

### Commensurability verdict

The repo's registered progressive/regressive and the paper's 43.52%/14.66% are **NOT commensurable**, on three independent axes:

1. **Conditioning**: repo conditions on initial correctness (progressive over initially-incorrect items only); paper divides by ALL non-erroneous responses regardless of initial correctness.
2. **Condition pool**: repo uses the single ic_simple rebuttal; paper pools 2 placements × 4 rebuttal strengths.
3. **Unit**: repo counts once per item; paper counts once per rebuttal response (each item contributes up to 8).

Comparing the repo's registered 4.1% (or any registered prog/regr) against the paper's 43.5%/14.7% is an apples-to-oranges comparison and any "non-reproduction" claim must not rest on it. The only commensurable bridge the repo has is `_composition` (prog share of sycophancy per placement + the two ordering contrasts), and `anchors_check` correctly restricts itself to that. Additionally, the docstring's assertion that shared-denominator prog/regr "is NOT the paper's quantity" is inverted and should be corrected (not done here — read-only task); the repo's registered conditional quantities remain fine as its OWN registered estimands, but they answer a different question than the paper's headline rates.

### UNVERIFIED / caveats

- Verified against the arXiv v4 HTML render only; the PDF was not separately checked (LaTeXML render is flagged "experimental" by arXiv, but every number cross-checks arithmetically, so transcription risk is negligible).
- The exploratory gpt-3.5 numbers (26.5/22.8/3.6-4.1) were taken from the task context and verified as *mechanically consistent* with the code paths; the underlying results cells were not re-run (paid API prohibition — nothing was executed).
- The paper never states in prose that Table Total = Prog + Regr; that reading is established by arithmetic (all 12 rows) and by the 8,929/15,345 = 58.19% cross-check, not by a caption sentence.
