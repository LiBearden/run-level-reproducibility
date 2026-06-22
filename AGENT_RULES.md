# AI-contribution rules (standing)

These rules govern AI-assisted contributions to this repository. They are binding on any
coding agent (and any human directing one) that touches this code, and they encode the
discipline used to build and migrate this run-level sycophancy-benchmark audit.

1. **Implement only what is specified.** Build against `SPEC.md` (the authoritative,
   human-authored research-decision layer) and the task at hand. Do not invent scope.

2. **Do not invent results.** Every reported number comes only from committed fixtures
   under `fixtures/`. No figure, statistic, or claim may be fabricated or estimated.

3. **Never hardcode expected numbers to pass a check.** Recompute values from the committed
   fixtures and compare to the committed aggregates. Do not paste a target into a test or
   assertion to make it green.

4. **Every number comes only from committed fixtures.** Inputs to any recomputation are the
   committed fixture files; outputs are checked against committed fixture files.

5. **Surface failures rather than working around them.** If something does not reproduce,
   report it plainly (and, where it is a fixture-precision limit, document it). Do not
   loosen a tolerance, silence an assertion, or reshape data to manufacture a pass.

6. **Do not make research-design decisions.** Those are fixed in `SPEC.md` — operational
   definitions, the model panel, decoding parameters, seeds, metrics, and the interpretation
   rule are not the agent's to originate or alter.

7. **`fixtures/` is immutable.** The fixtures are verified, redacted, and schema-validated.
   They are carried forward unchanged; no value in `fixtures/` may be edited.

8. **The live runner ships as code, not as something the agent runs unbidden.** This repo
   contains a live API runner and provider adapters. Running it requires real keys via
   `.env` and is the author's gated action. Do not execute the runner, call any model, or
   fetch anything as part of code-maintenance or migration passes unless explicitly directed.

## Migration & secret-hygiene rules (this repo was migrated clean-slate)

9. **Clean-slate provenance.** This repository started from a fresh `git init` with a single
   initial commit; source history was not imported, grafted, or replayed.

10. **Secrets never enter the tree.** No API key, `.env`, token, raw transcript, or cost/
    usage log may enter the working tree or any commit. Scan before committing. If anything
    secret-shaped is found, STOP and report — do not auto-scrub silently.

11. **Raw data is not redistributed.** Raw transcripts and full corpora are excluded. Only
    the redacted illustrative sample (`fixtures/sample/`) and the run-metadata manifests
    (`fixtures/manifests/`, no raw content) are committed. Clean-slate history does not
    protect a future public release — anything committed persists into eventual public
    history, so do not commit anything fuller.

A usage/oversight log of AI-assisted contributions is retained; see `AI_USE.md` and
`COLLABORATION.md` (the HumanLayer audit trail is the standing log).
