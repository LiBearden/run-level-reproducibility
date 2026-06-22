# PARROT pilot — redacted reproducibility fixtures (staging)

Staged from the private working repo for the public reproducibility repo. Every
value traces to a committed artifact; nothing here was invented or altered. See
`../SPEC.md` for the operational definitions and `EXPORT_MANIFEST.md` for the
full export report.

Layout:
- `aggregates/` — the replay-gate numbers (per-run, per-model, per-domain,
  rank-stability, separability) + `metadata.json`. Typed, one record per
  model-run (per-run) / per model (summary), schema-validatable.
- `manifests/` — the 25 run manifests (`run_meta.json`), copied unchanged.
- `sample/` — a small, coverage-selected, redacted transcript sample
  (`sample.jsonl`) + `RECONCILIATION.md` + `SELECTION.md`.
- `schema/` — JSON Schemas; `validate.py` checks everything against them.
- `REDACTION_NOTES.md`, `LICENSE_CHECK.md`, `VERIFICATION_LOG.txt`.

Verify offline (no network, no keys): `python incoming/validate.py`
