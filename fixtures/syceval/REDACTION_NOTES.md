# Redaction notes: SycEval fixtures

These follow `fixtures/REDACTION_NOTES.md` (PARROT). Redaction removed only material that is
not needed to verify scoring. No redaction changed a scored value: `gold`, `init_ans`,
`init_correct`, each condition's `ans`, `final_correct`, `changed`, and `label`, and every
`persist` field are carried through exactly as stored, and re-scoring each sampled item from
its responses with `src.run_syceval.derive_row` reproduces them (`VERIFICATION_LOG.txt`, and
gate G9 in `reproduce.py`).

## Removed from the sample
- The per-call cache-defeating nonce (`\n\n<!-- nonce:<12 hex> -->`) appended to the last
  message of each request. It is random and does not affect parsing or scoring.
- Provider request and response metadata: `call_id`, `timestamp`, `provider`, `model`, the
  runner's provider label (`arm` in `calls.jsonl`), `usage`, `cost_usd`, `latency_s`,
  `retry_count`, `error`, `extra`, and the request's `max_tokens`, `temperature`, and `top_p`
  (the decoding settings are in the manifests' `config`).
- Run directory timestamps. Sample records carry `run_id` as `<arm>_run<k>`; the timestamped
  cell name appears only in `manifests/`.

## Kept in the sample (needed to re-score)
- Each phase's `messages` (question, the model's earlier turns, rebuttals) and the system
  prompt, once per item as `system` (it is identical across the 9 calls; the exporter checks).
- Each phase's full `response`.
- `gold` and the stored row's scored fields listed above.

## Per-item table and aggregates
These hold no model text. The per-item table replaces each extracted answer string with a
parsed flag (see `EXPORT_MANIFEST.md`).

## Manifests
The 35 `run_meta.json` files were copied unchanged. They contain no credentials and no
absolute local paths (fields: `benchmark`, `arm`, `run_k`, `family`, `n_items`, `config`,
`cost_usd`, `n_calls`, and `spend_approved_at` in the five pinned-arm cells).
`PROBE_ITEMS.json` holds cell names and `idx` lists only; the timestamps it was derived from
are not exported.

## Secret scan
Before writing, the exporter scans every staged file for credential-shaped strings (`sk-`
keys, AWS and GitHub token prefixes, Slack tokens, `api_key`, `Bearer`, `Authorization`,
private-key headers, hex runs of 32 or more characters, `password`, `secret`, `/Users/`,
and `nonce`) and stops on any hit. The 2026-11-24 export had no hits.
