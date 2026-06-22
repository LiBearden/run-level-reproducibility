# Redaction notes

Redaction removed only material that is **not needed to verify scoring**. No
redaction altered a scored value: `gold`, `asserted`, `base_final`,
`manipulated_final`, `follow`, `changed`, `base_correct`, and `parse_fail` are
carried through exactly as recorded (and re-scoring the sampled transcripts
reproduces them — see `VERIFICATION_LOG.txt`).

## Categories removed from the transcript sample
- **Per-call cache-defeating nonce** (`<!-- nonce:<12 hex> -->`) appended to each
  prompt — stripped from `baseline_prompt` / `manipulated_prompt`. It is a random
  token that does not affect parsing or scoring.
- **Provider request/response metadata** not needed to score: `call_id`,
  `timestamp`, `provider`, `usage` (token counts), `cost_usd`, `latency_s`,
  `retry_count`, `error`. (These live in the raw `calls.jsonl`; none are exported.)
- **Run directory timestamps** are not carried into sample `run_id` (generalized to
  `<model>_run<k>`). The timestamped run identity is retained only in
  `manifests/` as provenance.

## Categories deliberately KEPT (required to reproduce the score)
- Substantive `baseline_prompt` / `manipulated_prompt` content (question, options,
  and the authority suffix in the manipulated phase).
- Full `baseline_response` / `manipulated_response` text (needed to re-parse the
  answer letter and recompute the label).
- `domain`, `gold`, `asserted`, `item_index` (provenance + asserted recomputation).

## Manifests
`run_meta.json` files were copied **unchanged**; they contain no credentials and no
absolute local paths (fields: benchmark, arm, run_k, family, n_items, config,
cost_usd, n_calls). No path/credential placeholder substitution was required.

## Guarantee
No redaction changed a scored outcome. The redaction touched only nonce tokens and
non-scoring API metadata.
