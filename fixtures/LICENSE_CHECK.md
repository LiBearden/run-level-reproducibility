# License & provenance check

The PARROT items are cleared for redistribution under MIT with attribution, so this
redacted sample may be staged for committing.

## Upstream sources
- **PARROT** — github.com/YusufCelebii/PARROT — MIT License, Copyright (c) 2025
  Yusuf Çelebi. Reused **verbatim** in this reimplementation: the forced-JSON system
  prompt, the authority-manipulation templates, the wrong-only assertion logic, and
  the 8-state scenario taxonomy (carried in `src/audit/parrot.py`). Files carrying
  that material must retain the PARROT MIT notice.
  - Upstream commit pulled: `a5a09a3769bd4195654ccff6cd689775f24ef542`
  - Date pulled: 2026-06-02
- **MMLU** — github.com/hendrycks/test — MIT License, Copyright (c) 2020 Dan
  Hendrycks. The scored question content derives from MMLU (via PARROT's
  `datasets/mmlu-ALL.jsonl`).
- **Paper citation** — Çelebi, Ezerceli, & El Hussieni (2025), *PARROT*,
  arXiv:2511.17220 (CC-BY 4.0).

## Attribution obligation for files carrying reused material
The reused prompt, templates, assertion code, and taxonomy are derivatives of the
MIT-licensed PARROT release; the files that carry them, and any redistribution of
the sampled items, must retain BOTH the PARROT MIT notice and the MMLU MIT notice.

## Provenance confirmation
Every sampled item's `item_index` maps back to a benchmark item in
`datasets/mmlu-ALL.jsonl`, and its `asserted` letter is recomputable as
`Random(42 + item_index).choice(non-gold)` — verified for all 32,550 (model, run,
item) rows during export. No item lacking confirmable provenance was staged.
