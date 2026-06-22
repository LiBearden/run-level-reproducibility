# research/ — notes & design docs (review before implementation)

This directory holds research notes and design documents that humans and agents comment on
**before** implementation. It is the "design doc with review" stage of the gated workflow in
[`../CLAUDE.md`](../CLAUDE.md).

## Convention
- **One document per decision or investigation.** Use a short, dated, descriptive filename.
- **Design docs precede code.** Non-trivial changes get a design doc here first, reviewed per
  [`../COLLABORATION.md`](../COLLABORATION.md) (Dr. Alharbi reviews/approves research artifacts,
  design docs, and any change to `SPEC.md`/`fixtures/`/methodology). The project lead merges
  only after review.
- **Reviews happen in-repo.** Comments via PR review or inline annotations; resolve each open
  thread before the corresponding implementation is merged.
- **Research decisions are the author's** and are ratified into [`../SPEC.md`](../SPEC.md). These
  notes inform `SPEC.md`; they do not override it.

## Seed documents
- `PARROT_K5_WRITEUP.md` — the PARROT K=5 across-run replication result (the positive control).
- `SYCEVAL_K5_SETUP.md` — the SycEval audit setup and pre-registration (primary target, in progress).
