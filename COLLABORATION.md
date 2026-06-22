# Collaboration — roles, checkpoints, and oversight

This is a private collaboration repository (eventually public), shared with one collaborator.
Roles map to the confirmed CRediT terms.

## Roles
- **Li Bearden** — project lead, **first author**, corresponding author. **Sole merger/pusher.**
  Approves implementation. Performs all repository-administration actions (publishing, access
  grants, pushes, remote creation).
- **Dr. Abdulaziz Alharbi** — senior author, supervisor. **Reviewer / approver** on research
  artifacts, design docs, and any change to `SPEC.md`, `fixtures/`, `NOTICES`, or methodology.
  Does **not** drive agents and does **not** merge.

## Approval-required gate (HumanLayer)
The following require explicit approval before they land:
- any change to `SPEC.md`, `fixtures/`, `NOTICES`, or methodology;
- anything affecting reported results;
- introduction of new external data;
- anything touching credentials.

## Workflow checkpoints
Per `CLAUDE.md`: clarify → research → **design doc with review** → phased plan → implement.
Research artifacts and design docs live in `research/` and are reviewed before implementation.
The author merges only after review/approval.

## Oversight & AI-use log
The **HumanLayer audit trail** — the task, who approved what and when, and which agent performed
which step — is the standing AI-use and oversight log referenced by `AI_USE.md`. No HumanLayer
credentials, organization IDs, or project IDs are stored in this repository; platform linkage is
the author's manual step.

## Out of band
Full raw data (transcripts / corpora) is **not** in this repo (see `LIMITATIONS.md` / `NOTICES`).
It is shared with Dr. Alharbi out-of-band via the gated channel, not via this repository.
