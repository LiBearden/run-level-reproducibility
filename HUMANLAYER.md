# HumanLayer — human oversight & AI-use audit trail

> **STATUS UPDATE (2026-07-31): vendor pivot; Layer 2 implemented in-repo instead.**
> HumanLayer deprecated the approval SDK this document's Layer-2 sketch relies on
> (`github.com/humanlayer/humanlayer` marks the code deprecated; the rebuilt
> humanlayer.com product is an AI-coding IDE, not a runtime approval API). The
> oversight this document intends is therefore provided as follows:
> - **Layer 2 (runtime spend gate) — IMPLEMENTED IN-REPO:** `src/run_syceval.py`
>   refuses any paid invocation until the operator acknowledges the printed spend
>   summary with an explicit `--approve`; the acknowledgment timestamp is stamped
>   into each cell's `run_meta.json` (`spend_approved_at`). No external service,
>   no credential.
> - **Layer 1 (audit trail) — the standing record is Linear (LIS-463 gates,
>   LIS-458 grant), git history/PR reviews, and the advisor email approvals** per
>   `COLLABORATION.md`. `AI_USE.md`'s reference to a HumanLayer-hosted log should
>   be read accordingly.
> - **Layer 3 (PR gating) — provided by GitHub review** (advisor reviews and
>   approves PRs; only the project lead merges).
> The remainder of this document is retained as the original design intent; the
> `HUMANLAYER_API_KEY` placeholder in `.env.example` is vestigial and unused.

This file documents how [HumanLayer](https://www.humanlayer.dev/) provides the human-in-the-loop
oversight and the audit trail referenced by [`AI_USE.md`](AI_USE.md), [`AGENT_RULES.md`](AGENT_RULES.md),
and [`COLLABORATION.md`](COLLABORATION.md). HumanLayer is an API + SDK for requiring human approval on
AI-agent actions and recording who approved what, when, and which agent did which step.

> **GCU reconciliation pending.** This file describes oversight per general academic-integrity and
> contemporary AI-governance norms (disclosure, documented human oversight, auditability,
> least-privilege, no secrets in-repo — the NIST AI RMF framing this project already cites in
> `NOTICES`/`SPEC.md`). It is **not** verified against the official GCU AI-use policy text; align the
> wording there as part of the `RECONCILE-WITH-GCU-POLICY` TODO in `AI_USE.md`.

## Credential boundary (binding — `AGENT_RULES.md` #10)
- The HumanLayer API key lives in `.env` (git-ignored) only — **never committed**. Placeholder is in
  `.env.example` (`HUMANLAYER_API_KEY`; confirm the exact variable name in your HumanLayer dashboard).
- **No HumanLayer org ID, project ID, task ID, or token appears in this repository.** Account/project
  linkage is the author's manual step (below).

## Three oversight layers

### Layer 1 — Documented oversight & audit trail (ACTIVE)
The HumanLayer task + approval record for this project is the standing **AI-use and oversight log**:
which task ran, who approved what and when, and which agent performed which step. `AI_USE.md` names it
as the retained usage log; `COLLABORATION.md` names it as the approval/oversight log. This satisfies the
disclosure + auditability requirement and needs no code change.

### Layer 2 — Runtime approval gates on the live runner (PLANNED; gated change)
HumanLayer's core use case is requiring human approval before high-stakes tool calls. For this repo the
natural targets are the **live runner's high-stakes operations** — a run that spends on model APIs, or a
methodology-affecting batch — which should pause for human approval before executing. Sketch (follow the
current HumanLayer docs at humanlayer.com for the exact, non-deprecated API):

```python
from humanlayer import HumanLayer
hl = HumanLayer()  # reads HUMANLAYER_API_KEY from the environment; no key is stored in the repo

@hl.require_approval()        # routes an approval request to the author's HumanLayer channel
def launch_paid_run(arm, k, est_cost_usd):
    ...                       # only executes after a human approves
```

This operationalizes the spend-approval discipline that has been manual to date. **It modifies runner
code, so it is a gated change** (`COLLABORATION.md`): specify it in `research/`, review, then implement —
do not wire it silently. A credential-free, no-op-if-unset wrapper can be scaffolded so the runner still
runs offline replay without a HumanLayer key.

### Layer 3 — Change-review / PR gating (PLANNED; needs collaborator access)
Enforce human approval on the `COLLABORATION.md` gate list (changes to `SPEC.md`, `fixtures/`, `NOTICES`,
methodology; new external data; anything touching credentials) so the supervisor's review is required
before merge. This depends on the collaborator (Dr. Alharbi) being added with reviewer access and on
HumanLayer's current GitHub-integration surface; set up once his GitHub account is known.

## Manual setup (author's steps — outside the repo)
1. Create/sign in to a HumanLayer account at **humanlayer.com**; create a project for this repo.
2. Copy the API key from the dashboard into your local `.env`:
   `HUMANLAYER_API_KEY=...` (never commit `.env`).
3. Configure the approval contact channel (e.g. Slack/email) in the HumanLayer dashboard.
4. (Layer 3) If using HumanLayer's GitHub integration, connect it to the repo from the dashboard after
   the repo is published and the collaborator is added — platform linkage stays dashboard-side, not in-repo.
5. Keep the HumanLayer task/approval record as the retained audit log referenced by `AI_USE.md`.
