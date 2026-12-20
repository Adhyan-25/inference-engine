# Working with agents

**Default to the smallest team that can finish and verify the work.** The parent owns scope, scheduling, shared decisions and final reporting. The user permits up to six subagents. Available runtime slots may reduce that ceiling. A task assignment is a recommendation for who does the work. It never authorizes implementation, external publication or a hardware claim.

## 1. Load the right context

|Situation|Open first|Then open only if needed|
|---|---|---|
|Resume the plan|[handoff.json](handoff.json) → selected route → next task|Listed references for that task|
|Choose a new objective|One row of [routes.tsv](routes.tsv) → corresponding route|[ROADMAP.md](ROADMAP.md) for a phase-level decision|
|Known task ID|Its `tasks/NNN.json`|Files named by `read`, plus the single missing prerequisite summary|
|Find a task by name|Search [index.tsv](index.tsv) for one term|Matching task JSON|
|Plan multiple assignments|Selected route and ready task JSON files|Filter [agents/assignments.tsv](agents/assignments.tsv) by those IDs|
|Check a release or performance claim|[EVIDENCE.md](EVIDENCE.md), exact record and task|Specific raw event or source line needed to reproduce it|
|Resolve an engineering dispute|Relevant task and one conflicting contract|One referenced entry of [sources.jsonl](sources.jsonl) or one finding in [REVIEW.md](REVIEW.md)|

A worker receives a task ID and a scoped brief. If the parent supplies a profile, dependencies and task ID, skip this guide on worker startup. Skip the global indexes, other routes, old master plans and unrelated source trees. Start with the listed one to four references and named fixture cases. Expand only to answer a specific unresolved question. The task JSON owns the assignment. The TSV mirrors it for lookup.

## 2. Match model and effort to risk

Use [agents/team.json](agents/team.json) for the preferred model IDs. Check availability once per session. Respect the current user's model choices and runtime restrictions. If a preferred model is unavailable, use the permitted session model with the same brief and preserve independent review. Report a substitution when it affects confidence or the user requested an exact model.

|Role|Usual effort|Work to assign|
|---|---|---|
|Luna support|Low or medium|Extract pinned values, inventory fixtures, check an index, collect evidence, draft an existing decision. Escalate ambiguous behavior.|
|Sol core|Medium, high for ownership or precision|C++ build, scalar decoder, tokenizer, loading, CPU runtime, streaming and session integration.|
|Sol device|High|SIMD, CUDA, HIP, Triton, packed kernels, graph mechanics, transport and measurement. One active timing owner per rig.|
|Sol validation|Medium or high|Independent numerical reference, negative tests, workload design, traces and reproduction. Keep expected values independent of product helpers.|
|Astra design|High|Settle cross-module contracts, ambiguous lifetimes, rollback, statistical validity or distributed failure semantics. Return a decision and a falsifying test.|
|Astra review|High, xhigh on designated critical cases|Challenge an exact proposal independently. Stay read-only. Never review your own design or expected answers.|

**Effort rule.** Use low for mechanical work with a known answer, medium for bounded work with explicit acceptance, high for coupled invariants or difficult diagnosis, and xhigh for the designated cross-owner or probability reviews. Start at the task's stated effort. Escalate a specific unresolved question after a failed control, contradictory evidence or two unsuccessful attempts. Reduce scope before increasing effort. Avoid maximum-effort defaults.

## 3. Dispatch only ready work

1. Fix the mode and profile. For this handoff the mode is planning only. A later explicit implementation request changes the mode for the requested scope.
2. Pick the earliest unresolved ID. Combine its `requires`, route `also_requires` and matching `requires_by_provider`. Deduplicate. Require evidence for the same scope, including `repeat_on_provider` checks at the named gate. An unrelated platform pass leaves that dependency open.
3. For parallel work, find additional IDs with all prerequisites satisfied. Independent analysis may proceed on a stated assumption in planning mode. Never promote assumed prerequisites to completed evidence.
4. For new assignments take the minimum of six minus already active children, available child slots and useful independent assignments. Do not nest delegation. With four total slots including the parent, use up to three children and queue the rest. Reuse a worker for a related follow-up. Release idle slots. Keep a short ledger of child ID, task, mode, owned paths, occupied hardware, pending review and status. Check current capacity again before dispatch.
5. Give each child one [brief](agents/BRIEF.md), one deliverable and an exclusive write boundary. Use a fresh context with direct paths when supported. The parent owns shared manifests, task status, route changes and integration. A worker that needs a shared edit proposes it to the parent. Only one benchmark process controls the measured hardware at a time.
6. The parent works on a separate ready item or reviews returned evidence. If dependencies fail, stop only the affected branch. Keep valid work and record the blocker. Avoid repeatedly asking workers for status.

## 4. Review, integrate and hand off

The task's `assignment.reviewer` is the review route. `parent` means an inline check by the coordinator. For named reviewers request a fresh independent review when the proposal is ready. Preserve a review slot or queue the review after a writer finishes. Never use an author as their own independent reviewer. An unresolved high-risk question goes to Astra with the smallest failing example.

Reuse one independent reviewer for a small group of related, ready proposals when the assumptions and scope match. Keep one verdict per task. Never defer a blocking review past a dependent task, or have a reviewer check their own work. Assignments describe responsibilities, so a list of 187 tasks does not require 187 agent launches.

Use [agents/REVIEW.md](agents/REVIEW.md) for the review procedure. The parent resolves findings, verifies only the affected integration boundaries and records what actually passed. Failed controls stay visible. A changed assumption reopens dependent conclusions. Return a brief handoff with route, profile, completed evidence IDs, pending review, blocker and next eligible task. Leave planned checks distinct from executed checks.

## 5. Start this project

Start with [001](tasks/001.json) on [tiny](routes/tiny.json). The parent can handle this single planning decision inline. Once 003 has evidence, 004, 013 and 017 are independent on the tiny route. If the memory screen is also in scope, 187 can run separately. Use [the worked schedules](agents/WAVES.md) for exact roles, checks and a combined CUDA example.
