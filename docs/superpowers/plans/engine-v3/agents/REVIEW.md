# Independent review · one task, one scope

A reviewer receives the task ID, route and profile, exact proposal or changed paths, relevant raw result IDs and the question to decide. Work read-only. A reviewer who wrote the proposal or its expected answers hands review to another agent. With no independent slot, queue the check and leave it pending.

1. **Reconstruct the contract.** Read `tasks/NNN.json`. State the acceptance criterion in one sentence. Resolve only the relevant entries in `read`. Check the parent-supplied direct, route and provider prerequisites. Request the single missing record if needed.
2. **Seek a falsifier.** Work out one expected value, boundary or event ordering independently before relying on the author's result. Use the row below. Inspect the failing control alongside a passing control. A shared helper can hide the same bug on both paths.
3. **Trace the claim.** Identify the exact build, hardware, profile and fixture. Match the result to the claim. For planning-only review check assumptions and whether the proposed test can actually fail. Keep all implementation results open.
4. **Report a decision.** Use `clear`, `revise` or `blocked`. Each finding includes severity, task ID, file or evidence locator, failure trigger, consequence and smallest recheck. Lead with the strongest issue. If clear, state the largest residual risk.

|Area|One decisive challenge|
|---|---|
|Model and math|Change one rotation pair, wrong group or storage rounding. Locate the first disagreeing tensor. Check exact winner only under the specified margin.|
|Memory and mapping|Subtract one byte from one owner, force a double reservation or change backing bytes during a delayed read. Reconcile live and retired space.|
|Runtime and scheduling|Cancel immediately before commit. Resubmit the ID and inject an old completion. Block one client while another has a deadline.|
|GPU and distributed|Force the named backend. Check kernel counts, stale page references, collective order and a rank lost after decision but before acknowledgment.|
|Quality and speculation|Check held-out separation and exact target count. Compare the joint probability of complete paths including stops.|
|Performance and release|Recompute one number from offered requests with rejects and drain. Confirm matching artifact, precision and workload. A changed binary needs new evidence.|

**Severity.** P0 invalidates correctness, isolation, capacity, data integrity or a claim. P1 compromises a documented goal or omits a required test. P2 is a bounded improvement. Block the affected acceptance for P0 or an unmet required check. Avoid unrelated redesign.

**Recheck.** The owner corrects the issue and returns only the delta and updated evidence. Recheck the failed invariant and adjacent controls. Invalidate affected downstream evidence by identity. Two unresolved attempts trigger a narrow Astra design question. A cleared plan is still a plan.
