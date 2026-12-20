# Example schedules

These are illustrative assignments for future authorized work. No task has passed yet. For planning-only work ask for decisions, hazards and proposed tests. Keep repository changes within the user's scope.

## First task and first parallel work

- 001 has no dependencies. Sol core at medium effort defines six proposed CPU target rows and separate accelerator evidence. The parent reviews the scope. A single parent may complete this straightforward decision directly.
- 002 follows 001. 003 follows 002. Keep the work sequential until checked arithmetic and view ownership are settled.
- After 003, use the following independent wave when authorized. With only three free slots, run the first three and queue the optional fourth.

|Task|Worker|Exclusive responsibility|Reviewer|
|---|---|---|---|
|004|Astra design, high|Private module ownership and failure contract|Separate Astra review, high|
|013|Sol validation, medium|Tiny shapes, tie and asymmetric fixture definition|Parent|
|017|Sol core, high|Scalar rounding and floating-point contract|Astra review, high|
|187 on screen|Sol validation, high|Independent memory-floor calculation only|Astra review, high|

Use separate worker instances or queue the two validation tasks. Do not overlap assignments in the same writable file. Start 014 when 013 clears. Start 163 when 004 clears. Task 019 waits for 004, 014 and 017. Task 161 waits for both 016 and 023. Never treat route order as proof that a predecessor passed.

## Six subagents require room for the parent too

Six simultaneous children require seven total slots when the parent counts. With four total slots, assign up to three children at once. For example, first assign Sol core, Sol device and Sol validation. Once their work is handed back and those slots are available, assign the remaining roles only if their inputs are ready.

An established project may have six independent needs across objective branches. Assign Luna to reconcile the latest approved archive inventory, Sol core to a scalar bug, Sol device to one isolated kernel measurement, Sol validation to a fixture derived from the mathematical contract, Astra design to a separate unresolved ownership decision and Astra review to a previously completed proposal from another author. Each requires ready inputs and its own output. If two use the same measurement host, serialize their timed regions. A reviewer waits for an actual artifact instead of shadowing the writer.

## CUDA graphs with prefix reuse

Open [the combination route](../routes/graphs-prefix.json). The provider is CUDA. At 181 require 108 plus 165. Repeat 097, 098, 099 and 108 on the selected CUDA service. Task 109 now follows 181 on this route. Evaluate prefix reuse through 112 and graph replay through 116 as independent branches on the same profile. Serialize both timing runs.

At 174 require 108, 112 and 116, including device-matched 112 evidence. Sol validation at high effort tests the complete combination. Astra review at high effort checks eviction during replay, stale leases, cancellation, inactive lanes and the actual hardware record. A CPU prefix run cannot close this gate. HIP evidence remains on its own route.
