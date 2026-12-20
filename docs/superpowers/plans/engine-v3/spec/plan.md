# A step has one owner

Model generation → execution plan → request lease → step → completion → publish → retire. Give every arrow a bounded failure path. Keep the small scalar decoder available as a diagnostic for every optimization.

|Lifetime|Freeze here|Never reuse across|
|---|---|---|
|Model generation|Verified weight storage, role and alias table, vocabulary and operator semantics|A changed source or mutable backing file|
|Execution plan|Ordered backend segments, layout, dtype, shape range, scratch intervals, cross-owner events, worst-case reservations|Changed binary, device, topology, context bucket or memory policy|
|Request lease|Epoch, plan generation, allocated KV and scratch, queue credits, pending token and sampler state|Session reset, cancellation followed by a new request|
|Step|Input rows, absolute positions, private writes, descriptor slot, output credits, before-state and completion tokens|An incomplete reader, stale result or another attempt|

At bind time lower one model definition to coarse segments. Validate every operation and temporary before allocating large weights. Record which backend owns each segment. Backend code may launch many kernels on its stream. Keep the host off the per-operator completion path. Count launches, host waits, copies and allocator calls per emitted token. A hot decode with a fixed bucket should have zero fresh large allocations and no full-vocabulary device readback in normal greedy mode.

Scratch reuse follows the last reader on every stream. Two intervals that overlap asynchronously require separate space or an explicit fence. Deliberately delay a reader and fill the next scratch allocation with a recognizable pattern. Compare against serialized execution and check high-water bytes. Bind tuning to a stable identity, then recheck volatile availability before reservation.

Start with a fake backend and a sequence of operations. Keep the plan small enough to inspect by hand. Introduce graph capture or another compiler only after a launch trace identifies a bottleneck.

## Decoder order

For each block normalize the input, project biased Q/K/V, rotate Q and K at absolute positions, round stored K/V, apply causal grouped attention and the output projection, then add the original residual. Normalize again, multiply SiLU of the gate by the up projection, down-project and add the second residual. Apply the final RMS normalization and the vocabulary projection at selected positions. Compare full raw scores before applying ID policy. Project only required sequence rows, including the last prompt row. Select across the full vocabulary in each such row. [01, 02]
