# How the repository grows

Extend the folders in folders.md as the first tests land. Keep the public session interface and one decoder. Let the planner choose physical layouts and device owners before accepting work.

|Proposed location|Consumes|Owns and produces|
|---|---|---|
|src/core/quant/|Core numeric types|Canonical W8 and W4 formats, checked group counts, rounding and reference unpacking.|
|tools/convert/ and src/store/mapped/|Format rules, store and platform|Offline conversion, immutable files and lifetime-bound mapped or buffered views.|
|src/backends/|Kernel contract, core formats|Separate cpu/simd/, cuda/, hip/ and triton/ implementations. Each declares layouts, scratch and completion.|
|src/runtime/placement/|Capabilities, approved layouts, measured costs|A frozen plan with block ownership, transfer edges and per-pool reservations. No request-time model migration.|
|src/runtime/cache/ and scheduler/|Plan, logical token ranges and backend events|Page leases, prefix identity, deadlines, admission and execution batches. The runtime owns commit.|
|src/runtime/speculative/|Sampling, decoder and cache transaction|Private verification suffix, proposal state and the accepted prefix. The runtime commit owner publishes tokens on behalf of the scheduler.|
|src/distributed/|Backend transport adapters and ordered step descriptions|Rank membership, collectives, stage messages, a single leader and fail-stop group teardown.|
|apps/server/ and src/service/|Public API, router and private batch adapter|Transport, bounded streams, routing and terminal responses. The decoder never imports network code.|
|benchmarks/ and tests/|Installed APIs and separately built probes|Replays, raw events, differential tests, hardware records and release evidence.|

> **Boundary that survives all three phases**  
> A step carries request ID, epoch, plan generation, step number, absolute positions and writable ranges. Every owner supplies a completion record. Only matching successful records may advance cache length and sampler state.
