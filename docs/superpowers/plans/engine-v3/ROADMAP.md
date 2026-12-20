# Architecture and delivery plan

The objective is a fast local decoder with a portable CPU implementation, a separately qualified CUDA path, and a credible experimental path to larger systems. The first platform is a constrained 4 GB CUDA device plus its host. Every support claim names the tested OS, architecture, compiler, driver, device, memory envelope and workload.

## Runtime responsibilities

|Layer|Produces|Constraint|
|---|---|---|
|Public API, CLI, local service|Request options, owned events and terminal status|No vendor types or tokenizer internals in public headers. Streaming stays bounded.|
|Platform, store, text|Capabilities, verified weight views, exact IDs|Distinguish build host from process target. One immutable identity for every loaded generation.|
|Decoder and planner|Operation order, selected rows, ownership, layouts and scratch intervals|One decoder for scalar, SIMD, GPU and hybrid plans. Eligibility and memory checks precede dispatch.|
|Backends and transport|Custom kernels, ordered transfers, fences and diagnostic counters|Each owner retains its buffers until every consumer completes. No silent device transition.|
|Session, pages and scheduler|Capacity credits, request epochs, tentative writes and commit decisions|One commit owner. Bounded service admission, cancellation and delivery.|
|Independent verification|Golden arrays, workload manifests, raw events and promotion decisions|Existing engines run as external comparisons only. Keep oracle and product code independent.|

Follow the [folder map](spec/folders.md), [import boundaries](spec/imports.md), [later modules](spec/extensions.md) and [execution plan](spec/plan.md). Use [milestones.json](milestones.json) for membership. The route order resolves cross-milestone prerequisites, including analysis and calibration tasks pulled forward.

## Phase I · correct local inference

|Milestone|Deliverable and gate|Route or goal|
|---|---|---|
|M0|C++20 build split, checked views, platform probes, ABI and fake-provider failures. Keep the tiny path independent of native tokenizer builds.|001–008, 163|
|M1|Frozen text IDs, independent small and real oracles, manifest validation and negative controls.|text, 162|
|M2|Scalar FP32 compute with FP16-rounded weights and KV. Compare full raw scores before ID filtering.|tiny → checkpoint|
|M3|Bounded offline generation, contiguous KV, chunked prefill, streaming, timing and recovery.|cpu-candidate|
|M4|Custom CUDA projections, normalization, rotary, attention, KV and device selection with forced execution.|044|
|M5|Installed-package conformance, quality, measurements and rollback. Repeat per supported target.|cpu-release → cuda-release|

The CPU artifact can ship independently. Full Phase I needs both CPU and CUDA evidence. Native x86-64 and ARM64 reports support an architecture-level demonstration. Each OS and architecture pair still needs its own report.

## Phase II · efficient local execution

|Milestone|Deliverable and gate|Route or goal|
|---|---|---|
|M6|Independent W8/W4 pack and read paths, scalar execution, validation quality and tied-head policy.|060|
|M7|CPU dispatch, vector tails, workers, packed CUDA, sustained performance and early capacity screen.|screen, packed-cpu, packed-cuda|
|M8|Bounded converter, mapped and buffered readers, generation stability, 7B verification and quality.|edge → mapped-7b|
|M9|Two-owner admission, small-model proof, measured 7B boundary, transactional commit and overlap ablation.|capacity, split-small → hybrid|
|M10|Calibrated comparison with direct lookup and maximum suffix. Reserve fresh data for confirmation and final quality.|placement or no-fit|

Run the cheap [screen](routes/screen.json) before obtaining large assets. Budget failure ends that profile with a recorded reason. If it fits analytically, repeat using real padded bytes before committing memory. A changed context, group width or host becomes a separate study. Capture a negative result if direct lookup wins. The portfolio deliverable is a reproducible memory frontier, trace and decision.

## Phase III · service and optional experiments

|Milestone|Deliverable and gate|Route or goal|
|---|---|---|
|M11|Transactional paged KV and tiled attention. Compressed KV has an independent quality profile.|pages, kv-int8|
|M12|Single-owner eager service, static pilot, mixed batches, isolation, deadline scheduling and per-client backpressure.|service, cuda-service|
|M13|Exact immutable prefix hits and lease-safe CUDA graphs. Each can be evaluated alone.|prefix, graphs, graphs-prefix|
|M14|Prompt proposals, rollback, exact stochastic correction and optional learned draft.|spec-greedy, spec-sampling, spec-learned|
|M15|Membership, ordered collectives, replicas, watchdog and protocol simulation.|rank-sim, replicas|
|M16|Whole-group tensor partitioning, pipeline cuts and topology comparison.|tensor, pipeline, multi-cuda|
|M17|Independent compiled kernels and AMD execution. Retest communication on the actual stack.|triton, hip, multi-amd|
|M18|Load generator, overload testing, combined profiles, rollback, regression and p99 proof.|reliability, tail|
|M19|Artifact-specific support record, architecture handbook, reproducible reports and demonstration.|release|

Start eager CPU serving after CPU qualification. The 7B study, lab hardware and optional acceleration tracks are independent of that baseline. For a feature release merge its route with release and apply [the evidence rules](EVIDENCE.md). Use [the latency contract](spec/latency.md) for proposed targets.

## Resource decisions

Estimate in measured work per route. Log time separately for work on the engine, porting, waiting for hardware, running benchmarks and reviewing evidence. Re-estimate after 161, the installed tokenizer, 052, 068 and the first real multi-device trace. Earlier schedule estimates predate the added tests. At 0.25 arrivals/s the baseline and candidate together need approximately 66.7 hours before drain for three 10,000-request runs per configuration on a single rig. Budget this per traffic profile.

When hardware is unavailable, complete the synthetic, CPU, mapping and protocol work that remains eligible. Keep the real-device evidence open. The [demonstration plan](spec/demo.md) adapts to the highest verified milestone.
