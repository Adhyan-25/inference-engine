# Diagnose the limiting resource before optimizing

Treat these as proposed experiments. Collect end-to-end latency on normal builds and counters on separate diagnostic runs. Keep one trace with the largest unexplained stall. Freeze the working set, clocks policy, worker count, precision, context and token schedule. Distinguish useful data volume from traffic measured at a particular cache or memory interface.

|Suspected limit|Matched experiment|Decision|
|---|---|---|
|Decode reads or unpack|Stream codes only, unpack only, then packed matvec with a rotating weight set beyond cache. Repeat at 1, 2 and 4 rows.|If bandwidth is saturated, improve reuse or byte count. If unpack dominates, inspect vector tails, register pressure and scale locality.|
|Prompt compute|128 rows through all seven projections, then add attention, normalization and transfers. Compare tiled and single-row paths.|Optimize the measured dominant stage. Keep tiles only if TTFT falls at the same memory cap.|
|Attention|Hold weights fixed. Sweep cached length and KV heads with a constant query count. Count bytes, cache misses and reduction time.|Compare tiled attention and paged gathers. Report any extra reads from expanding grouped heads.|
|Host and device boundary|Trace empty submission, ID return, wait, copy and compute on the same request. Alternate serial and two-buffer prefill.|Overlap independent prompt chunks only. A later decode depends on the previous selected token. Keep serial when contention dominates.|
|Launch overhead|Compare eager, fused and captured decode at identical batch buckets. Include capture, misses, memory and teardown.|Require a positive saving after setup amortization. A faster kernel with slower client latency stays experimental.|

## Sanity checks for 7B

For W4 group 64, the 11 CPU blocks contain 1,362,121,728 bytes of stored parameters. A single FP32 residual crossing the split is 3,584 × 4 = 14,336 bytes. At 192 attended positions a single ideal K/V scan in these blocks touches 4,325,376 bytes, regardless of a 4,096-position reservation. Report actual attended positions each step. Measure synchronization separately from transfer bandwidth.

128 × 11 × 233,046,016 × 2 = 656,257,581,056 useful projection operations. A six-second budget implies about 109.4 GFLOP/s before any other serialized work. Confirm a miss from the end-to-end critical path. A standalone panel is an early warning.

For a single stage compare useful operations divided by measured sustained throughput with actual bytes divided by measured sustained bandwidth. Take the larger as a diagnostic estimate. These measured rates are workload-dependent. If an estimate beats or trails observation unexpectedly, reconcile units, cache reuse, clocks, overlap and the denominator before concluding anything. Never add independent stage p99s. [25, 26]
