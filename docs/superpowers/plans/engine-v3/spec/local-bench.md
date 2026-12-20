# Measure what the client receives

Use the same host’s CPU run as a reference. Match model, token stream, precision and resources except for the named intervention. Record the difference under test.

|Workload|Protocol|Measurements|
|---|---|---|
|Cold startup|Five fresh processes. Record OS file-cache state if known.|Startup, model ready, first visible text, peak host and device memory.|
|Warm development|10 warmups and 100 attempts per case. Use 128 input IDs and 64 outputs. Also run the project’s 32, 128, 512, 1,024 and 3,968 inputs with 128 outputs where admitted.|Median, p95 and worst TTFT, TPOT and longest visible pause per request. Split prefill, decode and time waiting on the consumer.|
|Capacity|Run 3,968 + 128 once before timing. Test 4,095 + 1 and 4,095 + 2 separately.|Admission decision, maximum position, peak bytes, clean release and rejection reason.|
|External baseline|Use a separate benchmark process. Alternate order. Record unavoidable mismatches.|Report a speedup only for comparable runs. Never call an external engine inside product kernels or the oracle.|

## Metric definitions
Use one client monotonic clock. TTFT runs from local submission to first nonempty text. Also log first committed ID. TPOT is time between first and last delivered IDs divided by the number of intervals. IDs in one fragment share a timestamp. Report one-token and empty results separately. Measure gaps between successive nonempty fragments. Report decode rate as subsequent IDs per elapsed decode second.

Use actual generation with a declared stop mask for fixed lengths. Keep prescribed-ID replay and natural generation separate as in workloads.md. Log every attempt, timeout, rejected request and error. Save benchmark fixture IDs, per-event timestamps, build and model digests, hardware, thread count, power state, chunk size and precision. Profile separately.

> **No p99 claim from 100 requests**  
> To claim a service target, use the project’s confirmation protocol. Freeze the candidate and limits, run three fresh seeds of 10,000 offered requests each per profile, include all outcomes and report 95% time-block intervals and joint success.
