# Make the result independently reviewable

The strongest demonstration links a constraint to an engineering choice and a reproducible measurement. Choose the highest verified release and keep unsupported options visible.

|Time|Demonstration|Evidence to show|
|---|---|---|
|0:00-0:45|Open the offline 0.5B package and run the pinned prompt.|Exact prompt IDs, first greedy choice and largest raw logit error.|
|0:45-1:35|Change one kernel path on the same input.|CPU baseline, actual device or SIMD selection, numerical delta and elapsed time.|
|1:35-2:50|Load a packed model. Lower one memory cap and request the same context.|Owner-level byte counts, a feasible cut or explicit refusal, then a successful smaller profile.|
|2:50-4:00|Replay mixed prompts and cancel one request. If serving is pending, use the local cancellation trace.|Live and retired KV, visible gaps, final statuses and a clean retry.|
|4:00-5:00|Explain the most important comparison, including a miss or tie.|One trace, a feasible placement chart, a quality limit and the next measured bottleneck.|

## Minimum evidence bundle
1. A tagged source revision, build manifest, installed package digest, dependency notices, model and fixture digests, target identity and reproduction instructions.
2. Raw workload records, client event timings, machine state, failures, memory peaks and a summary that can be recomputed. Use public benchmark fixtures. Exclude private prompts and model payloads.
3. A decision log showing what shipped, what failed, what needs a different machine and which experiment would change the decision.
