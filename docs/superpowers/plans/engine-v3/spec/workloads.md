# Keep throughput and latency comparable

A forced token sequence isolates computation. A live client measures user experience. Mixing these workloads can make an optimization look faster without improving generation.

|Mode|What stays fixed|What it can establish|
|---|---|---|
|Teacher-forced replay|Identical prompt and continuation IDs, tensor layout and cache state. Run selection for diagnostics but feed the prescribed next ID.|Operator time, stage work, numerical agreement and matched throughput. Exclude these trials from service p99.|
|Fixed-length generation|Generate from the actual model. Use a declared harness-only stop mask for exactly N emitted IDs. Apply the same rule to draft, target and every competitor.|Client timing for a named synthetic length. A competitor that cannot match the stop policy belongs in a separate row.|
|Natural conversation|Same client prompt and normal stop policy. Preserve actual output length, first text, final status and delivered bytes.|Real completion behavior. Group by actual length. Report empty and single-ID outcomes separately.|
|Open load|Schedule arrivals independently of completions. Record every offered request, lag, failure and drain time.|Maximum goodput meeting all constraints. A lagging generator invalidates the trial.|

## A false pass to catch deliberately
Among 10,000 offered requests let 60 miss TTFT, another 60 miss TPOT and a different 60 miss the gap limit. Every marginal limit passes on 99.4% of requests. Only 9,820 meet all three. Joint success is 98.2%, so this profile fails the 99% gate before uncertainty is considered.

## Minimum data for one request
Keep run identity, anonymous request ID, scheduled and actual submission, first visible delta, per-fragment count and timestamp, total emitted IDs, terminal timestamp and reason. Use the client clock for differences. Keep correlated host and device spans separately.

> **Avoid test-set leakage**  
> Use validation data for quality tuning. Confirm the chosen model profile on the held-out test set once. New tuning after a failure requires fresh evaluation data. Never silently reuse reported confirmation traffic to tune the next winner.
