# The latency contract

These are proposed warm targets. Freeze the limits before confirmation. An exploratory timing does not establish a service-level objective.

|Profile and token counts|p99 TTFT|p99 TPOT|p99 max gap|
|---|---|---|---|
|0.5B local, 128 in and 64 out|750 ms|50 ms|90 ms|
|0.5B local, 1,024 in and 128 out|4,000 ms|65 ms|110 ms|
|7B hybrid, 128 in and 64 out|6,000 ms|250 ms|400 ms|
|7B lab, 512 in and 128 out|750 ms|45 ms|80 ms|

## What the client measures
1. Time to first token (TTFT) ends at the first nonempty text. Start at submission for local interaction or the scheduled arrival for open loads. Include queue time. Record first committed ID separately.
2. Time per output token (TPOT) is elapsed time from first to last delivered ID divided by the number of subsequent IDs. Timestamp all IDs in one delivery together. Record natural stops and empty results separately. A one-token TPOT is undefined.
3. Find each request’s longest interval between nonempty deliveries. Compute p99 across those maxima. Record a single delivery as zero subsequent wait and report its frequency. Also record first-to-final time and time to terminal status.
4. For fixed output, set the deadline to the TTFT allowance plus one TPOT allowance per subsequent token plus 250 ms for finalization. Count success only when all three limits, valid output length and the terminal deadline hold.

> **Test the measurement itself**  
> If 64 tokens arrive in four groups of 16 separated by 300 ms, TPOT is 900 divided by 63, about 14.3 ms. The maximum visible gap is still 300 ms. This fails the short local gap limit even if first text was fast.

Open-load claims must name offered rate, arrival pattern, profile and active limit. Local interactive trials use one outstanding request. The four proposed limits are design goals. A hardware profile may miss all four.
