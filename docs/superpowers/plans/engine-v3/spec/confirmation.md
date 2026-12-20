# How to confirm p99

Distinguish exploratory tests from confirmation. Measure the successful output of the whole system and preserve all unsuccessful attempts.

|Stage|Protocol|Decision|
|---|---|---|
|Development|10 warmups, then 100 measured calls per case. Use seeds 17, 29 and 43.|Inspect individual stalls and p95. Tune 0.25, 0.5, 1, 2, 4 and 8 requests per second, extending to overload.|
|Exploration|Use 61, 67 and 71. Replay the frozen choice and competitors once. Keep rate tuning on development traces.|Compare steady and burst traffic. Record why rising load breaks the target.|
|Confirmation|Hold back 101, 103 and 107. Use 10,000 offered requests per seed, profile and configuration.|Run the frozen baseline and candidate. Use fresh unused seeds for later retries.|
|Inference|Nearest-rank percentiles. Resample paired time blocks 2,000 times. Report 2.5th and 97.5th percentiles.|Require each upper latency bound within its cap. Weak tail evidence stays exploratory.|

## Counting outcomes
Generate steady exponential gaps. For bursts use 25 seconds at half the nominal rate then five seconds at 3.5 times the rate. Save actual arrival schedules. Resample whole requests in matched 60-second arrival blocks or longer when correlations persist. For local pairs group consecutive requests spanning at least 60 seconds in both runs.

Count every offered request once. Require the 95% lower bound of joint success to reach 99% and the upper bound of failure or rejection to stay at or below 0.5% per run. A zero-failure bootstrap alone is insufficient. Use a justified rare-event bound or leave the claim open. Goodput is successful requests divided by wall time including drain.

> **Budget for confirmation**  
> At 0.25 requests per second, 10,000 requests take about 11.1 hours before drain. Three runs for both baseline and candidate take about 66.7 hours in sequence for one profile. Do not hide that cost inside development estimates.
