# Can placement prediction beat a table?

If the experiment times every candidate, a simple lookup can choose the best observed one. Beating only a maximum-layer rule would leave that alternative unanswered.

|Policy|Permitted information|What would make it useful|
|---|---|---|
|A. Maximum layers|Memory-feasible cuts and the same calibration traces as B and C. Tune workers and chunk size at the largest suffix.|A small and predictable policy wins when moving weights to the GPU hides the CPU bottleneck.|
|B. Direct lookup|For each calibrated workload, retain the feasible row with the lowest p95 longest pause after TTFT and TPOT screening.|Gives the strongest measured simple alternative without a timing model.|
|C. Stage predictor|Use the same traces to estimate CPU, copy, GPU and flush dependencies. Keep fit and evaluation separate.|Predicts an advantageous cut when the workload mix changes or stage contention matters.|

## Freeze the decision before looking at final outcomes
1. Give all three policies the same 18-candidate grid and 100 calls per feasible row. Full coverage costs at most 1,800 calibration calls shared by the policies. Use the same prompt IDs, power mode, order balancing and overlap setting.
2. Choose the stronger of A and B on a separate development split by the same screening rule. Break a tie toward A. Record both finalists, their complete settings and the comparison against C. Never choose the comparator from confirmation results.
3. Report both simple results. For the primary comparison use the preselected one. If it chooses the same configuration as C, call a tie. Otherwise apply task 090 with paired confirmation traces. Predeclare TTFT and TPOT screening thresholds, ties and infeasibility handling. Compare conditional on an identical valid workload.
4. For a separate generalization study, withhold one workload bucket entirely. Give the lookup a declared nearest-bucket fallback. Require a new memory check for every policy. Score prediction error on that withheld bucket.

> **What to ship**  
> Keep the simpler eligible policy if the primary test misses or the evidence is inconclusive. If none pass, report no eligible policy. Separately publish the feasible memory frontier, calibration cost, peak bytes, longest pauses and a trace explaining the choice.
