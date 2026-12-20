# Which differences are bugs?

Freeze proposed limits using separate calibration inputs before opening held-out cases. Compare the same teacher-forced prefix on all paths. A free-running sequence can diverge after a single near tie.

|Comparison|Reference|Proposed acceptance rule|
|---|---|---|
|Structure and text|Pinned bytes, roles, shapes, positions, prompt IDs and normalized output.|Exact. Invalid control input, wrong revision or malformed metadata fails before execution.|
|Scalar operators|Independent FP64 on small, well-scaled inputs.|Each absolute error ≤ 0.00001 + 0.0001 × absolute reference. Reject unexpected nonfinite values. Half-conversion fixtures compare bit patterns.|
|Storage drift|Source BF16 weights widened to FP32 with unrounded KV versus the FP16-rounded reference.|Record logit drift, top-ID changes, margins and nonfinite values separately. Review any high-margin flip before accepting the storage policy.|
|Engine fidelity|FP32 computation on the same FP16-rounded weights and KV. Compare all raw logits.|Maximum absolute error ≤ 0.05 and, on nonzero references, relative L2 ≤ 0.001 and cosine ≥ 0.9999. For a zero reference use only the absolute limit. Reject a zero result against a nonzero row.|
|Greedy choice|Apply the same valid-ID mask after raw comparison.|Exact choice for a valid reference margin above 0.10. Report all closer mismatches. Lower ID wins exact ties. Same deterministic path must repeat.|
|Cache and device|Independent values, full recomputation and cached runs, including chunked prefill.|Exact positions and lengths. Check isolated KV rounding bits from fixed FP32 inputs. Freeze layer limits on independent calibration data. Keep discrepancies for review. Apply raw-logit limits on every selected row.|

## Find the first error
Start at file identity, positions, dtype and layout. Compare projections, rotation, cache rows, attention and residuals layer by layer. Record the first operator, shape, row, backend, worst error and smallest failing prefix. A changed threshold requires a rationale and fresh held-out data.

> **Why the 0.10 margin matters**  
> With each score bounded by 0.05, two scores can move toward each other by at most 0.10. A larger gap cannot reverse under that bound. This explains the exact winner check independently of observed test errors.
