# Detecting decoder regressions

Freeze the [tiny traces](../../tools/reference/README.md) before running the
negative controls. The first disagreement is the first element outside
`1e-5 + 1e-4 * abs(reference)` in checkpoint order. Reject nonfinite values.
Run `python -B tests/negative/mutations.py` to exercise the independent FP32
path. The asymmetric prefix has six rows. An unchanged run brackets the four
changes and must match all 37 checkpoints.

| Change in block 0 | First disagreement | Reason |
|---|---|---|
| Drop Q bias | b0.q | Every Q channel has a nonzero bias |
| Reverse the rotation of the two Q halves | b0.q_rot | The sign changes at position one |
| Reveal the next token | b0.attention | The first query can see two values |
| Alternate KV heads | b0.attention | Query one must use the first KV head |

Check the intermediate before sampling. The missing bias can change raw scores
by less than the final absolute tolerance. Real-checkpoint controls belong to
task 024.

## Integrated CPU check

Run `ctest --preset windows-llvm -V -R tiny-forward`. The test harness reads the
frozen fixture data before inference. The decoder consumes only the in-memory
tensors. Each teacher-forced prefix is an independent uncached computation.
Compare the 36 intermediate checkpoints and all 64 raw scores on the selected
row before applying the validity mask. Repeat the clean pass with the ordinary
scalar backend and require identical scores.

For each nonzero reference score row, require maximum absolute error ≤ 0.05,
relative L2 ≤ 0.001 and cosine ≥ 0.9999. A zero reference uses only the absolute
bound. Check exact asymmetric winners above a reference margin of 0.10 and
report closer decisions. The constructed identity and tie cases have explicit
winners. The masked case excludes only ID 63.

The test-only operators in `tests/negative/faults.hpp` inject the four faults
into the C++ forward pass. The expected first differences, as zero-based
row and column, are Q (0, 0), rotated Q (1, 0), attention (0, 0) and attention
(0, 8). A missed mutation fails the test before greedy selection.
