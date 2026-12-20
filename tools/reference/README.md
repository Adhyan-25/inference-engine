# Tiny reference outputs

Use CPython 3.13.18 on Windows x64. No third-party packages are needed. From
the repository root, run the following command to recompute all files in
memory and compare each byte with the checked-in version.

```powershell
python -B tools/reference/tiny.py
```

Use `python -B tools/reference/tiny.py --write` to replace the outputs and
manifest deliberately. Run verification in a fresh process to check a second
regeneration. The manifest pins SHA-256 digests of the four Python sources
after normalizing line endings to LF, and of the binary weights and generated
data as stored. The [fixture specification](../../docs/numerics/tiny.md)
gives the weight layout, token IDs and hand calculations.

The two implementations share only the synthetic fixtures and the file
writer. They read no engine output. Both compute split-half rotary attention
with base 1,000,000 and RMSNorm epsilon 0.000001.

* `fp64.py` evaluates the equations with Python doubles and `math.fsum`.
  It preserves the full rotated keys and projected values.
* `fp32.py` rounds the weights, rotated keys and projected values to binary16.
  It widens them before use. It rounds each product and running sum separately
  to FP32, accumulating in increasing channel order before adding bias.
  Transcendental functions use Python's math library with results rounded to
  FP32. Optional first-block mutations are disabled during generation.

Before accepting the asymmetric traces, the generator checks normalization,
rotation, causal visibility, query grouping, the two identity blocks, final
normalization, every raw identity-family logit and the three valid winners.
For the masked trace, ID 63 retains the highest raw score.

## File layout

Under `tests/fixtures/golden/`, each `<case>.<precision>.txt` file contains 37
ASCII lines. A line gives the checkpoint name, the total float count, then
the decimal values with up to 17 significant digits, separated by spaces.
Each token contributes one contiguous row, with heads concatenated in order.
Divide the count by the number of prefix tokens to obtain the column count.
`logits` includes all 64 columns per token before any filtering.

For each block, compare `k_rot` against `k_store` and `v` against `v_store` to
isolate storage rounding. The FP64 pairs agree exactly. In the matched trace,
the stored checkpoints hold widened binary16 values. `rounding.txt` gives
13 standalone conversions, each with eight hexadecimal digits for the FP32
input bits and four for the expected binary16 bits. These cover signed zero,
subnormals, the first normal, ties around one and the largest finite half.
