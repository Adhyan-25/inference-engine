# Reproduce the Qwen2.5-0.5B numerical reference

Use the [verified local checkpoint](../../assets/README.md) and the Windows
x64 CPython 3.13.18 environment recorded in
[the manifest](../../../tests/fixtures/qwen/manifest.json). Run these commands
from the repository root. The installation step requires the pinned wheels.
Generation works offline and never reads engine output.

```powershell
uv pip install --no-deps --target build/qwen-oracle --python 3.13.18 numpy==2.2.6 threadpoolctl==3.6.0
$env:PYTHONPATH = 'build/qwen-oracle'
python -B tools/reference/qwen/test_oracle.py -v
python -B tools/reference/qwen/freeze.py
python -B tools/reference/qwen/freeze.py
```

Each invocation runs both precision modes in one process, sets native worker
counts to one before loading NumPy and checks the actual thread pool. The
oracle operates on arrays with elementwise arithmetic and sequential sums.
It uses no BLAS matrix products or framework model calls. It reads the
checkpoint directly, verifies its SHA-256 on the open file, loads one tensor
at a time and visits the tied output weights in 4,096-row blocks.

The default command verifies the environment, inputs and source files before
writing the local arrays, then compares their identities against the tracked
manifest. Only a deliberate `--freeze` replaces that manifest. After a change
run the default check again in a new process. A storage flip with either
margin above 0.10 stops generation for review.

## Inputs and rounding

[Inputs](../../../tests/fixtures/qwen/inputs.json) are fixed teacher-forced
token IDs. The raw and chat Hello sequences come from the pinned text
fixtures. The 17-token sequence uses the same tokenizer without special
tokens. Raw and uneven are calibration cases. Chat is held out. No selected
ID feeds back into a later row. Each sequence starts at position zero and
attends only within its own prefix.

* Both modes widen BF16 exactly by placing its bits in the upper half of an
  FP32 word. The source mode leaves all weights and KV in FP32. The stored
  mode converts every weight, gain and bias to FP16 nearest-even then widens
  it to FP32. It makes the same round trip on rotated keys and biased,
  unrotated values before attention. Queries remain FP32.
* FP32 linear products and sums round separately in increasing channel order.
  Add projection biases after reduction. RMSNorm sums FP32 squares, divides
  by 896, adds FP32 epsilon 1e-6, and multiplies by the FP32 reciprocal square
  root before the learned gain.
* RoPE pairs channel i with i+32. Round the double-precision inverse
  frequency 1,000,000^(-2i/64) to FP32, multiply by the absolute position in
  FP32, evaluate sine and cosine in double precision, and narrow each to
  FP32 before rotation.
* Each of two KV heads serves seven consecutive query heads. Divide raw
  FP32 scores by eight, exclude future keys and subtract the row maximum.
  Evaluate exponentials for softmax and SiLU in double precision, then
  narrow to FP32. Products, cumulative sums, divisions and residuals round
  in FP32. Sum attention contributions in increasing position order.

## Reading a trace

`build/qwen-references/{source,stored}/index.json` records the shape and
SHA-256 of each headerless little-endian row-major FP32 array. The tracked
manifest pins each index separately. Verify an index against the manifest
and then the desired file against that index before consuming a row.
For example, `stored/chat/b12.k_store.f32` holds 30 rows of 128 floats.
Each prompt has its embedding, all checkpoints from layers 0, 12 and 23,
the final normalization and the last raw row of 151,936 logits. The file
`uneven/logits.p8.f32` also saves the row for the first nine tokens.

Drift is the maximum absolute difference over all raw logits per selected
row. Only the top-two calculation filters IDs. It admits 0 through 151643
and 151645 and resolves ties by lower ID. The storage comparison measures
changes between the two reference modes. Engine checks use the stored
reference and the separately specified numerical gates.
