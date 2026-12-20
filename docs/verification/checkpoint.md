# Windows CPU checkpoint verification

Prepare the [pinned model files](../../tools/assets/README.md) and
[generate the reference arrays](../../tools/reference/qwen/README.md).
The reference manifest fixes the environment and all array digests.
The model, tokenizer and array payloads stay local.

With the pinned Clang toolchain, CMake, Ninja and Python on PATH, run
the following in PowerShell from the repository root.

```powershell
cmake -S tests/memory -B build/memory -G Ninja -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_RC_COMPILER=llvm-windres -DCMAKE_BUILD_TYPE=Release
cmake --build build/memory
ctest --test-dir build/memory -V -R weight-
cmake -S tests/decoder/real -B build/real -G Ninja -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_RC_COMPILER=llvm-windres -DCMAKE_BUILD_TYPE=Release
cmake --build build/real
ctest --test-dir build/real -V -R real-forward
```

The weight test uses a private temporary copy for the last-tile corruption
control. Allow an extra 1 GB of disk space. The loader checks the cap before
the single 988,065,536-byte weight allocation. Its standalone estimate of
990,267,708 bytes includes the aligned weight storage, directory, read tile,
scalar conversion and allowances for metadata and allocator overhead.
Actual process memory also depends on the OS and allocator.

The native decoder uses shared, immutable FP16 storage and widens one
projection row at a time. The output head shares the embedding allocation.
The forward test allows 70 MiB for a 30-position uncached plan and 4 MiB for
auxiliary data, including widened gains, biases and test comparisons. The
C++ test process uses a 1 GiB planning cap. The external Python verifier
and the earlier offline oracle are separate processes.

## Comparison rules

The [three anchors](../../tests/fixtures/qwen/README.md) supply fixed input
IDs. Raw and uneven prefixes are calibration data. The chat prefix is held
out. For each prediction, compare all 151,936 scores to the stored-precision
oracle. Require maximum absolute error at most 0.05, relative L2 at most
0.001 and cosine at least 0.9999 for nonzero reference rows. Reject
nonfinite values. Apply the output mask only after comparison. Require the
same top ID above a 0.10 reference margin and report closer cases. Repeat
the entire forward pass and require identical scores.

The test also reports the largest intermediate differences across the saved
checkpoints at layers 0, 12 and 23, including embedding and final normalization.
These are diagnostic values. The logit thresholds apply only to the raw
output rows. Storage drift is measured separately between the independent
source and stored precision modes.

Four test-only mutations run on the shortest exposing prefixes of the
uneven sequence. Their first differing tensors and coordinates are
`b0.q[0,0]` for missing bias, `b0.q_rot[1,0]` for reversed rotation,
`b0.attention[0,0]` for a future key and `b0.attention[0,64]` for the
wrong KV group. The production decoder and CPU backend contain no switches
for fault injection.
