# CPU runtime checks

Build with the pinned Windows tools from the repository root. The queue,
timing, memory and cache tests use synthetic data. Add `-DENGINE_ADMISSION=ON`
after running [the native text build](text.md) to exercise the real tokenizer.
Add `-DENGINE_REAL_CACHE=ON` for the [pinned checkpoint](../../tools/assets/README.md).
The configuration below includes both.

```powershell
cmake -S tests/runtime -B build/runtime -G Ninja -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_RC_COMPILER=llvm-windres -DCMAKE_BUILD_TYPE=Release -DENGINE_ADMISSION=ON -DENGINE_REAL_CACHE=ON
cmake --build build/runtime
ctest --test-dir build/runtime -V
```

## Admission and capacity

One admission gate owns the active request until its callback returns.
Input is limited to 64 KiB before normalization. The separate 128 KiB
rendered limit includes 148 bytes of fixed single-user framing. The
tokenization allowance reserves 1 MiB plus 256 bytes per rendered byte for
normalization, token metadata and copies. This is a planning estimate.
The external tokenizer's allocator does not enforce a hard memory ceiling.
The rendered string is released before entering the generation callback.

Use a fixed pool for a set of live inputs. Charge resident model and
tokenizer storage plus the individually aligned capacities of **all** input
vectors at creation, including requests still waiting. Refresh the pool
before adding another set of inputs. The remaining system headroom estimate
already excludes this baseline. Each reservation claims the ID capacity
it uses and charges new allocations against the remaining budget. Active
claims include IDs, so adding them to the baseline would double count IDs.

A reservation must outlive the queue, cache, scratch and any staging
buffers. Keep the pool alive while any request uses it. The request planner
tries only the supplied list of chunk sizes and reports the chosen chunk.
Positions and the requested output count stay fixed.

## Cache and prefill

The contiguous FP16 cache has one slab for each combination of K or V, layer
and KV head. A position occupies 12,288 bytes across all 96 slabs. Only a
fully written interval can become visible. A fresh request receives a new
epoch even when the allocator returns the same address.

The cached path widens one layer of keys and values for CPU attention and
reserves one score per visible position. It applies rotation using the
absolute position and skips the final norm and output head on intermediate
chunks. The test compares every raw score against full recomputation for
a 17-token raw input and a 33-token single-user chat input. The test driver
commits prefill intervals synchronously. Cancellation races and retirement
with outstanding work require the separate session lifecycle checks.

## Output and measurement

The output queue holds sixteen 4 KiB slots. It carries partial UTF-8 between
committed IDs, stages whole events before publication and tracks a single
terminal status. Cancellation discards queued bytes and any partial scalar.
[Client timing tests](../../benchmarks/events/README.md) use synthetic event
streams to exercise measurement errors and missed deadlines. They do not
measure inference throughput.
