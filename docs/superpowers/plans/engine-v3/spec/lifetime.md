# Model loading and request admission

Validate the checkpoint before loading weights. Admit the exact request before reserving the cache. Bind the active backend to a session and keep that identity through every output event.

|Stage|Owned data|Where failure must stop|
|---|---|---|
|Open model|Verified files, metadata, target options and budget. Backends report supported operations and workspace needs.|Check fixed load peak before materializing weights. Inspect-only mode stops at metadata. A reusable session keeps one loaded backend.|
|Admit request|Owned IDs, absolute positions, maximum output, KV capacity and scratch plan.|Validate before reservation. For a one-shot call include the request in initial selection. An existing session rejects an over-budget request without moving weights.|
|Dispatch|An epoch, a write interval, input ownership and a completion event.|No cache visibility before successful completion. An error invalidates the attempt. Hold buffers until operations retire.|
|Commit and deliver|Valid length, pending token, bounded UTF-8 bytes, event sequence and terminal status.|Publish only a committed event. Deliver outside the state lock. Emit one terminal status or make it retrievable if the sink is gone.|

## What this leaves open
Maintain one decoder and a backend contract that can describe layouts, storage and completion. Keep eager dispatch, one sequence, contiguous FP16 KV and greedy selection. Add SIMD, quantization, mapped weights and hybrid placement after parity and profiling. CUDA graphs, overlap, multi-GPU, ROCm, Triton, speculation and serving remain later work.
