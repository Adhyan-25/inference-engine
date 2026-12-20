# Count live bytes before making a speed claim

For each physical pool take the maximum over time of unique live extents plus padding, allocator overhead and external reserve. Map aliases by backing identity. Check additional limits on process, file descriptors, address space, pinned host pages and shared memory. Pinned memory consumes host capacity too. On unified systems enforce the shared physical cap as well as any per-device limit. Never count the same free bytes twice.

- Loading includes both generations during a live replacement, source tiles, temporary conversion, destination and verification buffers. Include storage for temporary output, rollback and filesystem headroom. A failed replacement leaves the old manifest usable.
- Serving includes weights, KV reservation, private suffixes, page metadata, retired buffers, graph pools, logits, sampler work, client queues and telemetry. Reclaim after the final reader. Bound worst-case scratch for all concurrently admitted shape buckets.
- Distinguish promised capacity, committed rows, touched pages and current resident bytes. Keep the same accounting for a device reservation that succeeds but fails during first touch. Warm the largest supported bucket before advertising readiness.

**Mixed lengths.** At lengths 17 and 15 each sequence owns whole 16-position pages. They require 48 positions in total. Rounding the pooled length gives 32. At an 11/17 cut this undercounts 360,448 host bytes and 557,056 device bytes. Run the exact fit, one byte short and concurrent double-admit tests under each pool.

**Tied parameters.** A tied matrix with one owner occupies one allocation. If the CPU gathers embeddings and the GPU scores logits with separate memory, charge both physical copies. A 7B untied head and embedding always have distinct logical identities.

**Mapping.** A read-only view alone does not freeze its backing bytes. Bind a protected generation or copy verified tiles into owned immutable storage within the cap. Replacing a path must never replace a live generation. Bound mapped windows on constrained hosts, align each view to the actual OS granularity and retain its base until unmap. If a safe source cannot be guaranteed, reject that mode. Include hash, first-touch and page-in time in cold results. Keep whole-file verification outside the per-token path. A warmed file-backed run with recurring reads is a separate streaming profile. [23, 25]
