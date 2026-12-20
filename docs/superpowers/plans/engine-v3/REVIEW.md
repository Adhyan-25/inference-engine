# Architecture review · v3

**Decision.** Keep one scalar model definition and an eager execution path. Put the strongest engineering effort into memory admission, verified packed execution and the hybrid placement experiment. Gate additional backends and serving policies on independent evidence.

This is a design review and an arithmetic stress test. No engine was built, profiled or released. A prevention test below is a future requirement unless it is identified as a calculation. P0 issues can invalidate correctness, capacity or release claims. P1 issues can erase the expected performance benefit.

## Phase I · local inference

|Priority and location|Failure mechanism|Revision and decisive test|
|---|---|---|
|P0 · M0–M2|A real checkpoint or text adapter can block the first numerical test. A zero-projection fixture alone hides wrong grouping, bias and causality.|013–016, 023, 161 isolate a synthetic run. ID 3 must select 5 and the tie selects 4. The asymmetric fixture must catch all four mutations. 024 remains a separate real checkpoint gate.|
|P0 · M1, M5|An oracle sharing loader or indexing code can agree on the same bug. FP16 storage damage can look like a kernel error.|014, 162, 185 separate independent tiny math, original BF16 quality and rounded-reference parity. Move corpus scoring to 059 before CPU quality approval.|
|P0 · M0, M3|A completed launch can still have readers. Reusing scratch or committing a stale event can corrupt a different request.|163, 029–032 separate ownership, commit, delivery and retirement. Delay the final reader, cancel, reuse the request ID and inject a duplicate old completion.|
|P1 · M2–M4|Per-operator host waits, repeated allocation and full logits transfers inflate decode time on a small GPU.|163, 040–044 bind contiguous segments. Count waits, allocations and copies per emitted ID. Force full scores only for diagnostics.|
|P0 · M4–M5|A CPU fallback, emulated process or different installed binary can be reported as native GPU success.|045–052 qualify one CPU artifact. 165 repeats the actual companion checks with kernel counts. Missing physical evidence stays open.|

## Phase II · packed and hybrid execution

|Priority and location|Failure mechanism|Revision and decisive test|
|---|---|---|
|P0 · M6–M8|Packing can transpose nibbles, quantize twice, or score overlapping labels more than once.|053–060, 182 distinguish exact bytes, same-storage parity and held-out quality. Decode byte 0x97 and score exactly 2,560 labels for 2,561 tokens.|
|P1 · M7|Assuming nominal bandwidth or treating reservation length as traffic misidentifies the bottleneck.|068, 166–167 separate unpack, matrix, head, KV, copy and synchronization time. Recheck under combined CPU/GPU activity at 084. Retire stale tuning keys.|
|P0 · M8|A file mapping can fault under pressure or observe altered backing data. A tied matrix on two owners can be undercharged.|168, 184, 186 test mapped and buffered readers on the small checkpoint. Force file replacement, first touch, delayed copy and tight budgets. Charge each physical copy in 169.|
|P0 · M7–M9|Rounding pooled tokens underestimates per-request pages. A second admitted request can spend the same device space.|187 screens dimensions before weights. 077–079 reconcile actual padded extents and reserve both owners. 094–096 exercise per-request rounding and late allocation failure.|
|P1 · M9|Two streams may compete for memory bandwidth. An autoregressive dependency can eliminate overlap.|080–084 compare equal work on the actual timeline. Pipeline independent prompt chunks and preserve the single-token dependency. Keep serial if it wins.|
|P0 · M10|A predictor can beat a weak baseline by spending more tuning time. A failed 7B fit may be hidden by changing the profile.|085–092, 170 give three policies the same data. Freeze the stronger simple comparator. Use 180 for an empty search and retain every rejected cut.|

## Phase III · serving and hardware expansion

|Priority and location|Failure mechanism|Revision and decisive test|
|---|---|---|
|P0 · M11–M12|An active-count cap misses ragged context traffic. Long prompts starve and slow readers retain output credits.|172–173, 183 add lane maps and a blocking-cost pilot. Cancel the middle lane and test the 8 ms deadline with 10 ms of proposed work.|
|P0 · M12–M13|Correct local kernels do not prove paged device serving. Captured addresses can outlive page and prefix leases.|181 precedes GPU graphs and physical distribution. 174 tests in-flight eviction, stale generations and inactive lanes for each claimed combination.|
|P0 · M14|A first-token distribution can pass while the second token ignores the accepted history.|122, 175 enumerate full paths. The broken independent sampler has correct marginals and total variation 0.4 on two-token paths.|
|P0 · M15–M16|An acknowledged rank can publish before another fails. A shard may cross a scale group or duplicate the output head.|176 enumerates failures around agreement. 133–140, 177 validate whole heads, group boundaries, leader-only projection and slowest-rank time.|
|P1 · M17|A compiler backend may silently invoke another provider or introduce a host round trip.|178, 141–148 require operation coverage, explicit handoffs and native counts. GPU architecture, compiler and collective results are independent.|
|P0 · M18–M19|Successful-request filtering hides drops. Marginal p99s and a zero-failure bootstrap can overstate reliability.|164, 171 precede placement. 153–155 count all arrivals. 179 holds regressions for review. 157 binds each release to its actual profile and artifact.|

## What the arithmetic already rules out

- With the declared net allowances of 2,626 MiB host and 2,522.75 MiB device, W4 group 64 permits GPU suffixes 10–17 for one 4K slot, 14 only for five, and none for six. W8 group 64 fails even at one slot. These are payload screens for a specified layout.
- Two lengths 17 and 15 need 48 rows at 16 rows per page. Rounding their sum gives 32. In the 11/17 split the missing rows cost 360,448 host bytes and 557,056 device bytes.
- Sixty disjoint violations of each of three limits among 10,000 offers yield 99.4% per individual limit and only 98.2% joint success.

[Capacity cases](fixtures/cuts.json) and [failure examples](fixtures/counterexamples.json) contain the expected values. The [execution routes](routes.tsv) assign the tests to future tasks.

## Still unproved

No measured bottleneck, compiler compatibility, platform support, 7B residency, quality ceiling, speedup or latency guarantee follows from this review. First collect a correct synthetic trace, an independent real-model trace and one installed CPU baseline. On the first eligible GPU, collect the forced device trace before choosing a fusion or scheduling optimization.
