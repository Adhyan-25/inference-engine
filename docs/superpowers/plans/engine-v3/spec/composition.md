# Qualify exactly the combination that runs

The feature set, device placement, KV format and package identities belong in the evidence key. Begin with eager, no sharing, no speculation, a single owner and uncompressed KV. Add one mechanism at a time. Build a row only for a proposed shipping combination. Unsupported combinations are rejected at plan binding.

|Combination|Required collision test|Pass condition|
|---|---|---|
|Prefix + graphs|Evict prefix entries with a captured replay in flight and cancel another lane.|All device-visible addresses and page references stay valid through the fence. A new graph cannot see the retired mapping.|
|Prefix + speculation|Reject the first tentative ID at an exact page boundary shared with a second request from the same tenant.|Only private suffix state retires. Shared rows are unchanged. A different tenant cannot hit the prefix.|
|Graphs + speculation|Alternate depth, tail mask, bonus and early stop. Force graph eviction and eager fallback before launch.|Inactive lanes perform no writes or random draws. Eager and graph outputs satisfy the same law.|
|Hybrid + continuous batching|Fail the device reservation after host credits. Cancel one lane during transfer.|All owners roll back the affected lease. Other requests reproduce their independent traces.|
|Distributed + any feature|Interrupt between local completion and group agreement during a model change.|One terminal decision per request. Old rank, page and graph generations cannot publish into the replacement.|

A fallback uses a prequalified compatible path before launching any work. A runtime failure after dispatch follows commit and retirement rules. A feature requiring extra buffers must pay for those buffers before eligibility. Recheck the full set, including triples, even after all pairs pass. Repeat tail tests on the actual release candidate whenever a latency claim accompanies the combination.
