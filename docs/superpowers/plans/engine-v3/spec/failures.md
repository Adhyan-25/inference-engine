# What must fail in testing

Keep one minimal failure case for each new mechanism. Exercise fault controls in validation builds and qualification in the exact installed release. Preserve inputs and first divergence.

|Risk|Deliberate challenge|Required observation|
|---|---|---|
|Wrong arithmetic|Swap a rotary pair, omit Q bias or select the wrong KV group.|First incorrect tensor is identified before token selection.|
|Packed storage|Reverse a nibble, shift a scale, truncate a shard or corrupt an alias.|Reject malformed storage or fail an exact comparison. Never accept a partial artifact.|
|Resource pressure|Make a host allocation fail after device credits, or close a view mid-transfer.|Restore credits and hold storage until readers finish. No partial plan is visible.|
|Ordering|Reuse a page or replay slot while its previous completion is delayed.|Epoch and generation prevent reuse. A later request matches a fresh run.|
|Cross-request state|Present identical suffixes under different prefixes, tenants or model revisions.|Zero unauthorized sharing. Output and cache state stay isolated.|
|Speculation|Reject the first and last proposals, then cancel before a bonus.|No rejected token reaches the stream. The next target distribution is unchanged.|
|Distribution|Delay or lose a rank in a collective. Return an old decision to a rebuilt group.|Bounded group teardown with no partial commit or silent replay.|
|Latency|Inject bursts, a blocked reader, an overloaded queue and a lagging load generator.|Every arrival is counted. Broken generator runs are invalidated and retained.|

## Promotion rule
For a speed optimization, compare one change at a time, then repeat in combination. Treat a p99 maximum gap regression above 3% or any missed hard limit as material. A capacity-only improvement may justify a separate profile. When evidence is inconclusive, keep the simpler qualified path.

> **Regression cadence**  
> Run tiny fixtures on each change, native checks on candidate merges, fault and hardware suites on scheduled runs, and complete installed-package tests before each release.
