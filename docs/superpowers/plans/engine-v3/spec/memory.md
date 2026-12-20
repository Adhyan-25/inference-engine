# A model that loads can still fail

Treat loading and generation as different peaks. Admit only when every relevant host, device and shared-memory constraint fits. Keep the budget configurable in bytes.

## Worked example for a deliberately tight CPU limit
The tied embedding counts once. At two bytes per value, 494,032,768 weights use 988,065,536 bytes, or 942.2927 MiB. FP16 KV needs 2 arrays × 24 layers × 2 heads × 64 channels × 2 bytes, or 12,288 bytes per position. Assume exactly 64 MiB for all other live request costs and a 1,024 MiB cap after any external safety reserve.

|Prompt + output|FP16 KV|Total MiB|Planner result|
|---|---|---|---|
|1,024 positions|12 MiB|1,018.29|Fits by 5.71 MiB|
|1,511 positions|17.707 MiB|1,023.99976|Fits by 256 bytes|
|1,512 positions|17.719 MiB|1,024.01147|Over by 12,032 bytes|
|4,096 positions|48 MiB|1,054.29|Over by 30.29 MiB|

## How to apply the budget
1. For load, count weights, metadata, live tokenizer, staging, conversion and any simultaneously live buffers. Stream input through bounded tiles. Fail before allocating weights if this peak cannot fit.
2. For generation, count resident storage, aligned KV, input, working buffers, queued output and staging. Use the maximum of non-overlapping phases. One FP32 logit row costs 0.58 MiB. All 4,096 rows cost 2,374 MiB.
3. Check a hard cap on tracked allocations and a separate OS or container headroom estimate. Compare only incremental bytes with remaining headroom. An unknown limit is never infinite. When counters are missing, require a configured cap or clearly label best-effort mode.
4. Track device and host limits separately. Count shared physical allocations once. Do not sum reported RAM and VRAM. Retain room for runtime overhead and undo any failed reservation.

> **Arithmetic fixture only**  
> The synthetic 64 MiB includes queue and alignment costs. Compute real costs from lifetimes and alignment. Run exact-fit and one-byte-short tests with a fixed chunk size. A planner pass cannot guarantee physical allocation or survival under OS memory pressure.
