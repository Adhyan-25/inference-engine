# Why one more layer can fail

See cuts.md for the derivation. Recompute exact bytes from the packed directory and live device limits before a real allocation.

## Example for Qwen2.5-7B-Instruct
Assume 3,290.75 MiB available on one initialized device. Leave 512 MiB free and reserve 256 MiB for runtime resources. This yields 2,522.75 MiB for weights and KV. Use a separate 2,626 MiB host allowance. These example limits came from the initial local study and do not define defaults.

|4K slots|Feasible GPU layers|GPU at upper cut|CPU at upper cut|
|---|---|---|---|
|1|10 to 17|2,419.70 MiB|1,663.14 MiB|
|2|11 to 16|2,421.61 MiB|1,885.23 MiB|
|3|12 to 15|2,407.52 MiB|2,123.32 MiB|
|4|13 to 14|2,377.42 MiB|2,377.42 MiB|

With W4 groups of 64 a layer costs about 118.09 MiB plus 8 MiB of FP16 KV per 4K slot. At 17 GPU layers a second slot adds 136 MiB. It exceeds the example allowance by about 32.95 MiB. Move the split only after drain. The full 7B 4K payload is about 4,082.84 MiB before runtime costs.

## A timing bound independent of allocation
Seven projections contain 233,046,016 matrix entries per layer. With a multiply and add counted separately, 128 tokens through 11 CPU layers need 656.3 billion useful operations. Meeting a six-second first-token target would require at least 109.4 effective GFLOP/s for those projections alone.

> **Interpret the bound correctly**  
> If the CPU projection work alone takes over six seconds at the target percentile, that split cannot meet it. A shorter projection time leaves an open question. Measure embedding, attention, transfers, GPU work and first text on the same trace.
