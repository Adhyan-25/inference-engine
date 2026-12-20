# Find every split that fits both pools

Estimate payload only. Change the net memory allowances, slot lengths, weight precision and group width. Use fixtures/cuts.json for expected results.

## Rebuild the counts from model dimensions
Each layer has 233,046,016 matrix values. Count query and output at full width, two 512-wide key and value projections, and three 18,944-wide feed-forward matrices. Two normalization vectors and three biases add 11,776 FP16 values per layer. Each of the two separate vocabulary matrices contains 544,997,376 values.

A W4 group of 64 stores 32 code bytes plus a two-byte scale. Each layer then needs 123,829,248 bytes for weights. FP16 keys and values add 2,048 bytes per position per layer. A 16-position page adds 32 KiB per layer. Put the embedding on CPU and the head plus the final 7,168-byte norm on GPU.

|Example inputs at 4K per slot|GPU layer range|Decision at 17 GPU layers|
|---|---|---|
|W4 group 64, one slot|10 through 17|Fits. GPU payload is about 2,419.70 MiB.|
|W4 group 64, two slots|11 through 16|Short by 32.95 MiB. Drain before changing the cut.|
|W4 group 32, one slot|11 through 16|More scales displace one GPU layer.|
|W4 group 64, five slots|14 only|This is a capacity stress case outside the first service profile.|
|W8 group 64, one slot|None|No legal hybrid split under these allowances.|

## Limits of this screen
Start with 2,626 MiB host and 2,522.75 MiB device available after reserves. The example assumes equal-length reservations and separate pools. Round each slot up before multiplying. For mixed lengths, sum individually rounded slots. Treat full CPU or GPU placement as separate endpoint plans.

> **A passing row permits a trial**  
> Replace estimates with exact padded bytes and observed peak scratch, staging, runtime, page metadata and safety margins. Test allocation, warmup and residency before real admission. Never add device and host budgets together.
