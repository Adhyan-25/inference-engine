# Canonical weight contract

Start from the locked BF16 values widened exactly to FP32. Quantize from these source values for every format. Requantizing an earlier packed or rounded artifact changes the experiment. Store a logical output-by-input matrix, one independent group sequence per output row. The physical width is rounded up to the group width. Include the final short group in the scale count. Keep separate aligned code and scale planes and one logical alias record for a tie.

|Field|W8|W4|
|---|---|---|
|Valid signed codes|−127 through 127|−7 through 7|
|Reserved code|−128|−8|
|Code storage|One signed byte|Earlier value in the low nibble|
|Group width under test|64|32 or 64|
|Scale|Little-endian FP16|Little-endian FP16|

Divide the largest absolute finite value in the unpadded group by the largest positive code. For any nonzero group floor at the smallest positive half, round the scale to FP16 nearest-even, widen it, then divide each value by that scale. Round to nearest-even and clamp symmetrically. All-zero groups use scale one. Reject nonfinite inputs and unrepresentable scales. Pad codes with zero. Preserve bias and normalization in FP16. Accumulate products in FP32. Record any changed accumulation order and retest numerical gates.

For a one-row W4 matrix of width 65 with groups of 64, count 128 code positions, 64 code bytes and 4 scale bytes before alignment. With code offset zero and scales aligned to 128 bytes, the second plane ends at byte 132 exclusive. Add final extent padding separately. A first pair +7 and −7 with unit scale yields 0x97. Forbid row-to-row spill. Check an odd logical width and a tail starting exactly on the next group.

Compare against independently decoded identical storage for implementation fidelity. Compare against the source model on held-out data for quality. Always record separate byte counts for canonical files, repacked weights, duplicate owners and scratch.
