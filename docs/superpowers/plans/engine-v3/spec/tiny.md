# A first prediction you can check by hand

Use these constructed examples before trusting any generated reference. They test the harness as well as the engine. The tiny model uses its own ID range. In the tie test, explicitly mask row 63 for the invalid-row variant.

## A two-block identity fixture for task 161
Use two blocks, hidden width 32, four query and two KV heads of width eight, MLP width 48, vocabulary size 64 and stop IDs 62 and 63. Set all normalization gains to one, all block projections and biases to zero, and both residual paths to their usual addition. Tie the embedding and head. Fill row 3 with ones, row 5 with twos and every other row with zeros. Feed one token, ID 3. Use epsilon 0.000001 and FP32 activations.

Both blocks return the unmodified vector of ones. The final normalization divides every channel by the square root of 1.000001. Row 3 scores about 31.999984. Row 5 scores about 63.999968. Every other score is zero. The winning ID is 5. Compare scores before filtering.

|Independent check|Input or change|Expected result|
|---|---|---|
|Head tie|Make row 4 equal row 5. Use input 3 again.|ID 4 wins the tie. An invalid row with a larger score still loses.|
|RMS normalization|Apply unit gain and the same epsilon to 3, 4, 0, 0.|First two elements are about 1.1999999 and 1.5999999. The others stay zero.|
|Split-half rotation|Use width 4, position 1, base 1,000,000 and vector 1, 2, 3, 4.|Before storage rounding expect -1.984111, 1.995999, 2.462378, 4.001998.|
|Causal visibility|Scores after scaling are ln(3) and 0. Values are (2, 6) and (10, -2).|Both visible gives (4, 4). Mask key two and the answer becomes (2, 6).|
|Packing tail|One W4 group starts with 7 and -7, the rest is padded zero.|Scale one. First byte 0x97. All remaining bytes are zero.|

> **Why a second fixture remains essential**  
> Zero projections hide wrong biases, misplaced rotary pairs and broken masks. Freeze a second asymmetric weight array with a digest and nonzero Q, K and V biases. Require all four task 016 mutations to fail there.
