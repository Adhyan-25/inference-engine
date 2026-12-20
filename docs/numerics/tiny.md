# Tiny model fixtures

Use `tests/fixtures/tiny/generate.py` to verify the checked-in inputs. From the
repository root in PowerShell, run

```powershell
python -B tests/fixtures/tiny/generate.py
```

Add `--write` to restore the two files from their pinned recipes. The script uses
only the Python standard library. Its `load(case)` function verifies the file
digest and returns flat tuples keyed by tensor name. `PREFIX[case]` gives the
input IDs in order, with positions starting at zero. `INVALID_IDS[case]` gives
the rows to exclude after comparing all 64 raw logits. The local stop IDs are
62 and 63. Both are valid by default.

## Shape and layout check

Each file contains little-endian FP32 values, laid out consecutively in row-major
order without a header or alignment gaps. Linear weights have shape
`[output, input]`. All offsets here count floats. The tied `embedding` occupies
the first 64 × 32 = 2,048 values. The output head reads those same rows.
Blocks `block.0` and `block.1` start at 2,048 and 9,856 respectively.

| Tensor within block | Shape | Relative offset | Values |
| --- | --- | ---: | ---: |
| `attn_norm` | 32 | 0 | 32 |
| `q` | 32 × 32 | 32 | 1,024 |
| `q_bias` | 32 | 1,056 | 32 |
| `k` | 16 × 32 | 1,088 | 512 |
| `k_bias` | 16 | 1,600 | 16 |
| `v` | 16 × 32 | 1,616 | 512 |
| `v_bias` | 16 | 2,128 | 16 |
| `o` | 32 × 32 | 2,144 | 1,024 |
| `ffn_norm` | 32 | 3,168 | 32 |
| `gate` | 48 × 32 | 3,200 | 1,536 |
| `up` | 48 × 32 | 4,736 | 1,536 |
| `down` | 32 × 48 | 6,272 | 1,536 |

Four query heads of width eight fill all 32 channels. Two KV heads each
contribute eight channels, so K and V each produce 16 values per token.
The 48-channel gate and up projections multiply elementwise before the down
projection returns 32 channels. Each block occupies 3,168 + 32 + 3 × 1,536 =
7,808 values. The 32 gains of `final_norm` begin at 17,664. The complete file
has 2,048 + 2 × 7,808 + 32 = 17,696 values or 70,784 bytes.

## Identity, tie and mask

`identity.bin` has SHA-256
`7796795a36d563e57acb065cd239e5e5b91b3c7b3fc9a574618583844a287fef`.
All normalization gains are one. All projections and biases are zero. Embedding
rows 3 and 5 contain ones and twos respectively. Every other row is zero.

Feed ID 3 with FP32 activations and RMSNorm epsilon 0.000001. Both residual
paths add zero in each block. Each channel entering the head is therefore
1 / √1.000001. Before filtering, rows 3 and 5 score about 31.999984 and
63.999968. All other scores are zero. ID 5 wins.

* For `tie`, copy row 5 to row 4. The lower ID 4 wins the exact tie.
* For `masked`, keep the tie and fill row 63 with threes. Its raw score is
  about 95.999952. Exclude only row 63, then select ID 4.

## Asymmetric weights

`asymmetric.bin` has SHA-256
`59e3d7ca69c8db5955664a1f4ffeb6558f7727ec0646ec2929609dcd638aade6`.
Feed IDs 3, 17, 5, 29, 17, 61 in order. The repeated 17 has different
positions and visible prefixes. Keep the ordinary residual paths and epsilon.

For each tensor except biases, read one SHAKE-256 byte per element from the
ASCII input `tiny-v1/` followed by its full name, such as `block.0.q`. For byte
b, use (2b − 255) / 2048 for projections, (2b − 255) / 1024 for embeddings and
1 + (2b − 255) / 1024 for gains. Number the Q, K and V bias elements from
0 through 127 in file order across both blocks. Bias i is
(2 × ((53i + 91) mod 128) − 127) / 1024. All 128 biases are distinct and
nonzero. The script checks that every asymmetric weight survives FP16 storage
exactly. These are input checks. Forward-pass mutation tests remain separate.

## Grouped attention in isolation

`grouping_case((query_heads, kv_heads, width))` returns flat Q, K, V and
expected output for a single visible token at position zero. Q and K are zero.
V head 0 has lane j equal to 1 + j / 128. V head 1 is its negative. A single
visible key has probability one, so the expected outputs are direct copies.

| Query heads | KV heads | Width | Expected value head per query |
| ---: | ---: | ---: | --- |
| 4 | 2 | 8 | 0, 0, 1, 1 |
| 14 | 2 | 64 | 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1 |

The checks compare against these explicit maps. Using seven queries per KV
head on the tiny case sends query 2 to head 0 instead of 1. Using two on the
real shape sends query 2 to head 1 instead of 0. Both errors change the
sign of every lane in that query before any out-of-range access is needed.
