# Measure the cost of quantization

Count model bytes, arithmetic error and language quality separately. A model can reproduce the packed format exactly and still lose enough quality to be unsuitable.

|Candidate|Storage per matrix value|Proposed quality ceiling|
|---|---|---|
|FP16|2 bytes|Relative perplexity increase at most 0.5%|
|W8, group 64|1 byte plus 2/64 bytes for a scale|At most 1%|
|W4, group 32|0.5 byte plus 2/32 bytes|At most 5%|
|W4, group 64|0.5 byte plus 2/64 bytes|At most 5%|
|W4 with W8 head|Charge each tensor at its actual precision.|Use the W4 gate. Record changes by task family.|

## A reproducible scorer
1. Pin WikiText-2 raw v1 [22]. Choose settings on validation. Open the test split only after freezing finalists. Join rows in order with a newline including empty rows. Encode without a chat template and save the token digest.
2. Use windows of 2,048 tokens, stride 512. Score targets 1 through 2,047 in the first full window. Then score only new targets including the final partial window. Stop once the last target has been scored. Handle a short corpus in a single window.
3. Compute the mean negative log likelihood across targets, then exponentiate. Use the full raw model logits and no generation filters. Compare with the independent FP32 reference from BF16 source values using identical contexts.
4. Freeze 20 prompts each for prose, code, arithmetic, multilingual text and retrieval. Blind the prose review, isolate code tests and use fixed answer keys elsewhere. Review every new failure by category before promoting a format.

> **Approval record**  
> Save bytes including padding, relative perplexity change, individual prompt outcomes, unpack time and supported shapes. Logit tolerances in numeric.md apply against the same stored precision. They cannot establish model quality.

## Window boundary control

For 2,561 tokens indexed 0 through 2,560 use the first full window, then one starting at 512 and one at 1,024. Score target ranges 1–2,047, 2,048–2,559 and 2,560. That is 2,560 distinct labels, each predicted by the previous row. Hold the window start and rotary-position policy fixed across compared methods. Reject a corpus with fewer than two tokens. Use independent validation and final holdouts. A validation pass alone authorizes experiments only.
