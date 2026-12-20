# Exact fixtures and token trace

Use the same serialized fixture inputs on every machine. Compare IDs and intermediate arrays before comparing text. Model revision and input policy are part of each expected result.

## Pinned text anchors
Raw “Hello” encodes as the single ID 9707. With one user message, the checkpoint’s default system message and the assistant prefix, the expected 30 IDs are listed below in reading order. Take the system content literally as “You are Qwen, created by Alibaba Cloud. You are a helpful assistant.” Use LF after each role and closed message and after the final assistant role. Apply the locked template without extra whitespace.

`151644, 8948, 198, 2610, 525, 1207, 16948, 11, 3465, 553, 54364, 14817, 13, 1446, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198`

Use eight cases covering simple English, repeated spaces, line endings, mixed accents, Hindi with an emoji, Chinese, code and multiple words. Test normalization with composed and decomposed accents. Validate normalized decoding and exact ID sequences. Check a partial UTF-8 character across several output events.

## Seventeen input tokens, three output tokens

|Action|Valid KV rows|Visible output|State after the step|
|---|---|---|---|
|Reserve|0|None|Set aside capacity for 20 positions.|
|Prefill 16|16|None|An intermediate chunk does not sample.|
|Prefill one|17|A|A is selected. It has no KV row yet.|
|Decode A|18|A B|A occupies position 17. B is pending.|
|Decode B|19|A B C|Stop at the limit. No extra pass for C.|
|Release|0 active|Final|Retire the old epoch after completion.|

For this trace use a 16-token chunk and three complete, printable non-stop IDs. Also run chunks of 1, 7 and 32. Inject a stale completion after the first decode and verify that no new row or event appears.

> **Boundary fixtures**  
> Test 4,095 prompt tokens with one output allowed, then the same prompt with two outputs requested. The first may be admitted if memory fits. The second fails the 4,096-position policy. Use a separate operator fixture to exercise absolute position 4,095.
