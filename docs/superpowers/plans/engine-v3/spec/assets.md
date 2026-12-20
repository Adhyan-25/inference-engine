# Locked inputs and dependencies

Verify local file digests at preparation. Pin the oracle and shipping dependencies independently. See sources.jsonl entries 01–03, 09, 21 and 22.

## Checkpoint identity
- Qwen/Qwen2.5-0.5B-Instruct at `7ae557604adf67be50417f59c2c2f167def9a775`. Expected model.safetensors SHA-256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`.
- Qwen/Qwen2.5-7B-Instruct at `a09a35458c702b33eeacc393d103063234e8bc28`. Record index, config, generation, tokenizer and all four shard digests in 069.
- Salesforce/wikitext, wikitext-2-raw-v1 at `b08601e04326c79dfdd32d625aee71d232d685c3`. Freeze split, row order and token digest independently.

Qwen2.5-0.5B-Instruct has 24 layers, width 896, MLP width 4,864, 14 query heads, two KV heads and head width 64. The 151,936 output rows include padding. The tokenizer covers 151,665 IDs. The plain-text policy uses IDs 0 through 151,642 plus stops 151,643 and 151,645. The chat template may insert other input controls.

## Proposed dependency policy
C++20 owns inference. Use CMake and CTest for builds and testing. Bundle Hugging Face Tokenizers 0.21.4 through a private native adapter. The proposed adapter uses a Rust static library during packaging. End users need no Rust installation. Pin any JSON reader and digest library privately. Disable network features in shipped packages.

Offline reference tools may use high-precision numerical libraries. CUDA is optional and target-specific. Keep inference engines, BLAS implementations and framework inference calls out of the custom computation path.

> **Keep third-party code at the boundary**  
> Use the tokenizer library for text handling only. Implement the decoder, numerical primitives, selection and cache management within the project. Record exact native features, licenses and linked runtime libraries.
