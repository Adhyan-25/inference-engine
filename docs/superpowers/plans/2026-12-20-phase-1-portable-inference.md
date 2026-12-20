# Phase I implementation plan for a portable LLM inference engine · Revision 2

**20 December 2026** · Architecture and verification plan · 52 unchecked tasks across six milestones.

**Goal** Ship a single-user offline Qwen2.5-0.5B-Instruct decoder. Qualify the first custom CUDA backend separately.

**Architecture** A single C++ decoder calls backend primitives. A session owns backend selection, cache state and cancellation. Budget the load and each request independently.

**Stack** C++20, CMake, CTest, a private native tokenizer adapter and optional CUDA. Existing engines may only be separate benchmark competitors.

**Design basis** Inference Engine Blueprint v2, sections 6–8, 26–31 and 33. This revision supersedes the 44-step Phase I plan. The numbered sections match the companion PDF pages. The directory map describes future work. No implementation is included.

## Navigation

[Critical review](#02--where-the-original-plan-could-fail) · [Milestones](#03--two-paths-to-a-verified-release) · [Folders](#06--proposed-folder-structure) · [Dependencies](#07--who-depends-on-whom) · [First tasks](#09--define-the-portable-foundation) · [Release decisions](#28--what-earns-a-support-label)

## 02 / Where the original plan could fail

The original 44 steps cover the right features. The most serious risks come from the order of the work and from tests that could pass without exercising the intended path.

| Risk and old step | Failure to guard against | Revision 2 decision |
| --- | --- | --- |
| Blocker · 06, 13 | A malicious or truncated tensor range reaches a parser before overflow checks exist. | Define checked spans in 03. Validate and bind the exact file in 09–10. |
| Blocker · 14, 21, 25 | Loading or reserving the cache can exhaust memory before the budget check. | Separate load and request peaks. Plan before allocation in 18 and 25–27. |
| Blocker · 24 | A cancellation races a completed token, a blocked write or a reused cache. | Specify one commit point, bounded output and delayed reclamation in 29–33. |
| High · 02, 27 | A CPU diagnostic passes while the native tokenizer fails to link on ARM64. | Test an installed text consumer in 06–08. Recheck the final archive in 45–46. |
| High · 09–12 | A reference rounded the same way as the engine can conceal source precision loss. | Split source quality from implementation error in 13–16. Repeat mutations on the decoder in 24. |
| High · 30–36 | The startup test needs kernels built later. Recording the requested GPU alone can hide a fallback. | Separate discovery, forced execution and eligibility in 37–44. Audit the active backend in 47. |
| High · 37–43 | Final package review comes after tests. Repacking can change libraries under test. | Freeze the archive first in 45. Attach native evidence to that digest in 46–52. |
| High · 40 | “First token” can mean the first ID or the first visible bytes. Buffering separates the two. | Time client-visible bytes, keep all attempts and separate exploratory runs from p99 confirmation in 49. |

> **The decision that matters most**  
> Keep one portable CPU path as the permanent reference for new devices. Make support a property of an exact package and target. No platform, benchmark or implementation is verified by this design review.

## 03 / Two paths to a verified release

Build one offline, single-user Qwen2.5-0.5B-Instruct decoder. The CPU package has its own release path. A CUDA companion requires additional evidence on physical hardware.

**Build order** M0 → M1 → M2 → M3 → M4 → M5. The CPU package can go directly from M3 to its own M5 checks.

| Gate | Steps | Evidence required before moving on | Estimate |
| --- | --- | --- | --- |
| M0 | 01–08 | A clean CPU build, checked storage and an installed native text adapter. Record the optional GPU toolchain probe. | 3–5 days |
| M1 | 09–16 | A pinned model, exact text vectors, independent references and negative controls that fail where expected. | 5–8 days |
| M2 | 17–24 | A bounded load and one correct scalar prediction on tiny and real inputs before adding a cache. | 6–9 days |
| M3 | 25–36 | A CPU candidate streams text, respects limits and survives cancellation, I/O failures and reuse. | 6–10 days |
| M4 | 37–44 | Custom CUDA primitives, forced device parity and safe automatic selection on at least one real target. | 7–12 days |
| M5 | 45–52 | The frozen package passes the native correctness, reliability and measurement checks for its own target. | 4–7 days |

### How to use the plan

Read pages 4–8 before starting. Pages 9–21 give the 52 tasks in dependency order. For each, describe the failing case first, make the smallest change that passes, rerun earlier checks and archive evidence. Pages 22–28 specify the tests. Pages 29–30 identify inputs and technical sources.

> **Planning estimate for one engineer**  
> Allow 24–39 working days for one CPU package or 31–51 with one CUDA target. These estimates exclude additional OS ports, waiting for hardware and tail confirmation. Re-estimate after M0 and the first real model load.

## 04 / What “portable” means here

The six rows below are proposed test environments. Each starts as planned. Run the same offline CPU path on all six. Record exact patch levels, target triple and library versions with each result.

| Native CPU target | Proposed first build | What needs separate proof |
| --- | --- | --- |
| Windows 11 x64 | 24H2 image, VS 2022 MSVC x64 and Windows SDK. | Run without GPU or build tools. Test redirected text, DLL discovery and the C runtime. |
| Windows 11 ARM64 | 24H2 image, VS 2022 MSVC ARM64 and matching Rust target. | Verify native process, tokenizer and dependency architecture. An emulated x64 pass is a separate result. |
| Linux x86-64 | Ubuntu 24.04 LTS, GCC release build and Clang cross-check. | Publish actual glibc and C++ symbol requirements. Test without optional instruction extensions. |
| Linux AArch64 | Ubuntu 24.04 LTS, native GCC and Clang check. | Verify the ARM64 ABI and baseline on real hardware. Recheck output with a constrained memory limit. |
| macOS Intel | macOS 15 on compatible Intel hardware, Apple Clang x86-64. | Verify minimum deployment target and every bundled library. Run on Intel hardware for this row. |
| macOS Apple silicon | macOS 15, Apple Clang arm64, matching SDK. | Test a native arm64 process. Inspect both slices before proposing a universal package. |

### Common floor

Require C++20, 64-bit addressing, eight-bit bytes, little-endian representation, IEEE binary32 and local files. Include software half conversion. Allow only the declared target’s baseline instruction set in generic code and dependencies. Require no AVX2, F16C, optional ARM half arithmetic or GPU.

> **The accelerator is an additional row**  
> Start CUDA qualification on Windows x64 or Linux x86-64. AMD, Intel and Apple GPU owners can use a qualified CPU package. HIP, Metal, other CUDA platforms, musl, mobile, RISC-V, 32-bit and big-endian hosts each require explicit porting or separate validation.

## 05 / What can break between machines

Treat these as executable requirements for future tests. A successful compile leaves questions about runtime libraries, paths, byte representation and output delivery.

| Boundary | Required design decision | Test that exposes a bad port |
| --- | --- | --- |
| Data widths [11] | Use fixed-width disk and bridge fields. Windows uses 32-bit long even on x64. Narrow to host sizes only after bounds checks. | Use synthetic offsets beyond 4 GiB, overflow near the field limit and unaligned input. Avoid allocating a multi-GiB fixture. |
| Compiler and ABI [12, 20] | Build matching runtime variants. Keep ownership with the allocating module. Record compiler, C runtime, C++ library and ABI floors. | Mix a wrong module version and architecture. Inspect transitive libraries on a clean host and exercise repeated allocation and release. |
| Windows I/O [13, 14] | Use UTF-16 paths and native console I/O. Use UTF-8 bytes for redirection. Preserve input bytes including line endings. | Read a non-ASCII model path with spaces. Compare a real console, redirected file and pipe. Detect ARM64 versus emulated process. |
| Linux [15, 16] | Observe applicable cgroup and ancestor limits when available. Handle SIGPIPE and EPIPE in the CLI. Keep process-wide signal policy outside the library. | Constrain a container below host RAM, hide counters and close a pipe mid-character. Exercise both read-only and case-sensitive paths. |
| macOS [17] | Set a deployment target for every component. Check each architecture slice and resolve libraries relative to the installed bundle. | Relocate the bundle. Test composed and decomposed filenames and a case-sensitive volume. Keep translated results separate. |
| Toolchains [04, 18] | Separate host tools from target libraries. Audit tokenizer build scripts and native compilation flags. Keep machine-specific paths out of presets. | Cross-build with host-only tools and a clean sysroot. Inspect binaries and run on a baseline native CPU before claiming support. |

> **Packaging policy**  
> Test each supported combination in its intended distribution channel. Record signing, loader and redistribution requirements before publishing. An unsigned local development run is evidence for that environment only.

## 06 / Proposed folder structure

Create each directory when its first test or implementation has a home. This map describes future work. The planning deliverable adds documentation only.

- **include/inference/** — Source-level C++ API
  - session, request, result, diagnostics
- **apps/cli/** — User entry point
  - inspect, generate, output
- **src/core/** — Types and bounds
  - tensor/, numeric/, status/, sizes/
- **src/platform/** — Host services
  - files/, memory/, clock/, devices/
- **src/store/** — Model storage
  - manifest/, safetensors/, weights/
- **src/models/qwen2/** — Decoder order
  - config/, decoder/, positions/
- **src/text/** — Text and IDs
  - template/, codec/, stream/
- **src/backends/** — Kernel ownership
  - contract/, cpu/, bridge/, cuda/
- **src/runtime/** — Single session
  - planning/, cache/, prefill/, output/, sampling/, session/
- **adapters/tokenizer/** — Private text library
  - native bridge and version lock
- **cmake/** — Target builds
  - toolchains/, options/, packaging/
- **packaging/** — Installed bundles
  - windows/, linux/, macos/
- **assets/manifests/** — No model payloads
  - model and tokenizer identities
- **tools/** — Offline preparation
  - assets/, reference/
- **tests/** — Unit and integration
  - fixtures/, operators/, decoder/, cache/, selection/, conformance/, platform/, device/, lifecycle/, install/
- **benchmarks/** — Reproducible runs
  - workloads/, reports/
- **docs/** — Design and evidence
  - architecture/, verification/, numerics/, support/, decisions/, releases/
- **.github/workflows/** — Proposed CI location
  - CPU and device jobs

### Repository rules

Expose the session, request, result and diagnostic types through the public include directory. Keep model details, device handles, tokenizer internals and scratch buffers private. Keep CMakeLists.txt, CMakePresets.json, README.md and the dependency lock at the repository root.

Group related tests under tests/ as each task lands. Version the small fixtures and manifests. Exclude downloaded weights, caches, generated build trees, machine-specific settings and private prompts. Store large numerical references by digest and keep instructions for reproducing them.

> **Growing the tree**  
> Add a device directory only with a working backend and conformance tests. Keep one decoder definition. A new machine should need a capability probe, a backend or a package recipe, never a copy of the model logic.

## 07 / Who depends on whom

Only the imports in the second column are allowed. Keep third-party dependencies private to the adapters on page 29. A shared entry layer registers concrete implementations for CLI and library users.

| Module | Allowed internal inputs | Responsibility and output |
| --- | --- | --- |
| Public API | Standard C++ only | Own request options, status codes, output events and an opaque session handle. |
| Core | Standard C++ only | Checked byte counts, tensor shapes, typed views, strides, precision rules and errors. |
| Platform | Core | Files, clock, memory observations, CPU capabilities and optional module loading. No vendor SDK in this layer. |
| Store | Core, platform | Read a local artifact and expose validated weight metadata plus lifetime-bound storage. |
| Text | Core | Render the pinned prompt format, encode IDs and decode complete UTF-8 output. Isolate tokenizer dependencies. |
| Backend contract | Core | Describe supported shapes, scratch size, device allocations, kernels and completion tokens. |
| CPU or CUDA | Core, backend contract | Implement primitives, own private buffers and signal completion. Backends never import each other. |
| Device bridge | Core, platform, backend contract | Load the package-local module and adapt its versioned C boundary to the internal contract. |
| Qwen decoder | Core, store metadata, backend contract | Specify operation order, position rules and selected output rows. Accept backend-owned weight handles. |
| Runtime | API, core, platform, store, text, decoder, backend contract | Choose from registered backends, check capacity, own sessions and commit token state. |
| Entry and CLI | Entry uses runtime, CPU registration and device bridge. CLI uses API. | Register factories in the entry layer. CLI and benchmarks consume the same installed API. |

### Enforce the boundaries

A build check rejects kernels that import the runtime, vendor headers in public interfaces and release targets that depend on the reference generator. Use matching C++ toolchains for public consumers. Only the private module bridge defines a versioned binary contract.

## 08 / Model loading and request admission

Validate the checkpoint before loading weights. Admit the exact request before reserving the cache. Bind the active backend to a session and keep that identity through every output event.

**Request flow** CLI or API → text adapter → session → decoder → selected backend → selection → commit → UTF-8 stream. When generation continues, the committed ID returns as the next input.

| Stage | Owned data | Where failure must stop |
| --- | --- | --- |
| Open model | Verified files, metadata, target options and budget. Backends report supported operations and workspace needs. | Check fixed load peak before materializing weights. Inspect-only mode stops at metadata. A reusable session keeps one loaded backend. |
| Admit request | Owned IDs, absolute positions, maximum output, KV capacity and scratch plan. | Validate before reservation. For a one-shot call include the request in initial selection. An existing session rejects an over-budget request without moving weights. |
| Dispatch | An epoch, a write interval, input ownership and a completion event. | No cache visibility before successful completion. An error invalidates the attempt. Hold buffers until operations retire. |
| Commit and deliver | Valid length, pending token, bounded UTF-8 bytes, event sequence and terminal status. | Publish only a committed event. Deliver outside the state lock. Emit one terminal status or make it retrievable if the sink is gone. |

### What this leaves open

Maintain one decoder and a backend contract that can describe layouts, storage and completion. Keep eager dispatch, one sequence, contiguous FP16 KV and greedy selection. Add SIMD, quantization, mapped weights and hybrid placement after parity and profiling. CUDA graphs, overlap, multi-GPU, ROCm, Triton, speculation and serving remain later work.

## 09 / Define the portable foundation

Start with contracts that every loader and backend must obey. An unchecked tensor span is already a bug before the first numerical operation runs.

- [ ] **01 · Define the release contract**
  - **Location** docs/architecture/phase-1.md
  - **Work** Record the six targets on page 4. Limit each session to one active request with raw or single-user chat input, greedy decoding and 4,096 total positions. Assign each row a status and an owner.
  - **Pass when** A reviewer can distinguish a CPU package, a CUDA-qualified package and an untested port. Nothing is marked supported in advance.

- [ ] **02 · Separate build products and host tools**
  - **Location** CMakeLists.txt, CMakePresets.json, cmake/
  - **Work** Start with C++20 and CMake 3.25 as a proposed floor. Split core diagnostic, complete CPU package, tests, offline tools and optional CUDA companion. Pin toolchains. Disable host-specific CPU flags in all portable release targets.
  - **Pass when** A clean diagnostic builds without CUDA, Rust or Python. An explicit request for an unavailable compiler fails clearly. Cross-builds never assume the target executable can run on the build host.

- [ ] **03 · Introduce checked views and storage**
  - **Location** src/core/tensor/, tests/core/
  - **Work** Specify element type, dimensions, byte strides, origin, ownership and bounds independently. Use checked arithmetic for every product, sum, alignment, span and narrowing conversion. Give read-only model weights and writable scratch distinct lifetimes.
  - **Pass when** Reject overflow and out-of-range slices before access. Exercise an offset view, noncontiguous rows and a final row that ends exactly at the buffer boundary.

- [ ] **04 · Define module boundaries and failure ownership**
  - **Location** include/inference/, src/backends/contract/, docs/architecture/
  - **Work** Offer a source-level C++ API for matched toolchains. Use a private C bridge with version, size, calling convention, fixed-width fields, opaque handles and paired release operations. Contain exceptions and Rust panics within their modules.
  - **Pass when** A fake module refuses an incompatible version, short table or missing operation. The owner releases each handle exactly once, even after a partially successful open.

> **Checkpoint**  
> Review the module graph on page 7. Record who owns each pointer, when a borrowed view expires, how close behaves and which operations may run concurrently.

## 10 / Test the hardest dependencies early

Steps 05–08 depend on 01–04. Prove each native build can support real text before spending weeks on arithmetic or discovering a packaging problem.

- [ ] **05 · Probe the host and its actual limits**
  - **Location** src/platform/, tests/platform/
  - **Work** Record build target, host CPU, actual process architecture, OS, representation, clock, optional features and visible memory limits. Support an explicit cap. Preserve unknown values. Exercise native paths and redirected I/O from page 5.
  - **Pass when** Hide optional CPU features and counters. The baseline still starts. Unsupported byte order or widths fail early. Test limits above and below the synthetic load size.

- [ ] **06 · Link the packaged tokenizer immediately**
  - **Location** adapters/tokenizer/, tests/build/, packaging/
  - **Work** Lock Rust, Tokenizers 0.21.4, selected features, transitive versions and native build tools. Check Oniguruma and C++ suffix-array dependencies when enabled. Package a local miniature tokenizer. Test allocation, decoding, error handling and shutdown through the native bridge.
  - **Pass when** Move an installed text consumer to a machine without compilers or network. Its multilingual fixture passes. Capture dependency and license lists per target.

- [ ] **07 · Exercise discovery and partial failure**
  - **Location** src/backends/bridge/, tests/selection/, cmake/
  - **Work** Use a fake provider for missing module, malformed metadata, allocation failure and delayed completion. On the first available CUDA runner prove host compiler compatibility and a minimal device launch, including SM75 when that is the target.
  - **Pass when** Forced CPU avoids the provider. The test bridge releases partially created state. Label an unavailable hardware probe pending. It blocks that CUDA target only.

- [ ] **08 · Start portable integration checks**
  - **Location** tests/build/, .github/workflows/
  - **Work** Run the diagnostic, installed API consumer and text smoke test without a GPU SDK. Start with x86-64 and one independent native ARM64 lane as soon as available. Check build dependencies and record runner identities.
  - **Pass when** An accidental CUDA dependency, build-tree path or wrong-architecture library breaks the test. A build-only lane is labeled as such.

> **M0 exit**  
> Require one clean native CPU diagnostic and installed text smoke run. All other rows retain individual evidence status. Repeat the same gate on every candidate target.

## 11 / Trust only the validated inputs

Depends on M0. Define fixtures independently before integrating the complete tokenizer. Validate the exact bytes that will become weights.

- [ ] **09 · Pin the model and expected text**
  - **Location** assets/manifests/, tools/assets/, tests/fixtures/text/
  - **Work** Record the page 29 revision, file lengths and digests for model, configuration, generation settings and both tokenizer files. Freeze the eight text cases on page 23 independently of the product. Bound metadata reads and stream the digest through a fixed buffer.
  - **Pass when** Missing or modified files fail. Offline preparation is separate. Installed inference never fetches model files. A changed adapter cannot regenerate its own expected output.

- [ ] **10 · Validate and retain the tensor source**
  - **Location** src/store/safetensors/, tests/model/
  - **Work** Use checked spans from 03. Cap the header at 1 MiB. Interpret offsets relative to payload start. Reject duplicate keys, holes, overlap, extra bytes, wrong shape, dtype or role. Require 290 BF16 tensors and one tied matrix. Keep the verified handle open through conversion and recheck payload identity before use.
  - **Pass when** The directory totals 494,032,768 values. Truncation, overflow, duplicate output weights and file replacement or in-place mutation cannot introduce unchecked weights.

- [ ] **11 · Integrate raw input and the fixed chat template**
  - **Location** src/text/, adapters/tokenizer/, tests/text/
  - **Work** Render one user message with the pinned default system message and assistant prefix. Reject user control strings before and after normalization. Verify the user portion yields no special IDs. Preserve whitespace and never evaluate arbitrary downloaded templates.
  - **Pass when** Raw “Hello” produces 9707. Chat gives the 30 IDs on page 23. Exercise decomposed accents, invalid bytes and split or injected controls.

- [ ] **12 · Define output and error policy**
  - **Location** include/inference/, src/text/, tests/api/
  - **Work** Specify cancellation, invalid input, unsupported profile, corrupt artifact, memory exhaustion, backend failure, busy session, output failure, stop and output-length completion. Define which events carry text and which end the stream.
  - **Pass when** Empty raw input, nonpositive output limit and malformed UTF-8 fail before inference. A stop as the first selected ID returns one final status and no visible text.

> **Checkpoint**  
> A manifest identifies approved input. A structural check still has to work independently. Exercise malformed fixtures with their own valid test digests so identity checks cannot hide parser faults.

## 12 / Separate two kinds of numerical error

After 09–10, build the independent reference alongside 11–12. Distinguish precision loss caused by the chosen storage format from bugs in the implementation.

- [ ] **13 · Specify the tiny model**
  - **Location** tests/fixtures/tiny/, docs/numerics/
  - **Work** Use two blocks, width 32, four query and two KV heads, head width eight, MLP width 48 and 64 vocabulary rows. Set local stop IDs 62 and 63. Use deterministic asymmetric weights, nonzero Q, K and V biases and a tied head. Keep a separate real-shape grouped-attention case.
  - **Pass when** Check shapes by hand. The tiny grouping is two queries per KV head. The real grouping is seven. A test hardwired to either ratio must fail on the other.

- [ ] **14 · Build independent reference paths**
  - **Location** tools/reference/, tests/fixtures/golden/
  - **Work** Use direct FP64 operations on small inputs. For real prefixes save two FP32 paths, one with source BF16 weights and unrounded KV, one with FP16-rounded weights and KV. Store per-layer checkpoints and full last-row scores. Pin all rounding points.
  - **Pass when** Repeat generation with the pinned environment and verify digests. The reference shares no engine parser, kernels, cache logic or indexing helper. Source drift and implementation error have distinct reports.

- [ ] **15 · Add real-model anchors**
  - **Location** tests/fixtures/qwen/, tools/reference/
  - **Work** Choose a short raw prompt, a templated prompt and an uneven-length sequence. Save selected intermediate rows at the first, middle and last layers plus the final full logit row. Keep calibration and held-out prompts separate. Include near ties and an input crossing a chunk boundary.
  - **Pass when** Manifest records checkpoint, input IDs, position, oracle revision and rounding rules. Tests can compare one layer without loading the entire reference runtime.

- [ ] **16 · Prove the comparison harness can fail**
  - **Location** tests/negative/, docs/verification/
  - **Work** Create independent fixture variants with swapped rotary halves, a missing bias, a visible future key and a wrong KV group. Record the first tensor expected to disagree. Repeat against the integrated decoder in step 24.
  - **Pass when** Each corrupted variant fails at its designated checkpoint before sampling. Unchanged controls pass. A missed mutation blocks the affected operator.

> **M1 exit**  
> Freeze the fixture manifest, precision ledger and proposed gates on page 24. Keep numerical libraries in offline tools. Existing engines may be used only as external benchmark competitors.

## 13 / Load and compute within bounds

Start after M1. Reuse the checked arithmetic from M0. Keep every CPU primitive independent of a particular SIMD width, half instruction or vendor math library.

- [ ] **17 · Fix precision and floating-point behavior**
  - **Location** src/core/numeric/, tests/numeric/
  - **Work** Read little-endian BF16, widen to FP32 and convert in software to FP16 with round-to-nearest-even. Disable unsafe reassociation and FP contraction for the scalar reference. Check rounding and subnormal handling on each worker. Restore any caller state changed by the engine.
  - **Pass when** Exhaust all finite half patterns. Check signed zero, tie, subnormal, maximum, overflow and nonfinite inputs. Reject unsupported execution modes explicitly.

- [ ] **18 · Plan the load, then materialize weights**
  - **Location** src/runtime/planning/, src/store/weights/, tests/memory/
  - **Work** Account for each aligned weight once plus the live tokenizer, read tile, conversion tile, metadata and scratch. Verify peak fit before allocating weights. Convert bounded tiles directly into the chosen storage. Verify consumed bytes against the pinned identity and release temporary storage.
  - **Pass when** One byte below the fixed plan fails before a large allocation. Bad values report role and offset. Forced allocation failure or changed bytes leave no live model.

- [ ] **19 · Implement scalar data movement and projections**
  - **Location** src/backends/cpu/, tests/operators/
  - **Work** Implement embedding lookup, one-row matrix-vector products, multi-row dense products, optional bias, residual add and selected-row output projection. Store matrices as output rows by input columns. Accumulate in FP32.
  - **Pass when** Compare with hand-computed nonsquare examples and the oracle. Test widths 1, 7, 8, 9, 63, 64 and 65. Confirm the tied head references the original storage.

- [ ] **20 · Implement normalization and feed-forward math**
  - **Location** src/backends/cpu/, tests/operators/
  - **Work** Apply RMS normalization with epsilon 0.000001. Implement SiLU, elementwise gate multiplication, the down projection and residual ordering. Retain individual intermediate outputs in validation mode only.
  - **Pass when** Constant, zero, negative and large finite inputs pass the operator tests. A deliberately incorrect residual order is caught before final logits.

> **Checkpoint**  
> Exercise debug and optimized builds with the same fixtures. Keep high-precision intermediates available only in validation tools. Account separately for diagnostic runs that retain extra rows.

## 14 / Prove an uncached prediction

Complete the portable forward pass before optimizing it. Compare identical prefixes at fixed positions so that an early difference cannot be hidden by plausible generated text.

- [ ] **21 · Apply rotary positions**
  - **Location** src/models/qwen2/, tests/attention/
  - **Work** Project query, key and value with bias. Rotate split halves of query and key using absolute positions and base 1,000,000. Leave values unchanged. Round keys and values consistently with the planned FP16 cache.
  - **Pass when** At position zero rotation is identity before KV rounding. Positions 1, 17 and 4,095 match the reference. Verify nonzero offsets and the last channel pair.

- [ ] **22 · Implement causal grouped attention**
  - **Location** src/backends/cpu/, tests/attention/
  - **Work** Map each query head to its KV group. Scale by the inverse square root of head width, mask future keys and use stable FP32 softmax. Process one query row at a time to bound scratch. Include the current token.
  - **Pass when** Changing a future token cannot affect an earlier row. Heads 6 and 7 access different KV groups on the real model. Large scores remain finite and probabilities sum to one within tolerance.

- [ ] **23 · Assemble a single decoder and greedy selector**
  - **Location** src/models/qwen2/, src/runtime/sampling/, tests/decoder/
  - **Work** Apply both residuals, final normalization and tied output projection in one backend-neutral definition. Retain the final required score row. Check all scores for nonfinite values. Apply the page 29 valid-ID policy and choose the lowest ID on a tie.
  - **Pass when** Compare unfiltered scores. A padded maximum cannot win. Exercise an empty valid set, nonfinite values, exact ties and both stop IDs.

- [ ] **24 · Run the first prediction and fault controls**
  - **Location** tests/decoder/, tests/negative/, docs/verification/
  - **Work** Run the tiny model first, then all 24 real layers on three short anchors. Bound recomputation scratch separately. Inject the step 16 errors into test-only operator variants one at a time. Save the first discrepancy in operator order and remove all fault controls from the release build.
  - **Pass when** The clean path passes page 24 gates. Each mutation fails at the designated tensor. Every one-token prediction has a raw logit comparison and recorded greedy ID.

> **M2 exit**  
> Keep the full-prefix decoder as an independent execution mode for cache tests. It shares the mathematical definition with the cached path. The separate offline reference remains essential for detecting common errors.

## 15 / Admit before reserving KV

Start after step 24. A usable session must handle a second request, a rejected request and a failed reservation without corrupting the first successful load.

- [ ] **25 · Limit input before tokenization**
  - **Location** include/inference/, src/text/, tests/api/
  - **Work** Accept one request per session. Propose a 64 KiB input-byte ceiling before normalization and bound the rendered bytes separately at 128 KiB. Validate UTF-8, controls and positive output count. Budget tokenization before invoking the adapter. Count the actual rendered IDs with overflow checks.
  - **Pass when** A concurrent submit returns busy. Oversize, empty raw and malformed input fail cleanly. Chat overhead counts. An exact 4,096-position total can proceed. A larger one fails before KV allocation.

- [ ] **26 · Admit the complete request**
  - **Location** src/runtime/planning/, tests/memory/
  - **Work** Apply the two budgets on page 22. Include aligned KV, simultaneous scratch, input IDs, output queue and device staging where needed. Reserve prompt plus maximum output. Try smaller scratch chunks down to one token only if explicitly reported.
  - **Pass when** An exact fit passes planning. One byte less fails for a fixed chunk. Failed physical allocation rolls back every reservation. Never silently truncate or reduce output length.

- [ ] **27 · Allocate one contiguous KV cache**
  - **Location** src/runtime/cache/, tests/cache/
  - **Work** After admission reserve a single FP16 buffer in K/V, layer, KV head, position, channel order. Channels are contiguous. Keep cache capacity, valid length and pending token separate. Store rotated K and unrotated V at the agreed precision. Assign an epoch to each new request.
  - **Pass when** Sentinel checks catch writes outside the planned interval. Tokens 15, 16 and 17 land at distinct positions. Reusing a session resets valid length and cannot expose prior content.

- [ ] **28 · Prefill in bounded chunks**
  - **Location** src/runtime/prefill/, tests/cache/
  - **Work** Process the rendered prompt with absolute offsets. Start with a 32-token chunk and a shorter last chunk. Select scores only for the last row of the final chunk. Keep a one-token fallback for small memory budgets.
  - **Pass when** For fixed prefixes, chunks of 1, 7, 16, 32 and the full short prompt agree with recomputation. A 33-token prompt predicts once after chunks of 32 and 1.

> **Checkpoint**  
> Record the planned and actual high-water marks. Compare committed rows with uncached recomputation. Validate a one-token chunk and long final partial chunk before measuring throughput.

## 16 / Make cancellation deterministic

Steps 29–32 depend on admitted, chunked execution. Keep cache visibility separate from the time at which a client can read a text fragment.

- [ ] **29 · Commit one completed operation**
  - **Location** src/runtime/session/, tests/generation/
  - **Work** Serialize completion, cancellation and commit. Verify epoch, operation status and destination interval. Advance valid KV and set the next pending ID together. Intermediate prefill chunks advance KV only. A stop emits no token. Never cache a final ID solely to end the request.
  - **Pass when** Reproduce page 23. A stale or duplicate completion changes nothing. A first-ID stop gives one terminal event. Three output tokens require two decode calls after prefill.

- [ ] **30 · Specify exact delivery and terminal rules**
  - **Location** src/runtime/output/, src/text/stream/, tests/stream/
  - **Work** Start with 16 slots of 4 KiB each. Number events monotonically. Carry partial UTF-8 bytes between IDs. Replace invalid sequences with U+FFFD, including an incomplete suffix on normal end. Discard incomplete bytes on cancellation. Count committed IDs independently of visible text.
  - **Pass when** Split an emoji across events. Exercise malformed output, normal stop and cancellation mid-character. The client receives valid UTF-8 and a single terminal result.

- [ ] **31 · Order cancellation against publication**
  - **Location** src/runtime/session/, tests/lifecycle/
  - **Work** Cancel before commit suppresses the tentative step. Cancel after commit preserves delivered text and drops queued, undelivered events. A final status chosen under the state lock wins once. Retire the epoch and quarantine buffers until outstanding work finishes.
  - **Pass when** Force each ordering with a controlled completion, including cancel during prefill, after selection and during close. A second request or close cannot reuse in-flight memory.

- [ ] **32 · Handle slow and disconnected consumers**
  - **Location** src/runtime/output/, tests/stream/
  - **Work** Deliver pull-based events outside the state lock. Pause dispatch on a full queue. Keep terminal status separately retrievable. Propagate disconnects. Keep the engine independent of any blocked client write.
  - **Pass when** A stalled reader cannot grow the queue or prevent cancellation. A closed sink leaves a retrievable terminal reason. An already handed-off fragment is never replayed.

> **Checkpoint**  
> Run deterministic interleavings first. Then stress repeated cancellation and close. Record delivery errors separately when generation has already reached its terminal state.

## 17 / Package a complete offline engine

Steps 33–36 depend on a working stream. Test a real installation with a real checkpoint. The tiny fixture checks mechanics and cannot establish model fit or startup behavior.

- [ ] **33 · Expose the session and CLI**
  - **Location** include/inference/, apps/cli/, tests/api/
  - **Work** Offer inspection, opt-in last-row scores and raw or chat generation. Record model path, backend, context, output and memory limits. Send only generated text to standard output. Send diagnostics to standard error. Map busy, invalid input, unsupported, I/O and execution errors to documented outcomes.
  - **Pass when** API and CLI agree on IDs. Redirected output preserves UTF-8 bytes. Disconnect produces a clear failure without duplicated output or leaked session resources.

- [ ] **34 · Package the text path**
  - **Location** packaging/, adapters/tokenizer/, tests/install/
  - **Work** Bundle the native tokenizer adapter and required runtime dependencies per target. Keep model files external. Locate bundled resources relative to the installed package. Treat user paths as data. Document offline model preparation and license notices.
  - **Pass when** Move the installed package away from the build directory. Generate raw and chat text with the network off, no compiler, no Python, no Rust toolchain and no GPU driver.

- [ ] **35 · Prove recovery on the real path**
  - **Location** tests/end_to_end/, tests/lifecycle/, docs/verification/
  - **Work** Generate the raw and chat anchors, then interleave an over-budget request, cancellation and a valid request. Close twice safely. Repeat under a restricted memory profile with injected failures. Record capacities, active handles and request epochs.
  - **Pass when** After reset, generated IDs match a fresh session. No handle or live allocation grows across cycles. A failed load cannot expose partially initialized weights.

- [ ] **36 · Create the CPU release candidate**
  - **Location** packaging/, docs/support/, tests/install/
  - **Work** Produce a candidate archive for one native CPU target. Run it outside the source tree without network, developer tools or device libraries. Collect cold load, first text, gaps, peak memory and terminal outcomes. Add an independent native ARM64 run as soon as hardware permits.
  - **Pass when** One complete native CPU record exists. Missing hardware remains unverified. The package, notices and external model instructions are ready for M5.

> **M3 exit**  
> Proceed directly to step 45 for CPU release testing. M4 can advance separately. Keep every later device or optimized path accountable to the same CPU fixtures.

## 18 / Discover a candidate without trusting it

The early probe in M0 proves a toolchain can launch a small operation. After M3, test the complete backend separately. Keep it in forced test mode until its kernels pass.

- [ ] **37 · Isolate device-specific dependencies**
  - **Location** src/backends/contract/, src/backends/cuda/, cmake/
  - **Work** Compile CUDA as a separately loadable companion. Keep CUDA headers and libraries out of CPU targets. Use a versioned C-compatible boundary with opaque handles and explicit ownership. Resolve the module and dependencies from trusted installation locations. Reject working-directory substitutes.
  - **Pass when** Inspect the CPU binary’s dependencies. It starts after removing the companion and vendor runtime. An incompatible module version is declined before creating any device buffer.

- [ ] **38 · Enumerate capabilities and code images**
  - **Location** src/backends/cuda/, src/platform/, tests/selection/
  - **Work** Record driver, toolkit, stable device ID, limits, supported operations and compiled targets. Require usable native code or separately tested PTX compilation. Record JIT overhead. Treat free memory as a snapshot. Test the deployment driver directly.
  - **Pass when** Fake devices cover missing operations, low memory, driver mismatch, unusable binary, two devices and no devices. A candidate stays ineligible for automatic use.

- [ ] **39 · Implement selection with fake providers**
  - **Location** src/runtime/planning/, tests/selection/
  - **Work** Test page 25 policy before enabling a live GPU. Explicit choices must succeed on the requested backend or fail. In auto mode rank eligible plans by free headroom, then stable identity. Recheck the selected plan at reservation.
  - **Pass when** Record mode, selected backend and every reason for rejection. Forced CPU makes no device query. A failed requested CUDA test never counts a CPU rerun as success.

- [ ] **40 · Establish device lifetimes**
  - **Location** src/backends/cuda/memory/, tests/device/
  - **Work** Start with one eager stream, one scratch arena and explicit completion events. Stage bounded weight tiles. Hold input, output, scratch and KV ownership through completion. Teardown must account for partially initialized resources.
  - **Pass when** Simulate allocation failure at each stage. Before any fallback, retire and free the entire failed plan. A lost device after output terminates once without repeating text or silently restarting on the CPU.

> **Checkpoint**  
> Only test fixtures can simulate a qualified GPU at this point. For release testing, freeze the eligible device list after steps 41–44. M5 must pass before that list ships.

## 19 / Qualify the custom kernels

Use forced CUDA for development and compare both with the independent reference and the same host’s forced CPU. Share the decoder definition and require the same score and ID policy.

- [ ] **41 · Move the simple operators first**
  - **Location** src/backends/cuda/kernels/, tests/device/operators/
  - **Work** Implement embedding lookup, residual add, RMS normalization, SiLU and gate multiplication. Keep FP32 accumulation. Use declared strides and mask tails without skipping required synchronization barriers.
  - **Pass when** Compare each output with the portable CPU and the independent reference. Exercise odd widths, nonzero offsets, all-zero inputs and inactive lanes.

- [ ] **42 · Implement the dense projections**
  - **Location** src/backends/cuda/kernels/, tests/device/linear/
  - **Work** Write a one-row matrix-vector path for decode and a tiled multi-row matrix multiplication path for prefill. Start with a broadly supported CUDA-core implementation. Test bias and the final selected-row vocabulary projection separately.
  - **Pass when** Compare non-square shapes and partial tiles. Use the real 896- and 4,864-wide inputs. Verify one-row and multi-row paths agree on the same selected row.

- [ ] **43 · Port rotary, KV and attention**
  - **Location** src/backends/cuda/kernels/, tests/device/attention/
  - **Work** Implement position rotation, bounded cache append and causal grouped attention. Accumulate maxima, exponential sums and weighted values in FP32. Never allocate the full context-by-context score matrix during normal generation.
  - **Pass when** Match fixed prefixes across full, chunked and one-token execution. Test absolute positions across chunk boundaries, zero valid past tokens and the largest legal row. Check memory and barrier diagnostics.

- [ ] **44 · Integrate greedy reduction and the startup check**
  - **Location** src/backends/cuda/, tests/device/session/
  - **Work** Return one valid ID and completion status. Expose last-row scores in opt-in diagnostics. Test the full model on each claimed target. Define a bounded startup vector covering the required kernels. Enable the candidate policy for M5 only after forced device tests pass.
  - **Pass when** Hardware passes exact ties, error gates, streaming, cancellation and cleanup. Breaking the startup vector excludes the device from automatic use. The report proves which kernels ran.

> **M4 exit**  
> Freeze the intended device list and startup policy for M5. One real device supports a narrow claim. Require separate evidence across at least two GPU generations before describing coverage as broad.

## 20 / Test the exact package that will ship

Start after M3 for CPU and after M4 for CUDA. Run the following checks on the final archive, including the native tokenizer. Any change to shipped bytes creates a new candidate.

- [ ] **45 · Freeze identity before verification**
  - **Location** docs/support/, packaging/, docs/releases/
  - **Work** Finalize archive contents, notices, signing where applicable and runtime dependencies. Record source revision, archive digest, compiler flags, host and target triples, tokenizer lock, tested OS and CPU floor. Add device, driver and image list for CUDA.
  - **Pass when** The candidate is immutable. Inspect the architecture and dependencies of every binary. A change to any packaged library invalidates the previous archive’s sign-off for the new build.

- [ ] **46 · Run clean-machine and fallback tests**
  - **Location** tests/install/, tests/selection/
  - **Work** Install outside the source tree with an empty model cache. Supply the verified model separately. Test missing dependencies, no GPU, unavailable choices and read-only installs. Simulate multiple devices unless claiming real multi-device discovery. Include page 5.
  - **Pass when** No package searches the developer’s folders or downloads a missing dependency during inference. CPU-only startup has no mandatory accelerator dependency. Expected failures are actionable and reproducible.

- [ ] **47 · Verify text, numerical accuracy and identity**
  - **Location** tests/conformance/, tests/fixtures/, tests/device/
  - **Work** Verify page 24 raw scores via installed diagnostics. Force CPU and, for the companion, force CUDA. Prove device execution with operation counts and backend identity. Run auto selection and the negative controls separately. Check internal tensors on a validation build from the same source.
  - **Pass when** Report exact IDs, worst logit and layer errors, margins and chosen device. A fallback fails the forced GPU check. Diagnostic binaries alone cannot qualify the archive.

- [ ] **48 · Run lifecycle and memory tests**
  - **Location** tests/lifecycle/, tests/memory/
  - **Work** Use 1,000 deterministic tiny-model sessions with failures and cancellations. Repeat 20 real-model requests in one loaded session. Exercise exact budget boundaries, output limits and cancellation followed by immediate reuse.
  - **Pass when** All owned allocations and live request counts return to the appropriate baseline. No duplicate final events or stale output. Investigate retained process memory separately from live allocations.

> **Checkpoint**  
> An unavailable machine is a skipped row. A failing native run blocks that row. Archive test IDs, input and package digests, hardware identities and redacted failure traces.

## 21 / Decide what the evidence supports

Finish steps 45–48 for each candidate first. Keep CPU, CUDA, portability and performance decisions separate so a local success cannot turn into a universal claim.

- [ ] **49 · Record one controlled performance comparison**
  - **Location** benchmarks/workloads/, docs/benchmarks/
  - **Work** Use identical prompt IDs, precision and output lengths for matched comparisons. Measure the CPU baseline on every row and optional GPU on the same host. Follow page 27. Record an external engine baseline in a separate process and label any mismatches.
  - **Pass when** Record cold and warm latency, first token, TPOT, longest visible pause, throughput and peak memory. Publish mismatched formats separately. Timing never excuses a failed correctness test.

- [ ] **50 · Make reproduction independent**
  - **Location** docs/verification/, docs/benchmarks/
  - **Work** Write a clean-machine checklist covering acquisition, file verification, backend selection, sample prompt, expected output checks, benchmark inputs and troubleshooting. Keep model weights and machine-specific paths out of the repository.
  - **Pass when** A second clean environment can generate the pinned IDs, identify the selected backend and repeat a benchmark without consulting the original build tree.

- [ ] **51 · Rehearse update and rollback**
  - **Location** packaging/, tests/install/, docs/releases/
  - **Work** Check that a replacement module with an incompatible ABI is refused. Keep a previously verified package or clean reinstall path. Check runtime library resolution after relocation. Confirm that an upgrade does not modify external model files.
  - **Pass when** The old CPU package or clean installation restores the baseline output. Failure of the companion leaves forced CPU available. The archive identity matches the recorded evidence.

- [ ] **52 · Record four independent decisions**
  - **Location** docs/decisions/, docs/releases/, docs/support/
  - **Work** Apply page 28 to the CPU artifact, CUDA companion, architecture coverage and performance claims. Archive known issues. Choose one measured bottleneck for Phase II and identify the benchmark that would disprove the proposed improvement.
  - **Pass when** Every claim links to a native record and every missing row has a reason. Full Phase I includes one native CUDA target. Keep the eager CPU baseline permanently available.

> **Final demonstration**  
> Stream the same offline prompt on a CPU-only target and a qualified CUDA host. Show forced CPU, forced CUDA, a rejected unavailable device and one cancelled request followed by a clean retry. Include the worst numeric discrepancy and raw timing report.

## 22 / A model that loads can still fail

Treat loading and generation as different peaks. Admit only when every relevant host, device and shared-memory constraint fits. Keep the budget configurable in bytes.

### Worked example for a deliberately tight CPU limit

The tied embedding counts once. At two bytes per value, 494,032,768 weights use 988,065,536 bytes, or 942.2927 MiB. FP16 KV needs 2 arrays × 24 layers × 2 heads × 64 channels × 2 bytes, or 12,288 bytes per position. Assume exactly 64 MiB for all other live request costs and a 1,024 MiB cap after any external safety reserve.

| Prompt + output | FP16 KV | Total MiB | Planner result |
| --- | --- | --- | --- |
| 1,024 positions | 12 MiB | 1,018.29 | Fits by 5.71 MiB |
| 1,511 positions | 17.707 MiB | 1,023.99976 | Fits by 256 bytes |
| 1,512 positions | 17.719 MiB | 1,024.01147 | Over by 12,032 bytes |
| 4,096 positions | 48 MiB | 1,054.29 | Over by 30.29 MiB |

### How to apply the budget

1. For load, count weights, metadata, live tokenizer, staging, conversion and any simultaneously live buffers. Stream input through bounded tiles. Fail before allocating weights if this peak cannot fit.
2. For generation, count resident storage, aligned KV, input, working buffers, queued output and staging. Use the maximum of non-overlapping phases. One FP32 logit row costs 0.58 MiB. All 4,096 rows cost 2,374 MiB.
3. Check a hard cap on tracked allocations and a separate OS or container headroom estimate. Compare only incremental bytes with remaining headroom. An unknown limit is never infinite. When counters are missing, require a configured cap or clearly label best-effort mode.
4. Track device and host limits separately. Count shared physical allocations once. Do not sum reported RAM and VRAM. Retain room for runtime overhead and undo any failed reservation.

> **Arithmetic fixture only**  
> The synthetic 64 MiB includes queue and alignment costs. Compute real costs from lifetimes and alignment. Run exact-fit and one-byte-short tests with a fixed chunk size. A planner pass cannot guarantee physical allocation or survival under OS memory pressure.

## 23 / Exact fixtures and token trace

Use the same serialized fixture inputs on every machine. Compare IDs and intermediate arrays before comparing text. Model revision and input policy are part of each expected result.

### Pinned text anchors

Raw “Hello” encodes as the single ID 9707. With one user message, the checkpoint’s default system message and the assistant prefix, the expected 30 IDs are listed below in reading order. The row break has no semantic meaning.

> 151644, 8948, 198, 2610, 525, 1207, 16948, 11, 3465, 553, 54364, 14817, 13, 1446, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198

Use eight cases covering simple English, repeated spaces, line endings, mixed accents, Hindi with an emoji, Chinese, code and multiple words. Test normalization with composed and decomposed accents. Validate normalized decoding and exact ID sequences. Check a partial UTF-8 character across several output events.

### Seventeen input tokens, three output tokens

| Action | Valid KV rows | Visible output | State after the step |
| --- | --- | --- | --- |
| Reserve | 0 | None | Set aside capacity for 20 positions. |
| Prefill 16 | 16 | None | An intermediate chunk does not sample. |
| Prefill one | 17 | A | A is selected. It has no KV row yet. |
| Decode A | 18 | A B | A occupies position 17. B is pending. |
| Decode B | 19 | A B C | Stop at the limit. No extra pass for C. |
| Release | 0 active | Final | Retire the old epoch after completion. |

For this trace use a 16-token chunk and three complete, printable non-stop IDs. Also run chunks of 1, 7 and 32. Inject a stale completion after the first decode and verify that no new row or event appears.

> **Boundary fixtures**  
> Test 4,095 prompt tokens with one output allowed, then the same prompt with two outputs requested. The first may be admitted if memory fits. The second fails the 4,096-position policy. Use a separate operator fixture to exercise absolute position 4,095.

## 24 / Which differences are bugs?

Freeze proposed limits using separate calibration inputs before opening held-out cases. Compare the same teacher-forced prefix on all paths. A free-running sequence can diverge after a single near tie.

| Comparison | Reference | Proposed acceptance rule |
| --- | --- | --- |
| Structure and text | Pinned bytes, roles, shapes, positions, prompt IDs and normalized output. | Exact. Invalid control input, wrong revision or malformed metadata fails before execution. |
| Scalar operators | Independent FP64 on small, well-scaled inputs. | Each absolute error ≤ 0.00001 + 0.0001 × absolute reference. Reject unexpected nonfinite values. Half-conversion fixtures compare bit patterns. |
| Storage drift | Source BF16 weights widened to FP32 with unrounded KV versus the FP16-rounded reference. | Record logit drift, top-ID changes, margins and nonfinite values separately. Review any high-margin flip before accepting the storage policy. |
| Engine fidelity | FP32 computation on the same FP16-rounded weights and KV. Compare all raw logits. | Maximum absolute error ≤ 0.05 and, on nonzero references, relative L2 ≤ 0.001 and cosine ≥ 0.9999. For a zero reference use only the absolute limit. Reject a zero result against a nonzero row. |
| Greedy choice | Apply the same valid-ID mask after raw comparison. | Exact choice for a valid reference margin above 0.10. Report all closer mismatches. Lower ID wins exact ties. Same deterministic path must repeat. |
| Cache and device | Independent values, full recomputation and cached runs, including chunked prefill. | Exact positions and lengths. Check isolated KV rounding bits from fixed FP32 inputs. Freeze layer limits from independent FP32 reduction orders in M1. Block release on unexplained excess. Apply raw-logit limits on every selected row. |

### Find the first error

Start at file identity, positions, dtype and layout. Compare projections, rotation, cache rows, attention and residuals layer by layer. Record the first operator, shape, row, backend, worst error and smallest failing prefix. A changed threshold requires a rationale and fresh held-out data.

> **Why the 0.10 margin matters**  
> With each score bounded by 0.05, two scores can move toward each other by at most 0.10. A larger gap cannot reverse under that bound. This explains the exact winner check independently of observed test errors.

## 25 / When fallback is safe

Backend choice belongs to session opening. For a one-shot request, include its declared context and memory needs before selection. A reusable session stays on its chosen device until close.

| Injected condition | Automatic mode | Explicit choice or required invariant |
| --- | --- | --- |
| Missing or incompatible module, driver or code image | Log the reason. Try an eligible alternative, then CPU if feasible. | Forced CUDA fails with the specific reason. Forced CPU never consults the device provider. |
| Several candidates | Prefer eligible accelerators by available headroom, then stable identity. Test with reversed enumeration. | A named device must run on that device. Record its stable ID and observed free memory. |
| Insufficient memory or failed startup test | Exclude the plan. Drain and release partially created state before any retry. | No fallback on a forced device. If safe cleanup cannot be established, fail the session. |
| Invalid model, malformed input or bad digest | Reject the common input error once. | Switching backends must never conceal a common validation failure. |
| Failure after backend binding | Suggest a smaller profile for capacity errors. On device loss retire the session. | No automatic restart or mid-stream migration. A new session requires an explicit new open. |
| Cancel before commit | Invalidate the epoch. Drop tentative rows and text. Retire operations before reuse. | A delayed or duplicate completion cannot advance length. Exactly one terminal result. |
| Cancel after commit | Keep delivered bytes. Suppress unclaimed fragments. Do not retract output already handed off. | The first terminal decision wins. Disconnect after a final decision is a separate delivery error. |

### Recovery test

Pause one operation before completion, cancel the request and attempt immediate reuse. It must stay busy until storage is safe. Then inject an old completion with its retired epoch. A new request must match a fresh session. Repeat with failure during open, prefill, decode and final output.

> **What counts as a CUDA pass**  
> A forced device run must record the executing device and nonzero kernel work. A fake probe proves the policy. A hardware run proves that the selected path executed.

## 26 / Which tests run where?

Keep pre-merge checks small enough to run offline. Separate simulated error coverage, real-device evidence and clean-machine verification. A skipped test cannot become a green release check.

| Trigger | Workload and environment | Failure or evidence |
| --- | --- | --- |
| Every change | Clean CPU diagnostic, installed text, tiny-model math, property tests for spans and cache, malformed inputs and forced provider failures. | Fail on numerical drift, missed negative control, optional vendor linkage or stale event. Save seed and smallest reproducer. |
| Merge candidate | Native x86-64 and ARM64 where available. Debug and optimized builds. Test on a baseline CPU with optional instructions unavailable. Recheck redirected I/O and relocation. | Inspect final instructions and the entire dependency graph. Run compiler-supported address and undefined-behavior checks. Use a separate race-detector build where supported. |
| Scheduled stress | Mutate bounded headers, UTF-8, lengths and cancellation timing. Run the 1,000-session tiny suite, 20 real requests in one session, constrained memory and long prefixes. | Check live bytes, high-water marks, event order and handles. Report retained allocator memory separately. Archive each regression as a minimal fixture. |
| Physical CUDA | Force CPU and CUDA on the same machine. Run code-image and driver checks, memory, initialization, shared-memory race and barrier diagnostics [08]. | Record device ID and work performed. A fallback, unsupported tool or skipped diagnostic is visible. Document any alternative validation. |
| Release candidate | Install each frozen archive outside the source tree. Run full text, real-model conformance, cancellation and timings without developer tools. | Collect evidence for the exact target. Any repack requires fresh checks. Retain unavailable and failed results. |

### Boundary lengths

Use 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128 and 129 routinely. Add 1,024 and 4,095 on the real model. Run 4,096 as a forward-only case and reject a 4,096-token prompt plus one output. Measure memory separately from sanitizer runs.

> **Regression rule**  
> Keep every failing seed and expected first discrepancy. Redact prompts and machine paths. Give any skipped platform test a reason and an owner before making a claim about that platform.

## 27 / Measure what the client receives

Use the same machine’s CPU run as the baseline. Time the packaged path with one active request. Compare only matching model revisions, ID streams, precision, thread counts and placement.

| Workload | Protocol | Measurements |
| --- | --- | --- |
| Cold startup | Five fresh processes. Record OS file-cache state if known. | Startup, model ready, first visible text, peak host and device memory. |
| Warm development | 10 warmups and 100 attempts per case. Use 128 input IDs and 64 outputs. Also run the blueprint’s 32, 128, 512, 1,024 and 3,968 inputs with 128 outputs where admitted. | Median, p95 and worst TTFT, TPOT and longest visible pause per request. Split prefill, decode and time waiting on the consumer. |
| Capacity | Run 3,968 + 128 once before timing. Test 4,095 + 1 and 4,095 + 2 separately. | Admission decision, maximum position, peak bytes, clean release and rejection reason. |
| External baseline | Use a separate benchmark process. Alternate order. Record unavoidable mismatches. | Report a speedup only for comparable runs. Never call an external engine inside product kernels or the oracle. |

### Metric definitions

Use one client monotonic clock. TTFT runs from local submission to first nonempty text. Also log first committed ID. TPOT is time between first and last delivered IDs divided by the number of intervals. IDs in one fragment share a timestamp. Report one-token and empty results separately. Measure gaps between successive nonempty fragments. Report decode rate as subsequent IDs per elapsed decode second.

For fixed lengths, identify the harness-only stop override. Keep natural stops separate. Log every attempt, timeout, rejected request and error. Save benchmark fixture IDs, per-event timestamps, build and model digests, hardware, thread count, power state, chunk size and precision. Profile separately.

> **No p99 claim from 100 requests**  
> To claim a service target, use the blueprint’s confirmation protocol. Freeze the candidate and limits, run three fresh seeds of 10,000 offered requests each per profile, include all outcomes and report 95% time-block intervals and joint success.

## 28 / What earns a support label?

Each published artifact needs its own matching report. A Windows CPU pass gives no evidence about a Linux loader, an ARM64 dependency or a CUDA kernel.

### Four separate decisions

| Claim | Required evidence |
| --- | --- |
| CPU release | M0–M3 plus M5 on one native target. Verify text, numerical errors, installation, memory, cancellation and timing from the frozen archive. |
| Full Phase I | A qualified CPU package, one external baseline and M4 plus M5 on at least one real CUDA target. Keep the CPU-only package usable without any vendor stack. |
| Portability | Require at least one native x86-64 and one native ARM64 CPU report to demonstrate both architectures. Name every supported OS and architecture pair individually. All six claims require all six reports. |
| Performance | Publish measured data with hardware and workload identity. Broad CUDA coverage requires at least two tested generations. A tail-latency claim requires its own confirmation protocol. |

### Required support record

1. Identify package digest, source revision, dependency locks, build flags, runtime floors, target triple, process architecture and execution mode. Include driver and compiled images when applicable.
2. Attach exact asset and fixture digests, deterministic repeats, worst errors, near ties, mutation outcomes, cancellation history, memory profiles and the smallest real profile exercised.
3. Attach raw timing data, reference configurations and exclusions, clean installation record, known failures and reproduction instructions. Keep downloaded weights and private prompts out of source control.
4. Use planned, build-only, native-tested, failed and release-qualified as distinct states. Record translated runs separately. Record the reason for every missing result.

> **How a seventh target joins**  
> Start with 01–08. Port only missing platform services and packaging. Reuse the decoder and fixtures. Run through M3 and the applicable M5 checks. Add a device module only when there is hardware to qualify it.

## 29 / Locked inputs and dependencies

The values below anchor Phase I to the earlier architecture review. Keep the reference independent and the product dependency list small.

### Checkpoint identity

- **Repository** Qwen/Qwen2.5-0.5B-Instruct
- **Revision** 7ae557604adf67be50417f59c2c2f167def9a775
- **Model SHA-256** fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe

Qwen2.5-0.5B-Instruct has 24 layers, width 896, MLP width 4,864, 14 query heads, two KV heads and head width 64. The 151,936 output rows include padding. The tokenizer covers 151,665 IDs. The plain-text policy uses IDs 0 through 151,642 plus stops 151,643 and 151,645. The chat template may insert other input controls.

### Proposed dependency policy

C++20 owns inference. Use CMake and CTest for builds and testing. Bundle Hugging Face Tokenizers 0.21.4 through a private native adapter. The proposed adapter uses a Rust static library during packaging. End users need no Rust installation. Pin any JSON reader and digest library privately. Disable network features in shipped packages.

Offline reference tools may use high-precision numerical libraries. CUDA is optional and target-specific. Keep inference engines, BLAS implementations and framework inference calls out of the custom computation path.

### Model, build and device references

1. [Qwen checkpoint, tokenizer and generation settings](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)
2. [Qwen2 forward-pass conventions](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen2/modeling_qwen2.py)
3. [Safetensors format and byte offsets](https://github.com/safetensors/safetensors#format)
4. [CMake toolchains and cross-compilation](https://cmake.org/cmake/help/latest/manual/cmake-toolchains.7.html)
5. [CMake optional language checks](https://cmake.org/cmake/help/latest/module/CheckLanguage.html)
6. [CUDA device compilation targets](https://cmake.org/cmake/help/latest/prop_tgt/CUDA_ARCHITECTURES.html)
7. [CUDA driver compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/)
8. [Compute Sanitizer checks](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)
9. [Tokenizers 0.21.4](https://github.com/huggingface/tokenizers/releases/tag/v0.21.4)
10. [Rust static library linkage](https://doc.rust-lang.org/reference/linkage.html)

> **Keep third-party code at the boundary**  
> Use the tokenizer library for text handling only. Implement the decoder, numerical primitives, selection and cache management within the project. Record exact native features, licenses and linked runtime libraries.

## 30 / Assumptions to verify on real hosts

These sources explain the platform risks behind the revised tests. The package choices, resource limits and acceptance criteria are project proposals. There are no native results yet.

### Documentation used for the portability review

11. [Microsoft · 64-bit data models](https://learn.microsoft.com/en-us/windows/win32/winprog64/abstract-data-models)
12. [Microsoft · Ownership across DLL boundaries](https://learn.microsoft.com/en-us/cpp/c-runtime-library/potential-errors-passing-crt-objects-across-dll-boundaries?view=msvc-170)
13. [Microsoft · Console and redirected output](https://learn.microsoft.com/en-us/windows/console/writeconsole)
14. [Microsoft · Process and host architecture](https://learn.microsoft.com/en-us/windows/win32/api/wow64apiset/nf-wow64apiset-iswow64process2)
15. [Linux kernel · cgroup v2 limits](https://docs.kernel.org/admin-guide/cgroup-v2.html)
16. [Linux manual · Pipes and closed consumers](https://man7.org/linux/man-pages/man7/pipe.7.html)
17. [Apple · Building universal macOS binaries](https://developer.apple.com/documentation/apple-silicon/building-a-universal-macos-binary)
18. [Tokenizers 0.21.4 · Native features](https://raw.githubusercontent.com/huggingface/tokenizers/v0.21.4/tokenizers/Cargo.toml)
19. [NVIDIA · Minor version compatibility and PTX](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)
20. [GCC · C++ library ABI and versioning](https://gcc.gnu.org/onlinedocs/libstdc%2B%2B/manual/abi.html)

### Why these references matter

1. Windows’ data model, allocator boundaries, console redirection and process emulation require independent tests. See 11–14 and steps 03–08, 33 and 46.
2. A host memory report can exceed the limit applied to a Linux process. A consumer can close a pipe while output is being written. See 15–16 and steps 05, 26 and 32.
3. An Apple universal binary needs compatible code for each architecture. Native tokenizer dependencies extend the compiler and packaging matrix. See 17–18 and steps 06–08 and 34.
4. Matching driver versions alone cannot prove a CUDA image can run. C++ library versioning can also limit distribution. See 19–20 and steps 37–47.

### First review after implementation starts

Revisit the support matrix when the installed native text consumer passes. Compare the actual transitive dependency list, binary size and lowest verified CPU baseline with the intended floor. If a target fails, isolate the missing port or library before changing the decoder.

> **Status of this revision**  
> This is a design review of the original 44 tasks. The revised 52 tasks describe future work. No engine source, build configuration, executable, timing result or hardware qualification is part of this deliverable.
