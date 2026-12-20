# LLM inference engine implementation plan

**20 December 2026** · Revision 2 · 3 phases · 20 milestones · 160 tasks · Design only

**Goal** Build an offline decoder, test a memory-constrained 7B hybrid deployment and qualify serving and multi-GPU options on their actual hardware.

**Architecture** One model definition uses interchangeable backend operations. A runtime owns reservations and commits, while a frozen plan controls placement. Only the scheduler publishes completed tokens.

**Technology** C++20, CMake, CTest, a private native tokenizer adapter, custom CPU and GPU kernels, optional CUDA, Triton and HIP, and NCCL or RCCL for communication.

**Design basis** Inference Engine Blueprint v2 and Phase I Portable Inference Plan v2. Revision 2 keeps all 160 task IDs. Pages 69-76 add the first-token path, numerical fixtures, capacity model, state transitions, experiments and release rules. Section numbers match the PDF. All file paths are proposed locations.

## Global constraints

- Preserve scalar CPU execution, exact input identity and eager execution as reference paths.
- Implement core computation within the project. Use existing inference engines only in separate benchmark processes.
- Compare identical prefixes and stored precision before assessing quality. Check each memory pool before reservation.
- Test on native targets before claiming support. Report untested configurations and unsuccessful trials.

## Review focus

Fail a task on unchecked model bytes, stale completion, silent fallback, hidden memory costs or an invalid benchmark denominator. Open the matching page for the acceptance test.

## Navigation

[What you will build](#02--what-you-will-build) · [Two paths to a verified release](#03--two-paths-to-a-verified-release) · [How the repository grows](#31--how-the-repository-grows) · [The hybrid inference study](#32--the-hybrid-inference-study) · [Scale in independent tracks](#45--scale-in-independent-tracks) · [The latency contract](#63--the-latency-contract) · [Plan the work around available hardware](#66--plan-the-work-around-available-hardware) · [Make the result independently reviewable](#68--make-the-result-independently-reviewable)

[Get a correct token earlier](#69--get-a-correct-token-earlier) · [A first prediction you can check by hand](#70--a-first-prediction-you-can-check-by-hand) · [Find every split that fits both pools](#71--find-every-split-that-fits-both-pools) · [Who can publish or reclaim a token?](#72--who-can-publish-or-reclaim-a-token) · [Check every speculative exit](#73--check-every-speculative-exit) · [Can placement prediction beat a table?](#74--can-placement-prediction-beat-a-table) · [Keep throughput and latency comparable](#75--keep-throughput-and-latency-comparable) · [Separate progress from qualification](#76--separate-progress-from-qualification)

[M0](#09--define-the-portable-foundation) · [M1](#11--trust-only-the-validated-inputs) · [M2](#13--load-and-compute-within-bounds) · [M3](#15--admit-before-reserving-kv) · [M4](#18--discover-a-candidate-without-trusting-it) · [M5](#20--test-the-exact-package-that-will-ship)

[M6](#33--define-the-bytes-before-the-kernels) · [M7](#35--optimize-the-cpu-without-losing-portability) · [M8](#37--convert-a-sharded-model-within-a-cap) · [M9](#39--assign-every-byte-to-an-owner) · [M10](#41--give-the-simple-policy-a-fair-chance)

[M11](#46--reserve-complete-page-bundles) · [M12](#48--schedule-mixed-prompt-and-decode-work) · [M13](#50--share-only-immutable-prefix-pages) · [M14](#52--prove-greedy-verification-first) · [M15](#54--measure-the-links-and-route-replicas) · [M16](#56--shard-whole-attention-groups) · [M17](#58--add-a-separately-compiled-kernel-path) · [M18](#60--operate-safely-under-pressure) · [M19](#62--ship-a-result-someone-else-can-verify)

## 02 / What you will build

**Master plan · Master plan   /   Navigation**

Build a portable, offline decoder first. Then answer a measurable question on a small GPU. Does choosing the CPU/GPU split from timings outperform simply filling memory with GPU layers?

**Build order** Local decoder → hybrid study → serving and independent accelerator trials.

| Deliverable | What proves it works | Start here |
| --- | --- | --- |
| I. Local engine | Greedy Qwen2.5-0.5B-Instruct, raw and chat text, contiguous cache and one offline CPU release. Add a separately qualified custom CUDA path. | M0-M5 · 01-52 · pages 3-30 |
| II. Hybrid engine | Packed weights, bounded file loading and a single CPU/GPU cut. Compare placement policies on identical 7B traces. Publish an infeasibility result if a limit wins. | M6-M10 · 53-92 · pages 31-44 |
| III. Serving and devices | An eager continuous batcher first. Qualify graphs, speculation, multiple GPUs, Triton and HIP independently. Measure completed work under latency limits. | M11-M19 · 93-160 · pages 45-62 |
| Across all releases | Timing definitions, experiment design, failure tests, effort estimates, primary references and a reproducible demonstration. | Pages 63-68 |
| Revision 2 | First working slice, test vectors, placement calculator, transaction rules, experiment design and release checklist. | Pages 69-76 |

### How to work through the plan

Start on page 69 for the shortest path to a correct token. Each task names its location and pass condition. Begin with a failing test, implement the smallest passing change and record the result. Use the tracker to follow your release path. The worksheet on page 71 tests capacity assumptions.

> **Scope and evidence**  
> All 160 tasks are planned. No speed, hardware support or latency claim has been verified. The GTX 1650 is one case study. Ship only packages proven on their named targets. Existing inference engines are external benchmark processes only.

## 03 / Two paths to a verified release

**Phase I · Start here**

Build one offline, single-user Qwen2.5-0.5B-Instruct decoder. The CPU package has its own release path. A CUDA companion requires additional evidence on physical hardware.

**Build order** M0 → M1 → M2 → M3 → M4 → M5. The CPU package can go directly from M3 to its own M5 checks.

| Gate | Steps | Evidence required before moving on | Estimate |
| --- | --- | --- | --- |
| M0 | 01-08 | A clean CPU build, checked storage and an installed native text adapter. Record the optional GPU toolchain probe. | 3-5 days |
| M1 | 09-16 | A pinned model, exact text vectors, independent references and negative controls that fail where expected. | 5-8 days |
| M2 | 17-24 | A bounded load and one correct scalar prediction on tiny and real inputs before adding a cache. | 6-9 days |
| M3 | 25-36 | A CPU candidate streams text, respects limits and survives cancellation, I/O failures and reuse. | 6-10 days |
| M4 | 37-44 | Custom CUDA primitives, forced device parity and safe automatic selection on at least one real target. | 7-12 days |
| M5 | 45-52 | The frozen package passes the native correctness, reliability and measurement checks for its own target. | 4-7 days |

### How to use the plan

Page 69 separates work on the first token from package qualification. Read pages 4-8 for ownership. Pages 9-21 contain the 52 Phase I tasks. Pages 22-28 define the tests and pages 29-30 pin the inputs. The portable CPU artifact can go straight from M3 to M5. Full Phase I also needs the native CUDA checks in M4.

> **Planning estimate for one engineer**  
> Allow 24-39 working days for one CPU package or 31-51 with one CUDA target. These estimates exclude additional OS ports, waiting for hardware and tail confirmation. Re-estimate after M0 and the first real model load.

## 04 / What “portable” means here

**Phase I · Portability   /   Target matrix**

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

**Phase I · Portability   /   Failure tests**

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

**Phase I · Repository**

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

**Phase I · Architecture**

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

**Phase I · Architecture   /   Ownership**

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

**Phase I · M0   /   Build foundation**

Start with contracts that every loader and backend must obey. An unchecked tensor span is already a bug before the first numerical operation runs.

- [ ] **01 · Define the release contract**
  - **Location** docs/architecture/phase-1.md
  - **Work** Record the six targets on page 4. Limit each session to one active request with raw or single-user chat input, greedy decoding and 4,096 total positions. Pick one first native target. Track all other targets independently.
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

**Phase I · M0   /   Build foundation**

Steps 05-08 depend on 01-04. Prove each native build can support real text before spending weeks on arithmetic or discovering a packaging problem.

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
> Require the installed text test before package qualification. The isolated tiny numerical path on page 69 can start after core checks while the tokenizer adapter is in progress.

## 11 / Trust only the validated inputs

**Phase I · M1   /   Assets and reference**

Prepare assets after core and platform checks. Integrate the tokenizer after step 06. Validate the exact bytes that will become weights.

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

**Phase I · M1   /   Assets and reference**

Start tiny fixtures after 03-04. Real anchors depend on 09-10. Distinguish precision loss caused by the chosen storage format from bugs in the implementation.

- [ ] **13 · Specify the tiny model**
  - **Location** tests/fixtures/tiny/, docs/numerics/
  - **Work** Use two blocks, width 32, four query and two KV heads, head width eight, MLP width 48 and 64 vocabulary rows. Set local stop IDs 62 and 63. Freeze the asymmetric fixtures and ties on page 70. Include nonzero Q, K and V biases. Keep a separate real-shape grouped-attention case.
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
> Freeze the manifest, rounding ledger and page 24 gates. Tiny tests may run before the real-model pass. Keep numerical libraries in offline tools. Existing engines may be used only as external benchmark competitors.

## 13 / Load and compute within bounds

**Phase I · M2   /   CPU decoder**

For tiny inputs use the page 69 route. For the real model require M1 and reuse checked spans from M0. Keep every CPU primitive independent of a particular SIMD width, half instruction or vendor math library.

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

**Phase I · M2   /   CPU decoder**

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
  - **Work** First predict on the tiny IDs for 24a. Then run all 24 real layers on three short anchors for 24b. Bound recomputation scratch separately. Inject the step 16 errors into test-only operator variants one at a time. Save the first discrepancy in operator order and remove all fault controls from the release build.
  - **Pass when** Both 24a and 24b meet page 24 gates. Every mutation fails at its intended tensor. Archive raw logit errors and chosen IDs.

> **M2 exit**  
> Keep the full-prefix decoder as an independent execution mode for cache tests. It shares the mathematical definition with the cached path. The separate offline reference remains essential for detecting common errors.

## 15 / Admit before reserving KV

**Phase I · M3   /   CPU candidate**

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

**Phase I · M3   /   CPU candidate**

Steps 29-32 depend on admitted, chunked execution. Keep cache visibility separate from the time at which a client can read a text fragment.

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

**Phase I · M3   /   CPU candidate**

Steps 33-36 depend on a working stream. Test a real installation with a real checkpoint. The tiny fixture checks mechanics and cannot establish model fit or startup behavior.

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

**Phase I · M4   /   Optional CUDA**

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
> Only test fixtures can simulate a qualified GPU at this point. For release testing, freeze the eligible device list after steps 41-44. M5 must pass before that list ships.

## 19 / Qualify the custom kernels

**Phase I · M4   /   Optional CUDA**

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
  - **Work** Return one valid ID and completion status. Expose last-row scores in opt-in diagnostics. Compare the complete model on each native device with its forced CPU run. Define a bounded startup vector covering the required kernels. Enable the candidate policy for M5 only after forced device tests pass.
  - **Pass when** Hardware passes exact ties, error gates, streaming, cancellation and cleanup. Breaking the startup vector excludes the device from automatic use. The report proves which kernels ran.

> **M4 exit**  
> Freeze the intended device list and startup policy for M5. One real device supports a narrow claim. Require separate evidence across at least two GPU generations before describing coverage as broad.

## 20 / Test the exact package that will ship

**Phase I · M5   /   Verification**

Start after M3 for CPU and after M4 for CUDA. Run the following checks on the final archive, including the native tokenizer. Any change to shipped bytes creates a new candidate.

- [ ] **45 · Freeze identity before verification**
  - **Location** docs/support/, packaging/, docs/releases/
  - **Work** Finalize archive contents, notices, signing where applicable and runtime dependencies. Record source revision, archive digest, compiler flags, host and target triples, tokenizer lock, tested OS and CPU floor. Add device, driver and image list for CUDA.
  - **Pass when** Create a separate evidence record per package and backend. Inspect the architecture and dependencies of every binary. A change to any packaged library invalidates the previous archive’s sign-off for the new build.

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

**Phase I · M5   /   Release decision**

Finish steps 45-48 for each candidate first. Keep CPU, CUDA, portability and performance decisions separate so a local success cannot turn into a universal claim.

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
  - **Pass when** Close only the tested route using page 76. Missing rows stay open. Full Phase I includes one native CUDA target. Keep the eager CPU baseline permanently available.

> **Final demonstration**  
> Stream the same offline prompt on a CPU-only target and a qualified CUDA host. Show forced CPU, forced CUDA, a rejected unavailable device and one cancelled request followed by a clean retry. Include the worst numeric discrepancy and raw timing report.

## 22 / A model that loads can still fail

**Phase I · Engineering checks   /   Memory**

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

**Phase I · Engineering checks**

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

**Phase I · Testing strategy   /   Numerical gates**

Freeze proposed limits using separate calibration inputs before opening held-out cases. Compare the same teacher-forced prefix on all paths. A free-running sequence can diverge after a single near tie.

| Comparison | Reference | Proposed acceptance rule |
| --- | --- | --- |
| Structure and text | Pinned bytes, roles, shapes, positions, prompt IDs and normalized output. | Exact. Invalid control input, wrong revision or malformed metadata fails before execution. |
| Scalar operators | Independent FP64 on small, well-scaled inputs. | Each absolute error ≤ 0.00001 + 0.0001 × absolute reference. Reject unexpected nonfinite values. Half-conversion fixtures compare bit patterns. |
| Storage drift | Source BF16 weights widened to FP32 with unrounded KV versus the FP16-rounded reference. | Record logit drift, top-ID changes, margins and nonfinite values separately. Review any high-margin flip before accepting the storage policy. |
| Engine fidelity | FP32 computation on the same FP16-rounded weights and KV. Compare all raw logits. | Maximum absolute error ≤ 0.05 and, on nonzero references, relative L2 ≤ 0.001 and cosine ≥ 0.9999. For a zero reference use only the absolute limit. Reject a zero result against a nonzero row. |
| Greedy choice | Apply the same valid-ID mask after raw comparison. | Exact choice for a valid reference margin above 0.10. Report all closer mismatches. Lower ID wins exact ties. Same deterministic path must repeat. |
| Cache and device | Independent values, full recomputation and cached runs, including chunked prefill. | Exact positions and lengths. Check isolated KV rounding bits from fixed FP32 inputs. Freeze layer limits on independent calibration data. Keep discrepancies for review. Apply raw-logit limits on every selected row. |

### Find the first error

Start at file identity, positions, dtype and layout. Compare projections, rotation, cache rows, attention and residuals layer by layer. Record the first operator, shape, row, backend, worst error and smallest failing prefix. A changed threshold requires a rationale and fresh held-out data.

> **Why the 0.10 margin matters**  
> With each score bounded by 0.05, two scores can move toward each other by at most 0.10. A larger gap cannot reverse under that bound. This explains the exact winner check independently of observed test errors.

## 25 / When fallback is safe

**Phase I · Testing strategy   /   State transitions**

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

**Phase I · Testing strategy   /   Automation**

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

**Phase I · Testing strategy   /   Measurement**

Use the same host’s CPU run as a reference. Match model, token stream, precision and resources except for the named intervention. Record the difference under test.

| Workload | Protocol | Measurements |
| --- | --- | --- |
| Cold startup | Five fresh processes. Record OS file-cache state if known. | Startup, model ready, first visible text, peak host and device memory. |
| Warm development | 10 warmups and 100 attempts per case. Use 128 input IDs and 64 outputs. Also run the blueprint’s 32, 128, 512, 1,024 and 3,968 inputs with 128 outputs where admitted. | Median, p95 and worst TTFT, TPOT and longest visible pause per request. Split prefill, decode and time waiting on the consumer. |
| Capacity | Run 3,968 + 128 once before timing. Test 4,095 + 1 and 4,095 + 2 separately. | Admission decision, maximum position, peak bytes, clean release and rejection reason. |
| External baseline | Use a separate benchmark process. Alternate order. Record unavoidable mismatches. | Report a speedup only for comparable runs. Never call an external engine inside product kernels or the oracle. |

### Metric definitions

Use one client monotonic clock. TTFT runs from local submission to first nonempty text. Also log first committed ID. TPOT is time between first and last delivered IDs divided by the number of intervals. IDs in one fragment share a timestamp. Report one-token and empty results separately. Measure gaps between successive nonempty fragments. Report decode rate as subsequent IDs per elapsed decode second.

Use actual generation with a declared stop mask for fixed lengths. Keep prescribed-ID replay and natural generation separate as on page 75. Keep natural stops separate. Log every attempt, timeout, rejected request and error. Save benchmark fixture IDs, per-event timestamps, build and model digests, hardware, thread count, power state, chunk size and precision. Profile separately.

> **No p99 claim from 100 requests**  
> To claim a service target, use the blueprint’s confirmation protocol. Freeze the candidate and limits, run three fresh seeds of 10,000 offered requests each per profile, include all outcomes and report 95% time-block intervals and joint success.

## 28 / What earns a support label?

**Phase I · Release checklist**

Each published artifact needs its own matching report. A Windows CPU pass gives no evidence about a Linux loader, an ARM64 dependency or a CUDA kernel.

### Four separate decisions

| Claim | Required evidence |
| --- | --- |
| CPU release | M0-M3 plus M5 on one native target. Verify text, numerical errors, installation, memory, cancellation and timing from the frozen archive. |
| Full Phase I | A qualified CPU package, one external baseline and M4 plus M5 on at least one real CUDA target. Keep the CPU-only package usable without any vendor stack. |
| Portability | Require at least one native x86-64 and one native ARM64 CPU report to demonstrate both architectures. Name every supported OS and architecture pair individually. All six claims require all six reports. |
| Performance | Publish measured data with hardware and workload identity. Broad CUDA coverage requires at least two tested generations. A tail-latency claim requires its own confirmation protocol. |

### Required support record

1. Identify package digest, source revision, dependency locks, build flags, runtime floors, target triple, process architecture and execution mode. Include driver and compiled images when applicable.
2. Attach exact asset and fixture digests, deterministic repeats, worst errors, near ties, mutation outcomes, cancellation history, memory profiles and the smallest real profile exercised.
3. Attach raw timing data, reference configurations and exclusions, clean installation record, known failures and reproduction instructions. Keep downloaded weights and private prompts out of source control.
4. Use planned, build-only, native-tested, failed and release-qualified as distinct states. Record translated runs separately. Record the reason for every missing result.

> **How a seventh target joins**  
> Start with 01-08. Port only missing platform services and packaging. Reuse the decoder and fixtures. Run through M3 and the applicable M5 checks. Add a device module only when there is hardware to qualify it.

## 29 / Locked inputs and dependencies

**Phase I · Reference**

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

**Phase I · Reference   /   Platform review**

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

1. Windows’ data model, allocator boundaries, console redirection and process emulation require independent tests. See 11-14 and steps 03-08, 33 and 46.
2. A host memory report can exceed the limit applied to a Linux process. A consumer can close a pipe while output is being written. See 15-16 and steps 05, 26 and 32.
3. An Apple universal binary needs compatible code for each architecture. Native tokenizer dependencies extend the compiler and packaging matrix. See 17-18 and steps 06-08 and 34.
4. Matching driver versions alone cannot prove a CUDA image can run. C++ library versioning can also limit distribution. See 19-20 and steps 37-47.

### First review after implementation starts

Revisit the support matrix when the installed native text consumer passes. Compare the actual transitive dependency list, binary size and lowest verified CPU baseline with the intended floor. If a target fails, isolate the missing port or library before changing the decoder.

> **Before adding packed weights**  
> Save the 0.5B prompt IDs, full last-row scores, native CPU and CUDA manifests, event traces and allocation peaks. These become the comparison set for the next phase. Keep the scalar path runnable even after optimized paths ship.

## 31 / How the repository grows

**Phase II · Architecture   /   Extension points**

Extend the folders on page 6 as the first tests land. Keep the public session interface and one decoder. Let the planner choose physical layouts and device owners before accepting work.

| Proposed location | Consumes | Owns and produces |
| --- | --- | --- |
| src/core/quant/ | Core numeric types | Canonical W8 and W4 formats, checked group counts, rounding and reference unpacking. |
| tools/convert/ and src/store/mapped/ | Format rules, store and platform | Offline conversion, immutable files and lifetime-bound mapped or buffered views. |
| src/backends/ | Kernel contract, core formats | Separate cpu/simd/, cuda/, hip/ and triton/ implementations. Each declares layouts, scratch and completion. |
| src/runtime/placement/ | Capabilities, approved layouts, measured costs | A frozen plan with block ownership, transfer edges and per-pool reservations. No request-time model migration. |
| src/runtime/cache/ and scheduler/ | Plan, logical token ranges and backend events | Page leases, prefix identity, deadlines, admission and execution batches. The runtime owns commit. |
| src/runtime/speculative/ | Sampling, decoder and cache transaction | Private verification suffix, proposal state and the accepted prefix. Only the scheduler publishes tokens. |
| src/distributed/ | Backend transport adapters and ordered step descriptions | Rank membership, collectives, stage messages, a single leader and fail-stop group teardown. |
| apps/server/ and src/service/ | Public session API and router | Transport, bounded streams, routing and terminal responses. The decoder never imports network code. |
| benchmarks/ and tests/ | Installed APIs and separately built probes | Replays, raw events, differential tests, hardware records and release evidence. |

> **Boundary that survives all three phases**  
> A step carries request ID, epoch, plan generation, step number, absolute positions and writable ranges. Every owner supplies a completion record. Only matching successful records may advance cache length and sampler state.

## 32 / The hybrid inference study

**Phase II · Phase II   /   Milestones**

Start the packed CPU work after M5 on CPU. The hybrid demonstration requires M4 and a qualified CUDA package. An independent CPU-only packed or mapped release can ship sooner.

**Handoff** CPU embedding and prefix → FP32 residual transfer → GPU suffix and head → selected ID and status → next CPU step after commit.

| Gate | Steps | Depends on | Exit evidence |
| --- | --- | --- | --- |
| M6 · Formats | 53-60 | M5 CPU | A scalar packed decoder, exact bytes and a quality evaluation against the source model. |
| M7 · Kernels | 61-68 | M6, plus CUDA for 65-67 | SIMD and device panels, 7B feasibility and a measured bottleneck. |
| M8 · Mapping | 69-76 | M6, can run alongside M7 | Bounded conversion of four shards, immutable loading and warm residency checks. |
| M9 · Hybrid | 77-84 | M7 and M8 | A single split with correct boundary activations, reservations and a paired overlap trace. |
| M10 · Placement | 85-92 | M9 | A fair comparison with the tuned maximum-layer baseline and a documented choice or miss. |

### The first controlled comparison

Use one 4,096-position reservation, W4 groups of 64, FP16 KV and a 128-token prompt with 64 output positions. Fix overlap policy, power mode and worker visibility. Keep graph replay, speculation, prefix hits and request batching off. Test both the maximum-layer rule and a measured lookup table on page 74.

> **If the 7B case fails**  
> Preserve the refusal or latency miss. Prove split correctness using the smaller model and a constrained budget. Test the 7B case again on a capable host before claiming a 7B result. Serving can reuse a qualified smaller model.

## 33 / Define the bytes before the kernels

**Phase II · M6   /   Quantized weights**

Use one exact description of each packed representation. Let different processors optimize reads without changing what a packed value means.

- [ ] **53 · Specify the canonical matrix layout**
  - **Location** docs/formats/weights.md, src/core/quant/
  - **Work** Use output rows by input columns. Group along each row, starting at 64. Store logical width, padded width, group count, separate aligned scale plane and alias identity. Keep bias and normalization in FP16.
  - **Pass when** For widths 1, 63, 64 and 65 the two independent size calculations agree. Overflows fail before a buffer is allocated.

- [ ] **54 · Define a single rounding rule**
  - **Location** src/core/quant/, tests/quant/scales/
  - **Work** Divide maximum absolute magnitude by 127 or 7. For nonzero groups floor the scale at the smallest positive half, round to FP16, then divide by that stored scale. Round ties to even and clamp symmetrically. Use scale one for an all-zero group.
  - **Pass when** Tiny nonzero, halfway, all-zero and saturated examples have exact expected bytes. Reject nonfinite input and overflowing scales.

- [ ] **55 · Freeze W8 and W4 byte fixtures**
  - **Location** tests/fixtures/packed/, tools/reference/
  - **Work** Use signed two’s-complement bytes and nibbles. Put the earlier W4 element in the low half. Reserve negative 128 and negative eight. Zero-pad tails and exclude padding from scale statistics.
  - **Pass when** With scale one, W4 values +7 and -7 form byte 0x97. Test every valid code pair, forbidden codes, byte order and truncated planes.

- [ ] **56 · Verify independent reconstruction**
  - **Location** src/core/quant/, tests/quant/roundtrip/
  - **Work** Write the scalar packer and decoder against the frozen bytes. Reconstruct from a reference reader that shares no indexing helper. Vary row stride, starting offset, partial groups and alignment.
  - **Pass when** Codes and scales agree exactly. Reconstructed values agree after the declared conversion. A swapped nibble or shifted scale must fail.

> **M6 checkpoint**  
> Give each new layout a version. Preserve the canonical artifact when experimenting with device-specific reordering. Reject an unknown required format before a kernel runs.

## 34 / Distinguish storage loss from a bug

**Phase II · M6   /   Scalar path and quality**

First compare arithmetic on the same stored values. Then measure how far the lower precision moves the model away from the original source.

- [ ] **57 · Add packed lookup and decode**
  - **Location** src/backends/cpu/packed/, tests/operators/
  - **Work** Gather one token row directly. Multiply packed rows by one FP32 vector using group scales and bounded temporary storage. Test a tied embedding and output head plus an independent head.
  - **Pass when** Use an independent unpacker and an FP64 dot product on small groups. Check zero rows, odd tails and a dominant last element. No full dequantized matrix appears in production.

- [ ] **58 · Add packed prefill and selected logits**
  - **Location** src/backends/cpu/packed/, tests/decoder/
  - **Work** Apply the same format to several input rows with bounded panels. Keep the FP16 KV boundary. Project to the vocabulary only at requested token positions, including the last prompt row.
  - **Pass when** One-row and batched projections agree within the frozen tolerances. Forced identical prefixes match the same-format reference at the first, middle and last layer.

- [ ] **59 · Build the corpus scoring path**
  - **Location** tools/evaluation/, tests/quality/
  - **Work** Pin the dataset on page 67. Stream the windows on page 43 and score each target once without a generation mask. Accumulate log loss in high precision. Reproduce the full sequence on a small hand-checked corpus.
  - **Pass when** The scored count equals token count minus one, including the final partial window. Reject a shifted label, duplicated stride or omitted final target.

- [ ] **60 · Approve a format shortlist**
  - **Location** docs/verification/quality/, benchmarks/quality/
  - **Work** Compare FP16, W8 group 64, W4 groups 32 and 64, then mixed W4 with a W8 head. On 0.5B keep the tied input matrix in that same format. Save memory, quality and task failures per profile.
  - **Pass when** Each profile has a validation decision and a source baseline. Final test data remain sealed until configuration freeze. Repeat for 7B at 76.

> **M6 exit**  
> Maintain a list of eligible formats by model, context and cache representation. If W4 fails quality, use W8 or a measured mixed configuration and recompute capacity.

## 35 / Optimize the CPU without losing portability

**Phase II · M7   /   CPU optimization**

Start from the M6 scalar path. Tune one bottleneck at a time on each CPU family and keep the generic binary runnable on baseline machines.

- [ ] **61 · Build capability-based dispatch**
  - **Location** src/platform/devices/, src/backends/cpu/dispatch/
  - **Work** Compile optimized units separately. Check CPU and OS vector support. Treat AVX2, FMA and F16C as distinct requirements. Add an ARM64 Advanced SIMD path only where the operation and build target support it.
  - **Pass when** Force scalar, hide individual features and simulate an unavailable path. Generic code never executes an instruction beyond the declared floor.

- [ ] **62 · Optimize packed matrix-vector products**
  - **Location** src/backends/cpu/simd/, benchmarks/cpu/decode/
  - **Work** Unpack bytes or nibbles into registers. Compare two or four adjacent output rows and independent accumulators. Apply each scale to the correct group. Keep unaligned starts and scalar tails legal.
  - **Pass when** Widths around vector and group boundaries match scalar results. Report cycles per element, useful bytes per second and unpack cost at equal thread counts.

- [ ] **63 · Tile the prompt path**
  - **Location** src/backends/cpu/prefill/, benchmarks/cpu/panels/
  - **Work** Start with 4 by 8 and 8 by 8 microtiles and panels of 64, 128 and 256. Limit panel storage per worker. Include packing and final partial tiles in time measurements.
  - **Pass when** Lengths 1, 7, 32, 33 and 128 produce matching rows. The winning panel improves total prefill for a named shape without exceeding scratch.

- [ ] **64 · Test a persistent worker pool**
  - **Location** src/backends/cpu/workers/, tests/concurrency/
  - **Work** Assign independent rows, private scratch and separated counters. Sweep one to the usable core count including 2, 3, 4 and 8 where available. Reserve host time for launch and delivery. Test failure and close during a job.
  - **Pass when** More workers than rows, repeated cancellation and idle shutdown leave no lost wakeup. Compare sustained wall time and tail gaps with GPU activity.

> **M7 checkpoint**  
> Publish scalar versus SIMD at one worker before reporting scaling. A tuned x86 result cannot select the ARM64 implementation. Test each ISA on its actual target.

## 36 / Test the expensive shapes early

**Phase II · M7   /   Packed CUDA and feasibility**

Use an isolated device runner after CUDA qualification. The CPU feasibility panel can proceed independently. A fast tiny model cannot predict a 7B prompt.

- [ ] **65 · Write a warp-based packed decode kernel**
  - **Location** src/backends/cuda/kernels/packed/, tests/device/quant/
  - **Work** Start with one warp per output row, four or eight warps per block and one or two rows per warp. Read contiguous codes, unpack and scale in registers, accumulate in FP32 and reduce in a defined order.
  - **Pass when** Compare raw rows with the packed scalar reference on partial groups, odd widths and real shapes. Run device memory and synchronization diagnostics.

- [ ] **66 · Tile packed device prefill**
  - **Location** src/backends/cuda/kernels/prefill/, benchmarks/gpu/
  - **Work** Start with 32 by 32 output tiles and depth 16. Compare 32 by 64 and depth 32. Mask loads and stores while preserving barriers. Record register pressure, spills and traffic.
  - **Pass when** Partial tiles, one-token fallback and multi-row outputs agree. Include conversion and launch time. Select a tested fallback for unsupported shapes.

- [ ] **67 · Profile attention, fusion and the head**
  - **Location** src/backends/cuda/kernels/, benchmarks/ablation/
  - **Work** Time separate QKV, rotary, cache append, residual normalization, gate product and final projection. Trial one fusion at a time. Keep the residual live and preserve the defined rounding boundary.
  - **Pass when** Match layer checkpoints and report head time separately. Retain a fusion only if end-to-end improvement survives a paired test with stable memory use.

- [ ] **68 · Run the 7B feasibility screen**
  - **Location** benchmarks/feasibility/, docs/decisions/
  - **Work** Benchmark the seven projections at actual 7B shapes, 128 tokens and 11 CPU layers with working data larger than cache. Repeat warm runs under combined host and GPU activity. Use page 44 for the stop rule.
  - **Pass when** Record useful throughput and elapsed projection time. Distinguish a preliminary warning from a confirmed miss. Select the next split or smaller model explicitly.

> **M7 exit**  
> Freeze the best safe implementations and retain their scalar comparators. Record the actual CPU, driver, device, power state, worker count and memory peaks for M9.

## 37 / Convert a sharded model within a cap

**Phase II · M8   /   Edge loading**

Begin after M6. The 7B source holds over 14 GiB of BF16 weights. Avoid holding the source, unpacked floats and packed target in memory together.

- [ ] **69 · Verify the 7B model contract**
  - **Location** assets/manifests/, src/models/qwen2/config/, tests/model/
  - **Work** Pin the revision on page 67. Check the index, four shards and 339 physical tensors. Require 28 blocks, width 3,584, MLP 18,944, 28 query heads, four KV heads of width 128 and an untied 152,064-row head.
  - **Pass when** All 7,615,616,512 parameters reconcile. A duplicate role across shards, missing shard, wrong bias or accidental tying fails before conversion.

- [ ] **70 · Specify the mapped artifact**
  - **Location** docs/formats/mapped.md, src/store/manifest/
  - **Work** Record magic, version, flags, little-endian fields, model and tokenizer identity, tensor roles, aliases, logical and padded shapes, layouts, offsets and digests. Align segment starts to 4 KiB and internal planes to 128 bytes.
  - **Pass when** An independent reader rejects wrong versions, alias cycles, overflow, illegal overlap, a missing finish record and trailing bytes. Count padding in the exact extent.

- [ ] **71 · Convert bounded tiles**
  - **Location** tools/convert/, tests/conversion/
  - **Work** Stream one source shard at a time into predetermined layer-major segments in a temporary file. Limit incremental converter memory to a proposed 512 MiB. Verify input digests during conversion and patch final directory metadata only after success.
  - **Pass when** A memory trace shows no full-shard materialization. Small conversions match the frozen packer byte for byte. Worker count does not change canonical output.

- [ ] **72 · Publish immutable versions safely**
  - **Location** tools/convert/publish/, tests/install/
  - **Work** Preflight space for inputs, temporary output and rollback. Finalize and verify bytes on the destination filesystem. Publish a versioned name and switch the active manifest safely using platform-specific replacement.
  - **Pass when** Interrupt at every stage, exhaust disk and keep the old file mapped on Windows. Recovery selects either a complete verified new version or the prior version.

> **M8 checkpoint**  
> Make conversion reproducible offline. Store source revisions, shard lengths, conversion options and output digest. Exclude weights and generated artifacts from version control.

## 38 / Prove residency and quality

**Phase II · M8   /   Mapped execution**

A valid mapping proves that the process can address a file. The working set must also stay resident during a warm run. Record the difference.

- [ ] **73 · Load read-only views safely**
  - **Location** src/store/mapped/, src/platform/files/, tests/mapping/
  - **Work** Round the view offset down to the OS granularity and retain the leading delta. Use native Windows or POSIX views. Keep the file generation alive through the last view and device copy. Offer bounded buffered reads when mapping is unavailable.
  - **Pass when** Run a simulated 64 KiB granularity with a 4 KiB segment. Compare both loaders, arbitrary offsets, partial final pages and unmap after a delayed copy.

- [ ] **74 · Separate trust and readiness**
  - **Location** src/store/verification/, tests/mapping/
  - **Work** Verify supplied artifacts fully before execution. For approved immutable local files verify the directory and each payload region before first use. Track metadata ready, verified bytes, first touch, pre-touch and first visible text.
  - **Pass when** A corrupt late segment cannot reach a kernel. Reject changing files and stale manifests. Warm timing starts only after the declared verification and residency policy.

- [ ] **75 · Account for real working sets**
  - **Location** src/runtime/planning/, benchmarks/loading/
  - **Work** Charge CPU-resident pages, host KV, two bounded pinned staging buffers, private scratch and device allocations to the correct pools. Measure resident bytes, hard faults, file reads and copy completion across repeated requests.
  - **Pass when** A mapped size alone never counts as resident memory. Recurrent model reads fail warm-residency qualification. Label a cold or streaming-only baseline explicitly.

- [ ] **76 · Repeat the quality screen for 7B**
  - **Location** tools/evaluation/, tests/fixtures/qwen7b/, docs/verification/
  - **Work** Stream layers over fixed evaluation batches or use a larger host. Build source and independently unpacked references. Compare 7B logits, tokenizer controls and the page 43 validation metrics for each candidate.
  - **Pass when** Save boundary rows on both sides of representative cuts. Only approved formats enter placement search. Record any unscored profile as pending.

> **M8 exit**  
> The mapped CPU path may ship for models that fit. A 7B reference run on a large machine is useful for correctness. Keep its timings separate from local performance.

## 39 / Assign every byte to an owner

**Phase II · M9   /   Hybrid execution**

Combine M7 and M8. Replace the single-device plan with a static list of contiguous block ranges and explicit transfers. Keep one model definition and one commit point.

- [ ] **77 · Enumerate legal layer cuts**
  - **Location** src/runtime/placement/, tests/placement/
  - **Work** Enumerate all supported contiguous cuts. For 7B keep embedding and early layers on CPU, remaining layers, final norm and head on GPU. Define CPU-only and full-device endpoints separately. Count tied copies on each owner if replication is required.
  - **Pass when** Each block appears exactly once. Unsupported formats and impossible cuts are rejected with named constraints. The summed per-owner payload matches the actual directory.

- [ ] **78 · Enforce joint memory admission**
  - **Location** src/runtime/planning/, tests/memory/
  - **Work** Apply the full requested reservation and peak lifetime checks to every pool. Include alignment, scratch, warmup, staging and free margin. Use the tighter reliable platform and device limit. Prevent two requests spending the same available space.
  - **Pass when** Exact-fit and one-byte-short tests run on each owner. Use synthetic simultaneous reservations for page 44. Reject the second at 17 GPU layers. Repeat on real slots at M11.

- [ ] **79 · Stage immutable weights once**
  - **Location** src/runtime/placement/load/, tests/hybrid/
  - **Work** Load the selected range in bounded tiles. Release the source view only after its final consumer. Warm the largest planned shape, recheck limits and record the new headroom. Keep the generation fixed until drain.
  - **Pass when** A partial copy failure releases the candidate. The hot path has no routine weight transfer per token. An over-budget warmup cannot enable admissions.

- [ ] **80 · Execute one serialized boundary**
  - **Location** src/runtime/placement/transfer/, tests/hybrid/
  - **Work** Send an FP32 residual row with position, request, step and plan identity. For 7B the row contains 3,584 values. Select the token on the final owner and return the ID and completion status.
  - **Pass when** At the cut, after the first GPU layer and at logits, compare with same-format unpartitioned execution. A mismatched step or late ID cannot commit.

> **M9 checkpoint**  
> Start with contiguous per-owner KV. Compare the tiny split, 0.5B and then 7B. Identify output-head placement and every required transfer explicitly.

## 40 / Overlap only independent work

**Phase II · M9   /   Overlap scheduling**

Use the serialized path as a correctness reference. Pipeline independent prompt chunks without violating the order of causal reads or a request’s next-token dependency.

- [ ] **81 · Commit across owners**
  - **Location** src/runtime/session/, tests/hybrid/transactions/
  - **Work** Reserve write intervals on both owners. Keep the prior valid length visible until all completions agree. On partial failure use the page 72 retirement rule. Keep delivered bytes and finish once.
  - **Pass when** Delay one owner, fail the other and cancel at each phase. No stale completion can publish a token, advance a cache or free a buffer in use.

- [ ] **82 · Trace a serialized request**
  - **Location** benchmarks/traces/, tests/timing/
  - **Work** Mark CPU projection, host staging, transfer, GPU suffix, head, ID return, detokenization and visible flush. Use a shared request ID, host intervals and calibrated device timestamps. Quantify tracing overhead separately.
  - **Pass when** Recover the dependency chain from raw records. End-to-end elapsed time reconciles with waits and active intervals without adding overlapping durations twice.

- [ ] **83 · Pipeline two prompt buffers**
  - **Location** src/runtime/placement/pipeline/, tests/hybrid/overlap/
  - **Work** Use two pinned host buffers, a copy stream and a compute stream. Wait for a free slot, then copy after CPU production. Launch a GPU chunk after its copy and prior GPU cache writes. Release each buffer after its last reader.
  - **Pass when** Compare chunks 1, 16, 32 and 128 with serialized execution. Inject late copies, reused slots and cancellation. No next decode begins before its required ID.

- [ ] **84 · Decide whether overlap helps**
  - **Location** benchmarks/ablation/, docs/decisions/overlap.md
  - **Work** Alternate serialized and overlapped runs at equal work. Report pipeline fill, steady portion, drain, device waits, peak bytes, TTFT and maximum visible gap. Include temperature drift.
  - **Pass when** An overlap claim needs a shorter measured critical path at equal correctness and acceptable tails. If contention wins, retain serialized execution and explain why.

> **M9 exit**  
> Freeze one overlap setting before comparing placement policies. A dependent single-token loop offers no independent next token to hide its own CPU/GPU handoff.

## 41 / Give the simple policy a fair chance

**Phase II · M10   /   Placement experiment**

Use page 44 to screen impossible candidates. Ask whether timing information improves the choice beyond the largest feasible GPU suffix.

- [ ] **85 · Preregister the search grid**
  - **Location** benchmarks/placement/grid/, docs/experiments/placement.md
  - **Work** Use one 4K slot, W4 group 64, FP16 KV, 128 input and 64 output tokens. Try 15, 16 or 17 GPU blocks, 2, 3 or 4 workers and chunks of 32 or 128. Freeze remaining variables. Include the lookup baseline on page 74.
  - **Pass when** List all 18 candidates before screening. Preserve every rejection reason. For other hosts declare a new grid before collecting any outcome data.

- [ ] **86 · Collect paired calibration traces**
  - **Location** benchmarks/placement/calibration/, tests/replay/
  - **Work** Use 100 calibration requests per feasible candidate. Save prompt IDs, seeds, cancellation state, power and joint stage times. Alternate order. Bucket by placement, shape, length, thread count and power state.
  - **Pass when** All policies see the same calibration traces and total tuning time. Reserve independent development data for comparator selection. Keep confirmation traces sealed. Unknown buckets retain a safe eager plan.

- [ ] **87 · Tune the simple policy**
  - **Location** src/runtime/placement/static/, tests/placement/
  - **Work** Choose the largest feasible GPU suffix. Within that suffix tune CPU workers and prompt chunk by p95 longest gap, subject to first-token and per-token screens. Break ties by free headroom and simplicity.
  - **Pass when** The baseline can choose its best worker count and chunk. It obeys the same loader, thermal, memory and quality limits as the candidate.

- [ ] **88 · Predict from the joint timeline**
  - **Location** src/runtime/placement/profile/, tests/placement/
  - **Work** Estimate serialized decode and overlap-aware prefill from joint samples. For each chunk account for CPU finish, copy availability and prior GPU finish. Score the same feasible grid. Never add marginal p99 values.
  - **Pass when** Synthetic traces with a slow copy or swapped bottleneck choose the expected cut. Save prediction error and the chosen plan before revealing held-out results.

> **M10 checkpoint**  
> Keep plan selection at load or drain. A request may receive a clear refusal or use a smaller allowed scratch tile. It cannot silently move live layers.

## 42 / Publish a result even when the plan loses

**Phase II · M10   /   Controlled comparison**

Compare both frozen choices on fresh requests. Retrospective best performance is a diagnostic. It must never influence an already reported choice.

- [ ] **89 · Rank held-out alternatives**
  - **Location** benchmarks/placement/holdout/, docs/experiments/
  - **Work** Compare all three frozen choices and the feasible grid on disjoint exploratory traces. Calculate selection error relative to the best measured eligible candidate. Record calibration time and expected repayment in requests if mean time falls.
  - **Pass when** Results separate measured best, predicted choice and tuned static choice. Reopening tuning invalidates held-out status and requires new data.

- [ ] **90 · Confirm the primary outcome**
  - **Location** benchmarks/placement/confirm/, docs/verification/
  - **Work** Use pages 63-64. Keep a predictor only with at least 10% lower p99 maximum gap than the preselected simpler comparator, a paired 95% interval excluding zero and all page 64 gates. Report both simpler results.
  - **Pass when** Identical choices tie. Missing evidence stays exploratory. Page 74 sets the primary comparison. If improvement is absent, deploy the simpler eligible policy and preserve the trace.

- [ ] **91 · Check sensitivity without moving the goal**
  - **Location** benchmarks/placement/sensitivity/, tests/memory/
  - **Work** Rebuild the grid for a 2K reservation, two slots or W4 group 32. Re-evaluate residency and quality. Keep changed conditions and results separate from the original experiment.
  - **Pass when** Document how many layers, requests and scratch bytes fit under each assumption. A second slot that exceeds either pool fails cleanly.

- [ ] **92 · Package the Phase II result**
  - **Location** packaging/, docs/releases/, docs/decisions/
  - **Work** Repeat M5 for the packed or mapped build. Publish a memory-versus-split chart, a serialized and overlapped timeline, quality table, run manifest and the strongest negative result. Retain the working Phase I package.
  - **Pass when** A clean host can reproduce the selected profile or a documented refusal. The report distinguishes 7B feasibility, local deployment and statistical confirmation.

> **M10 exit**  
> An unsuccessful hypothesis can close the study. Never claim the larger model ran from planner arithmetic alone. Start serving work from the latest verified package.

## 43 / Measure the cost of quantization

**Phase II · Phase II   /   Acceptance tests**

Count model bytes, arithmetic error and language quality separately. A model can reproduce the packed format exactly and still lose enough quality to be unsuitable.

| Candidate | Storage per matrix value | Proposed quality ceiling |
| --- | --- | --- |
| FP16 | 2 bytes | Relative perplexity increase at most 0.5% |
| W8, group 64 | 1 byte plus 2/64 bytes for a scale | At most 1% |
| W4, group 32 | 0.5 byte plus 2/32 bytes | At most 5% |
| W4, group 64 | 0.5 byte plus 2/64 bytes | At most 5% |
| W4 with W8 head | Charge each tensor at its actual precision. | Use the W4 gate. Record changes by task family. |

### A reproducible scorer

1. Pin WikiText-2 raw v1 [22]. Choose settings on validation. Open the test split only after freezing finalists. Join rows in order with a newline including empty rows. Encode without a chat template and save the token digest.
2. Use windows of 2,048 tokens, stride 512. Score targets 1 through 2,047 in the first full window. Then score only new targets including the final partial window. Stop once the last target has been scored. Handle a short corpus in a single window.
3. Compute the mean negative log likelihood across targets, then exponentiate. Use the full raw model logits and no generation filters. Compare with the independent FP32 reference from BF16 source values using identical contexts.
4. Freeze 20 prompts each for prose, code, arithmetic, multilingual text and retrieval. Blind the prose review, isolate code tests and use fixed answer keys elsewhere. Review every new failure by category before promoting a format.

> **Approval record**  
> Save bytes including padding, relative perplexity change, individual prompt outcomes, unpack time and supported shapes. Logit tolerances on page 24 apply against the same stored precision. They cannot establish model quality.

## 44 / Why one more layer can fail

**Phase II · Phase II   /   Worked example**

Use the Placement worksheet and the instructions on page 71. Recompute exact bytes from the packed directory and live device limits before a real allocation.

### Example for Qwen2.5-7B-Instruct

Assume 3,290.75 MiB available on one initialized device. Leave 512 MiB free and reserve 256 MiB for runtime resources. This yields 2,522.75 MiB for weights and KV. Use a separate 2,626 MiB host allowance. These example limits came from the initial local study and do not define defaults.

| 4K slots | Feasible GPU layers | GPU at upper cut | CPU at upper cut |
| --- | --- | --- | --- |
| 1 | 10 to 17 | 2,419.70 MiB | 1,663.14 MiB |
| 2 | 11 to 16 | 2,421.61 MiB | 1,885.23 MiB |
| 3 | 12 to 15 | 2,407.52 MiB | 2,123.32 MiB |
| 4 | 13 to 14 | 2,377.42 MiB | 2,377.42 MiB |

With W4 groups of 64 a layer costs about 118.09 MiB plus 8 MiB of FP16 KV per 4K slot. At 17 GPU layers a second slot adds 136 MiB. It exceeds the example allowance by about 32.95 MiB. Move the split only after drain. The full 7B 4K payload is about 4,082.84 MiB before runtime costs.

### A timing bound independent of allocation

Seven projections contain 233,046,016 matrix entries per layer. With a multiply and add counted separately, 128 tokens through 11 CPU layers need 656.3 billion useful operations. Meeting a six-second first-token target would require at least 109.4 effective GFLOP/s for those projections alone.

> **Interpret the bound correctly**  
> If the CPU projection work alone takes over six seconds at the target percentile, that split cannot meet it. A shorter projection time leaves an open question. Measure embedding, attention, transfers, GPU work and first text on the same trace.

## 45 / Scale in independent tracks

**Phase III · Phase III   /   Milestones**

Begin with a verified single-sequence engine. Use the smallest proven model for scheduler tests. Keep the placement comparison frozen before turning on optimizations.

| Gate | Steps | Prerequisite and deliverable |
| --- | --- | --- |
| M11 · Page ownership | 93-100 | After the Phase II decision or a qualified M5 CPU package. Prove per-owner allocation, page reuse, cancellation and exact attention. |
| M12 · Service | 101-108 | M11. Run continuous batching, deadlines and bounded local streaming. Retain eager single-request mode. |
| M13 · Reuse and graphs | 109-116 | M12. Test sealed prefixes and CUDA replay independently. Replay needs a qualified CUDA device. |
| M14 · Speculation | 117-124 | M12 plus transactional cache tests. Start on eager target-only execution. Combine with M13 only after parity. |
| M15 · Replicas | 125-132 | M12 and real links for hardware evidence. Verify routing, ordered group plans and recovery from a missing rank. |
| M16 · Sharding | 133-140 | M15. Compare tensor and pipeline execution with replicas at equal hardware cost. |
| M17 · Backends | 141-148 | Can begin after M6 and operator fixtures. Compare custom Triton and native HIP on compatible hardware. RCCL tests also require M15-M16. |
| M18 · Reliability | 149-156 | M12 and each enabled option. Check overload, release safety, measurement and independent reproduction. |
| M19 · Delivery | 157-160 | M18 for each published profile. Release the tested subset with an evidence index and limitations. |

> **Keep the dependency graph honest**  
> Track each hardware result separately. A missing lab blocks its own claim. The eager CPU service can ship after M11, M12, its M18 checks and M19. A full research completion requires evidence for every requested track.

## 46 / Reserve complete page bundles

**Phase III · M11   /   Paged KV**

Run against the contiguous cache first. Introduce physical pages without changing absolute positions, token selection or the meaning of a valid prefix.

- [ ] **93 · Define physical page layout**
  - **Location** src/runtime/cache/pages/, tests/cache/layout/
  - **Work** Start with 16 tokens per page. Store each layer’s K and V by physical page, KV head, position within page and channel. Keep logical-to-physical indices, generation, valid length and reference count.
  - **Pass when** Map logical pages to physical pages 8, 2, 5 and 1. Boundaries 15, 16, 17, 31 and 32 return the expected rotated key and unrotated value.

- [ ] **94 · Price a page on each device**
  - **Location** src/runtime/cache/budget/, tests/memory/pages/
  - **Work** Include all local layers, metadata, alignment and live descriptor space. At FP16 a full page contains 192 KiB on 0.5B or 896 KiB on 7B. The 11/17 split charges 352 KiB to CPU and 544 KiB to GPU before metadata.
  - **Pass when** Sum all layer allocations back to the full page. Test empty owner ranges, insufficient metadata space and arithmetic overflow.

- [ ] **95 · Reserve the request atomically**
  - **Location** src/runtime/scheduler/admit/, tests/cache/admission/
  - **Work** Round each request separately. Reserve its full rendered prompt and maximum output. Reserve credits on all owners, a descriptor and delivery space together. Account for execution scratch and any speculative suffix before promising work.
  - **Pass when** Failure on the last owner restores every other pool. A 4K sequence needs 256 bundles. Reject two such slots when only 449 GPU bundles fit.

- [ ] **96 · Separate capacity from liveness**
  - **Location** src/runtime/cache/pool/, tests/cache/reuse/
  - **Work** Track free, reserved, active, shared and retiring states without double counting. Refuse to spend a page held by an in-flight read, even if its request is no longer visible. Give reuse a fresh generation.
  - **Pass when** Random reserve, release and stale-completion traces conserve physical pages. An old handle cannot overwrite a reused position.

> **M11 checkpoint**  
> Keep a simple contiguous mode for one request. Retain paged storage when it enables mixed lengths, sharing or additional safe capacity. Measure its lookup cost.

## 47 / Make paged execution equivalent

**Phase III · M11   /   Attention and commit**

Use deterministic prefixes and shuffled physical placement. Any layout change must preserve attention visibility, positions and the order of committed events.

- [ ] **97 · Implement tiled exact attention**
  - **Location** src/backends/cpu/attention/, src/backends/cuda/attention/
  - **Work** Stream key tiles. Track row maximum, exponential sum and weighted value sum in FP32. Rescale both prior sums when a larger maximum appears. Skip all-masked tiles and reject a query with no valid key.
  - **Pass when** Compare with a dense small oracle on extreme scores, nonzero pasts and final partial tiles. Check that a changed future key cannot affect an earlier output.

- [ ] **98 · Read pages without expanding KV heads**
  - **Location** src/backends/contract/, tests/cache/paged_attention/
  - **Work** Use absolute positions for masks and a page descriptor for physical addressing. Include earlier tokens of the same chunk and the current key. Apply cache rounding before attention. Share one KV head among its query group.
  - **Pass when** Compare contiguous, paged and full recomputation at fixed prefixes through 4,096. No full score matrix or duplicated 7-way KV storage appears.

- [ ] **99 · Commit or retire the entire step**
  - **Location** src/runtime/cache/transaction/, tests/lifecycle/pages/
  - **Work** Publish valid lengths, pending ID, sampler state and page references together after all fences succeed. Cancel before commit discards tentative work. After commit suppress undelivered bytes and retire outstanding readers.
  - **Pass when** Cancel at 15, 16 and 17 with a delayed event. Reuse a numeric request ID under a new epoch. Clean output and pool counts match an isolated execution.

- [ ] **100 · Evaluate compressed KV separately**
  - **Location** src/backends/contract/kv/, benchmarks/kv/
  - **Work** Only trial INT8 if a capacity limit changes. Use independent symmetric scales per rotated key vector and value vector. Include scales, alignment and dequantization. Repeat prefill and decode under one representation.
  - **Pass when** Test long-context quality against FP16 and same-format arithmetic against the oracle. If there is no measured benefit, keep FP16 and record the decision.

> **M11 exit**  
> Prove bounded storage, one terminal event and exact positions before allowing concurrent requests. Log retired bytes and available credits independently.

## 48 / Schedule mixed prompt and decode work

**Phase III · M12   /   Serving core**

Keep the scheduler in process before adding transport. A single owner changes request state. Workers return completion records and never write directly to a client.

- [ ] **101 · Define the request lifecycle**
  - **Location** src/service/requests/, tests/service/state/
  - **Work** Validate model generation, template, IDs, limits, stop policy, deadline and sampling mode. Track waiting, admitted, prompt, decode, draining and terminal states. Accept greedy first. Keep arrivals separate from execution leases. Reject unavailable modes.
  - **Pass when** Invalid input fails without credits. Repeated cancellation, timeout at admission and shutdown each produce at most one terminal decision.

- [ ] **102 · Bound queue and active work**
  - **Location** src/runtime/scheduler/queue/, tests/service/overload/
  - **Work** Start with one active sequence and eight waiting. Waiting requests consume bounded text and metadata, with no promised pages. Try two and four active only under verified reservations. Enforce queue time and total token limits.
  - **Pass when** The tenth offered request receives overload when one is active and eight are waiting. A timed-out queue entry cannot later consume pages.

- [ ] **103 · Batch compatible next tokens**
  - **Location** src/runtime/scheduler/batch/, tests/service/batches/
  - **Work** Retire completed operations, reclaim pages, then form one step per due decoder. Match model, plan, layout and precision. Carry request-local positions, lengths and selection state. Admit new work as slots become free.
  - **Pass when** Shuffle mixed prompt lengths and cancellation order. Each surviving request matches isolated fixed-prefix results. No token crosses request boundaries.

- [ ] **104 · Select prompt chunks by remaining slack**
  - **Location** src/runtime/scheduler/deadlines/, tests/scheduler/
  - **Work** Estimate remaining work and client delivery allowance from joint traces. Prioritize due decode. Fit prompt chunks of 16, 32, 64 or 128 into measured slack. Age bypassed prompts. Pause admissions if no safe schedule remains.
  - **Pass when** With 12 ms available, 11 ms of compute plus 2 ms of dispatch forces a smaller chunk. Unknown shapes run isolated. Save misses and starvation counters.

> **M12 checkpoint**  
> Test mixed short and long prompts against a deterministic clock. Queue time is part of first-token latency. Compare with a fixed-order scheduler before calling deadline scheduling an improvement.

## 49 / Stream a bounded local service

**Phase III · M12   /   Transport and backpressure**

Keep model execution behind the session interface. Exercise the transport with loopback clients before considering any wider deployment.

- [ ] **105 · Add a loopback streaming adapter**
  - **Location** apps/server/, src/service/transport/, tests/service/http/
  - **Work** Specify a local HTTP endpoint for generation and cancellation. Stream ordered events with request ID, generation, sequence number, committed UTF-8 delta, delivered ID count and final reason. Reject unsupported protocol versions.
  - **Pass when** The local client and in-process API return the same IDs. Split network frames and multibyte characters correctly. Duplicate or missing event numbers are detected.

- [ ] **106 · Apply backpressure per client**
  - **Location** src/service/output/, tests/service/slow_clients/
  - **Work** Start with 64 KiB queued bytes per request and a two-second stalled-writer limit. Bound flush delay separately. Stop new dispatch for a full sink. Cancel through the normal retirement path on disconnect.
  - **Pass when** Reserve a bounded output slot before dispatch. A blocked reader never holds the scheduler lock. Other requests continue. Expiry frees its pages after the final outstanding event.

- [ ] **107 · Replace model generations safely**
  - **Location** src/service/router/, tests/service/reload/
  - **Work** Advertise only warmed, validated generations. If both versions fit, route new requests to the new one while existing sessions drain. Otherwise stop admission and drain before loading. Keep an explicit rollback candidate.
  - **Pass when** Reload during prefill, decode and cancellation. Old handles never read new weights. A failed warmup restores service or reports bounded unavailability.

- [ ] **108 · Freeze an eager service baseline**
  - **Location** benchmarks/service/eager/, docs/operations/
  - **Work** Trace waiting and admitted requests, token credits, page use, completed steps, flush timing and rejected attempts. Replay steady arrivals, bursts, cancellations and mixed contexts with sharing and graphs disabled.
  - **Pass when** Save raw events, throughput, first text, per-request longest pause and goodput. A separate client reconstructs all outcomes including timeouts.

> **M12 exit**  
> The service remains local by default. Wider network access needs the isolation and operational checks in M18. Use this eager timeline to decide which optional experiments deserve hardware time.

## 50 / Share only immutable prefix pages

**Phase III · M13   /   Prefix reuse**

Measure repeated prompts with exact prefix identity. A cache of keys and values lacks the last hidden vector needed to choose the next token.

- [ ] **109 · Define a safe prefix key**
  - **Location** src/runtime/cache/prefix/, tests/cache/identity/
  - **Work** Include the complete prior prefix, ordered IDs, model and tokenizer digests, adapter, position rules, KV encoding, plan generation and isolation domain. Verify exact candidate IDs before granting a hit.
  - **Pass when** Two sequences with identical second pages but different first pages never alias. A changed model, position rule or tenant invalidates the lookup.

- [ ] **110 · Seal pages and manage references**
  - **Location** src/runtime/cache/shared/, tests/cache/sharing/
  - **Work** Only completed full pages may be shared. Readers hold references through completion. Write new suffixes privately. Evict only unreferenced pages with no outstanding work. Charge retained capacity to its pool.
  - **Pass when** Cancel a writer and delay a reader under eviction pressure. The retained page stays unchanged. A failed reservation cannot leak a shared reference.

- [ ] **111 · Recompute the final query row**
  - **Location** src/runtime/prefill/reuse/, tests/cache/final_row/
  - **Work** Reuse the largest matched multiple of 16 strictly below the full prompt length. Process the remaining prompt privately. Keep enough information to compute the final logits even on an exact page boundary.
  - **Pass when** Lengths 15, 16, 17, 32 and 33 reuse 0, 0, 1, 1 and 2 pages respectively on complete matches. Each last row agrees with no sharing.

- [ ] **112 · Measure gains and interference**
  - **Location** benchmarks/prefix/, docs/decisions/prefix.md
  - **Work** Replay repeated, unrelated and interleaved prompts. Track verified hits, saved tokens, lookup cost, eviction churn, first text, occupancy and rejected requests. Partition each tenant’s accounting.
  - **Pass when** Reuse must preserve output, isolation and latency limits. Disable it when low hit rates or pinned pages reduce successful work.

> **M13 checkpoint**  
> A hit is an optimization of prefill. It cannot relax model identity, admission, causal masking or delivery rules. Test graph replay separately with sharing off.

## 51 / Capture a stable decode step

**Phase III · M13   /   CUDA Graphs**

Use M12’s eager path and a qualified CUDA target. Keep the host scheduler outside capture. Begin with single-device decode and extend only to shapes with stable memory.

- [ ] **113 · Define graph identity and leases**
  - **Location** src/backends/cuda/graphs/, tests/device/graph_keys/
  - **Work** Key by device, model, plan, kernels, precision, batch bucket, cache layout and verification width. Start with buckets 1, 2 and 4. Assign each leased slot fixed addresses for inputs, page tables, outputs and temporary memory.
  - **Pass when** A changed layout or generation misses the cache. Hybrid plans capture only the eligible GPU segment. An active slot cannot be overwritten, evicted or reused until its completion event.

- [ ] **114 · Warm and capture outside serving**
  - **Location** src/backends/cuda/graphs/capture/, tests/device/capture/
  - **Work** Resolve lazy initialization and kernel choices before capture. Use one dedicated stream. Keep allocations and blocking host callbacks outside capture. Charge driver and explicit storage against an initial 64 MiB graph allowance.
  - **Pass when** An unsupported operation or excess memory invalidates capture cleanly. The eager path remains available with independent scratch, or waits for a free lease.

- [ ] **115 · Replay with safe inactive lanes**
  - **Location** src/backends/cuda/graphs/replay/, tests/device/replay/
  - **Work** Write dynamic positions and lengths before launch. Mask inactive data using neutral reduction values. Preserve required barriers and suppress inactive stores and random draws. Invalidate old graphs before remapping weights.
  - **Pass when** Compare 10,000 randomized steps with eager execution, including boundary positions, cancellation, inactive slots and reload. Deterministic IDs match exactly and resource counts stabilize.

- [ ] **116 · Measure the repayment point**
  - **Location** benchmarks/graphs/, docs/decisions/graphs.md
  - **Work** Divide setup cost by positive time saved per replay. Include misses, eviction, warmup and realistic session length. Test graphs alone, then together with prefix reuse.
  - **Pass when** Require at least 5% lower median TPOT or p99 maximum gap, no material regression and a credible repayment point. Otherwise use eager execution.

> **M13 exit**  
> Publish a support table by model, shape and device. Report launch time removed and end-to-end change separately. A faster isolated replay can still be a poor default.

## 52 / Prove greedy verification first

**Phase III · M14   /   Speculative decoding**

Start with the eager target and the transaction rules from M11. A proposal is tentative. The target alone determines the next valid greedy token.

- [ ] **117 · Generate low-cost proposals**
  - **Location** src/runtime/speculative/propose/, tests/speculative/
  - **Work** Reuse continuations of matching earlier prompt spans. Test depths 1, 2 and 4. Bound depth by remaining output, valid positions and available verification storage. Skip speculation if no proposal fits.
  - **Pass when** A prompt with no match falls back to ordinary decoding. Repeated substrings produce deterministic proposals. Proposals never cross requests or reserved IDs.

- [ ] **118 · Verify a private suffix**
  - **Location** src/runtime/speculative/verify/, tests/speculative/masks/
  - **Work** Feed the pending token and proposed tokens through the target under causal masking. Retain required verification and bonus rows. Reserve private KV before execution. Compare each proposal with the target choice at its own prefix.
  - **Pass when** Force rejection at each depth and full acceptance. Changing a future proposal cannot influence an earlier row. Unavailable scratch selects target-only before launch.

- [ ] **119 · Commit the accepted prefix**
  - **Location** src/runtime/speculative/commit/, tests/speculative/rollback/
  - **Work** At the first mismatch emit the target replacement. On full acceptance emit a bonus if room remains. Apply page 73 on any stop or output cap. Count only non-stop IDs. Keep KV only for the old pending token and accepted inputs. The next ordinary replacement or bonus remains pending.
  - **Pass when** For proposals B, C, D with B accepted and C rejected for X, emit B then X. KV includes the old pending input and B. Neither C nor D survives.

- [ ] **120 · Retire rejected work**
  - **Location** src/runtime/cache/transaction/, tests/speculative/cancel/
  - **Work** Align draft state to the committed target prefix. Discard rejected pages after completion events. Cancel between proposal, verification and commit. Check partial pages at the end of context.
  - **Pass when** Greedy output, valid length and subsequent logits match target-only runs for zero, partial and full acceptance. Cancellation leaks no tentative byte or page.

> **M14 checkpoint**  
> The target-only baseline remains callable for every request. Keep graphs off until each verification width has separate memory and lifetime coverage.

## 53 / Preserve the target distribution

**Phase III · M14   /   Sampling and economics**

Introduce ordinary stochastic sampling before evaluating a stochastic draft. Keep the same tokenizer, valid-ID policy and post-filter probability definitions.

- [ ] **121 · Specify baseline sampling**
  - **Location** src/runtime/sampling/, tests/sampling/
  - **Work** Mask invalid IDs, apply temperature, take top-k, then top-p over renormalized mass. Define deterministic ties. Give each request independent random streams for proposal, acceptance and target draws. Persist only committed state.
  - **Pass when** Fixed seeds reproduce the same path under batch reordering. Test zero temperature through greedy mode, empty support, one valid ID and numerical underflow.

- [ ] **122 · Correct draft disagreements**
  - **Location** src/runtime/speculative/sampling/, tests/sampling/residual/
  - **Work** For a draft draw of positive probability q, accept with the smaller of 1 and p divided by q. On rejection draw from normalized positive target-minus-draft mass. Use actual filtered distributions. Recompute degenerate mass at higher precision or abort before commit.
  - **Pass when** Use four-token cases with identical, overlapping, disjoint and point-mass drafts. Verify page 73 analytically and require total variation at most 0.01 over 100,000 first draws per case.

- [ ] **123 · Evaluate a learned draft only if it fits**
  - **Location** src/runtime/speculative/draft/, benchmarks/draft/
  - **Work** Add the 0.5B draft to the 7B target only after rechecking token identity, both KV pools, weight residency, verification rows and synchronization. Measure any slower target split required for the draft.
  - **Pass when** A forced budget failure leaves the target-only profile intact. Rebuild draft state after rejection and compare subsequent draft logits with a clean prefix.

- [ ] **124 · Measure cost per delivered token**
  - **Location** benchmarks/speculation/, docs/decisions/speculation.md
  - **Work** Screen after 128 rounds with interleaved target-only windows. Record acceptance by depth, rollback, rewarming and delivery gaps. If a round costs 2.4 target steps, it must commit more than 2.4 tokens on average to break even.
  - **Pass when** Require at least 10% more delivered tokens per second in matched closed-loop tests, quality and tail compliance. Confirm on fresh traces before enabling.

> **M14 exit**  
> A correct verifier is a deliverable even when speculation remains disabled. Report why the draft failed to repay its cost and retain the simpler path.

## 54 / Measure the links and route replicas

**Phase III · M15   /   Multi-GPU baseline**

Start with independent replicas on devices capable of holding the chosen model. Record any single-device capacity exclusion before comparing sharded alternatives.

- [ ] **125 · Inventory the topology**
  - **Location** src/distributed/topology/, benchmarks/links/
  - **Work** Map stable device identities to host locality, reachable peers and supported communication paths. Measure small control messages, 14 KiB activation rows and larger chunks in both directions, alone and under concurrent compute.
  - **Pass when** Save latency distributions, effective bandwidth and staging costs per pair. Disable unavailable peer access and test the staged path separately.

- [ ] **126 · Describe a replica group**
  - **Location** src/distributed/group/, tests/distributed/membership/
  - **Work** Assign a group generation, ordered rank list, model digest, layouts, memory envelope and heartbeat. Begin with one full copy per independent worker. Use a local process simulation before physical ranks.
  - **Pass when** Refuse inconsistent model or layout identity. Duplicate rank, stale generation and incorrect world size cannot accept a request.

- [ ] **127 · Route by predicted completion**
  - **Location** src/service/router/, tests/service/routing/
  - **Work** Compare round robin with the earliest feasible finish estimate. Include queue work, free token credits, compatible prefix reuse and device speed. Bind a request to its selected replica through termination.
  - **Pass when** A slow or draining replica stops receiving new work. Outstanding streams keep their original owner. Invalid capacity cannot be hidden by another replica’s free memory.

- [ ] **128 · Establish a real replica baseline**
  - **Location** benchmarks/distributed/replicas/, docs/verification/
  - **Work** Run one and two physical GPUs on the same workload. Measure fixed-load latency, arrival rate at the service objective, cost per completed request and imbalance. Include process launch and warmup separately.
  - **Pass when** Report per-device memory and completed work. If replication cannot fit the model, label it infeasible and compare on a smaller matched model as a distinct experiment.

> **M15 checkpoint**  
> The local simulator validates membership and routing logic. Only the actual interconnect establishes communication cost, collective behavior or scaling.

## 55 / Prevent a partial distributed commit

**Phase III · M15   /   Distributed control**

Introduce a shared rank protocol before partitioning model arithmetic. Use NCCL or RCCL only for communication. Numerical operations remain custom kernels.

- [ ] **129 · Broadcast a versioned step plan**
  - **Location** src/distributed/protocol/, tests/distributed/sequence/
  - **Work** The leader assigns a step number, request epochs, slots, shapes, page credits, cancellation mask and collective order. All ranks validate the same descriptor and reserve local ranges before launch.
  - **Pass when** A stale plan, different operation order or missing reservation aborts before numerical work. No rank skips a scheduled collective independently.

- [ ] **130 · Prove collective ordering**
  - **Location** src/distributed/transport/, tests/distributed/collectives/
  - **Work** Wrap communication streams and completion events behind a transport interface. Start with broadcast and sum. Fix rank order, count, dtype and reduction sequence. Run test vectors and deliberately delay one rank.
  - **Pass when** The trace agrees on every operation and group generation. An event from an old group cannot satisfy an active step. The host handles a slow rank without duplicate launches.

- [ ] **131 · Implement one publication decision**
  - **Location** src/distributed/commit/, tests/distributed/commit/
  - **Work** Collect owner results, record the leader’s chosen IDs and committed lengths, then broadcast a single decision. Expose text only after successful agreement. On ambiguous failure invalidate the group and fail affected requests without replay. See page 72.
  - **Pass when** Cancel immediately before and after agreement. No request advances twice. An unhealthy group cannot accept subsequent work until rebuilt.

- [ ] **132 · Exercise watchdog and teardown**
  - **Location** src/distributed/watchdog/, tests/distributed/recovery/
  - **Work** Monitor progress from outside blocked collectives. Bound the timeout, abort the communicator, retire the group and recreate clean workers. Test rank loss before output and after a delivered fragment.
  - **Pass when** A client receives one terminal outcome or an observable transport failure. No partial group is reused. Healthy independent replicas continue to serve.

> **M15 exit**  
> Archive a normal step trace and a lost-rank trace. Simulated order tests can run on one CPU. Require real multi-GPU fault tests for a distributed release.

## 56 / Shard whole attention groups

**Phase III · M16   /   Tensor parallelism**

Use two matched devices first. Select legal shard boundaries before allocating. Prefer a configuration that keeps each query group with its KV head.

- [ ] **133 · Validate the partition**
  - **Location** src/distributed/partition/, tests/distributed/shapes/
  - **Work** Require whole query and KV heads. For columns split along the packed input axis, preserve complete quantization groups. For 0.5B at degree two, assign seven query heads and one KV head per rank. Replicate embeddings and head initially.
  - **Pass when** Reject 0.5B degree four under this policy. Charge every replicated byte and local KV page. Reject an invalid split before communicator launch.

- [ ] **134 · Partition the projections**
  - **Location** src/distributed/tensor/, tests/distributed/linear/
  - **Work** Divide Q, K, V, gate and up by output rows. Divide attention output and down projection by input columns. Keep the residual stream replicated. Apply each bias once and preserve positional semantics.
  - **Pass when** Reconstruct tiny matrices and compare with an unsharded pass. Check the final partial tile, group scales, local heads and post-reduction residuals.

- [ ] **135 · Reduce before each residual**
  - **Location** src/distributed/tensor/reduce/, benchmarks/collectives/
  - **Work** Sum attention output partials before residual addition and repeat for the down projection. Use one leader token decision and broadcast it. A 28-layer 7B step needs 56 such sums with 14 KiB logical input per rank at batch one.
  - **Pass when** Trace all 56 sums plus the decision. Compare per-layer values and final logits within the declared limits. Report real wire traffic separately from logical input.

- [ ] **136 · Qualify physical tensor groups**
  - **Location** benchmarks/distributed/tensor/, tests/distributed/parity/
  - **Work** Run degree two at fixed work. Attempt degree four for 7B only with four compatible devices. Each rank then has seven query heads and one KV head. Test uneven lengths and slow ranks.
  - **Pass when** Publish usable memory, synchronization time, quality and actual speedup per degree. An unavailable four-device run remains unverified even when degree two passes.

> **M16 checkpoint**  
> If measured communication exceeds compute saved, keep replicas for models that fit. A tensor group can still be valuable when its main contribution is model capacity.

## 57 / Compare pipelines with replicas

**Phase III · M16   /   Pipeline parallelism**

Start with two stages on real devices. Move full residuals across a layer boundary. Keep stage-local cache and rank agreement separate from the scheduling policy.

- [ ] **137 · Choose measured stage cuts**
  - **Location** src/distributed/pipeline/plan/, tests/distributed/pipeline/
  - **Work** Partition consecutive blocks by measured service time and memory. Charge embeddings on the first stage and head on the last. Include transfer buffers and all local KV reservations. Compare against an equal-layer split.
  - **Pass when** Every layer has one owner. Unbalanced synthetic stage times move the cut in the expected direction. A cut that overloads one stage is infeasible.

- [ ] **138 · Order activation handoffs**
  - **Location** src/distributed/pipeline/transport/, tests/distributed/handoffs/
  - **Work** Tag each activation with group generation, request epoch, step, position and microbatch. Retain storage through send and receive. Return selected IDs through the ordered decision path.
  - **Pass when** Inject reordered messages, a delayed send and cancellation in flight. Stale activations cannot change a newer request. Stage boundaries match reference rows.

- [ ] **139 · Schedule independent microbatches**
  - **Location** src/distributed/pipeline/schedule/, benchmarks/pipeline/
  - **Work** Overlap different requests while preserving each request’s next-token dependency. Bound in-flight buffers and apply backpressure from the slower stage. Measure fill, steady activity, idle gaps and drain.
  - **Pass when** One dependent sequence shows no artificial overlapping token claim. Mixed streams preserve individual IDs, deadlines and final statuses even under imbalance.

- [ ] **140 · Select a topology per workload**
  - **Location** benchmarks/distributed/compare/, docs/decisions/topology.md
  - **Work** At fixed hardware and workload compare feasible replicas, tensor groups and pipelines. Measure strong scaling at fixed work separately from maximum SLO-compliant goodput. Account for total device time and memory.
  - **Pass when** Report the winning configuration, confidence limits, infeasible alternatives and capacity-only cases. Repeat failure tests on the selected topology.

> **M16 exit**  
> A mixed tensor-plus-pipeline topology is optional. Add it only if separate results identify a specific capacity or bandwidth need and all group failure rules remain testable.

## 58 / Add a separately compiled kernel path

**Phase III · M17   /   Triton**

This track can start after M6 and the numerical fixtures. Use a compatible Linux GPU. The upstream target list [32] places the GTX 1650 outside the planned Triton qualification route.

- [ ] **141 · Define the compiler boundary**
  - **Location** tools/triton/, src/backends/triton/, tests/backends/
  - **Work** Keep Triton authoring and compilation in a separate build environment. Produce a kernel manifest with target, compiler, layouts, scratch, launch geometry and activation requirements. Keep Python outside the ordinary CPU executable.
  - **Pass when** A missing compiler, incompatible image or wrong layout cannot select this path. Show that a native CPU install still runs with the optional package removed.

- [ ] **142 · Write independent tiled projection kernels**
  - **Location** tools/triton/kernels/linear/, tests/backends/triton/
  - **Work** Begin with FP16 tiled prefill and one-row decode. Add custom W8 and W4 dequantization using M6 bytes. Specify masks for partial groups, nonunit strides and final blocks. Compare against native CUDA on the same compatible host.
  - **Pass when** Exact unpack fixtures and operator gates pass. Include non-square, short and actual model shapes. Record compilation, warmup and execution separately.

- [ ] **143 · Extend coverage to normalization and attention**
  - **Location** tools/triton/kernels/attention/, tests/backends/coverage/
  - **Work** Implement RMS normalization, rotary application and causal tiled attention. Match the selected KV layout and grouping. Declare uncovered operations explicitly and assign them to compatible native kernels before the first step.
  - **Pass when** A mixed plan lists its kernel owners. Test empty past, final partial tile, grouped heads, multiple lengths and cancellation. No hidden CPU operation counts as Triton.

- [ ] **144 · Freeze tuning and compare**
  - **Location** benchmarks/backends/triton/, docs/verification/triton.md
  - **Work** Tune offline on a calibration grid. Key results by device, driver, compiler, kernel source, dtype and shape. Preflight unknown shapes. Measure native and Triton variants on the same input IDs and device.
  - **Pass when** Save parity, compilation cost, cache misses, warm latency and workload coverage. Promote only individually validated kernels with a measurable benefit.

> **M17 checkpoint**  
> A hybrid kernel selection is a valid result when every operation has a declared owner. Report exactly which kernels ran. Never infer support from a successful compilation alone.

## 59 / Qualify the AMD path on AMD hardware

**Phase III · M17   /   ROCm and HIP**

Use the same execution contract, group fixtures and release gates. Verify the exact AMD device, OS and ROCm combination before allocating lab time.

- [ ] **145 · Build an independent HIP module**
  - **Location** src/backends/hip/, packaging/linux/, tests/backends/hip/
  - **Work** Implement capability reporting, allocation, transfers, streams, completion events, teardown and error translation behind the private module boundary. Isolate ROCm dependencies from CPU and CUDA builds.
  - **Pass when** Force HIP on a compatible device, then remove the module. Explicit HIP returns a precise error and CPU remains usable. Partial initialization leaks no resources.

- [ ] **146 · Implement native HIP projections**
  - **Location** src/backends/hip/kernels/linear/, tests/device/hip/
  - **Work** Write one-row and tiled projections, packed dequantization, embedding, residual and normalization. Query device wave size and specialize reductions, masks and local memory for each supported case [34].
  - **Pass when** Compare each supported wave-width variant on real matching hardware. Test inactive lanes, odd widths and known tie reductions. Leave untested variants unqualified.

- [ ] **147 · Complete a real AMD decode**
  - **Location** src/backends/hip/kernels/attention/, tests/conformance/hip/
  - **Work** Port SiLU, rotary, cache append, causal grouped attention and valid-ID selection. Validate eager contiguous storage first. Add paged attention and mixed-length execution only after single-request parity.
  - **Pass when** Run 0.5B raw and chat anchors, cancellation and warm memory tests. Record forced-HIP operation counts. Compare Triton only when the same host supports both paths.

- [ ] **148 · Qualify AMD communication independently**
  - **Location** src/distributed/transport/rccl/, benchmarks/distributed/amd/
  - **Work** After M15 and M16, reuse the rank protocol with RCCL on two compatible AMD GPUs. Benchmark transfers, ordered reductions, leader decisions and group failure. Keep single-device HIP qualification independent.
  - **Pass when** Repeat sharded parity, lost-rank tests and goodput comparisons. Do not extrapolate from NCCL results or advertise a mixed-vendor collective group.

> **M17 exit**  
> Publish a matrix of actual operation coverage, artifact hashes, target triples and tested devices. Mark unsupported features separately from unavailable hardware.

## 60 / Operate safely under pressure

**Phase III · M18   /   Reliability**

Apply these checks to the eager service and repeat them for every promoted combination. Keep public deployment outside the local default.

- [ ] **149 · Make resource limits observable**
  - **Location** src/service/metrics/, tests/service/telemetry/
  - **Work** Count waiting and active requests, reserved and live pages, retired bytes, first flush, longest pause, cache hits, graph misses, accepted drafts and group restarts. Bound label cardinality. Omit prompt content and raw private IDs.
  - **Pass when** Reconcile accepted, rejected, completed and in-flight counts across a replay. A disabled metric sink cannot stall generation or leak unbounded memory.

- [ ] **150 · Define isolation before wider access**
  - **Location** src/service/policy/, tests/service/isolation/, docs/operations/
  - **Work** Keep loopback binding explicit. For an external deployment require authenticated connections, encrypted transport, per-client quotas, body limits, private model selection, isolation domains and redacted traces. Review the deployment separately.
  - **Pass when** Unauthenticated, over-quota and out-of-domain requests receive no shared state. Enforce limits before expensive tokenization. Keep external exposure disabled without proof.

- [ ] **151 · Run overload and recovery drills**
  - **Location** tests/soak/, benchmarks/service/stress/, docs/operations/
  - **Work** Mix long prompts, rapid cancels, slow readers, device loss, partial reload and queue exhaustion. Cover a proposed two-hour hot run and a separate repeated open-close test. Log thermal state, page faults and high-water marks.
  - **Pass when** No stale output, skipped terminal decision or leaked live reservation survives drain. Quarantined resources have a bounded recovery path. Preserve every timeout.

- [ ] **152 · Exercise rollout and rollback**
  - **Location** packaging/, tests/install/upgrade/, docs/operations/rollback.md
  - **Work** Freeze every candidate and its approved features. Start in isolation, verify fixtures, warm the worst supported shape and drain before changing incompatible layouts. Test restoring the previous image and its model manifest.
  - **Pass when** An incompatible graph, backend or model generation is rejected. A clean rollback restores the previous output contract. Record elapsed recovery and lost requests.

> **M18 checkpoint**  
> A working local endpoint is a useful milestone. Describe it as local-only until deployment-specific controls have been reviewed and exercised.

## 61 / Prove the service objective

**Phase III · M18   /   Tail latency**

Measure at the client with the profile contracts on pages 63-64. A service that rejects slow work can appear fast while completing too few requests.

- [ ] **153 · Build an independent load generator**
  - **Location** benchmarks/client/, tests/benchmarks/clock/
  - **Work** Use absolute scheduled arrivals for open workloads and one completed request at a time for interactive trials. Save actual submission delay, first bytes, delivered IDs, every fragment, terminal reason and deadline on one monotonic clock.
  - **Pass when** Replay a synthetic four-burst trace and recover its exact TTFT, TPOT and maximum gap. A stalled generator marks a run invalid. It cannot erase offered requests.

- [ ] **154 · Calibrate only on development data**
  - **Location** benchmarks/service/search/, docs/experiments/latency.md
  - **Work** Sweep arrival rates, active limits, chunk sizes and queue caps on calibration traces. Choose the best eligible goodput with all hard conditions enforced. Freeze the candidate, baseline, trace rules and environment before confirmation.
  - **Pass when** Tune on development traces only. Keep held-out and confirmation arrivals separate. Save the first overload point and the cause of each refusal. A failed candidate requires a fresh confirmation set.

- [ ] **155 · Run paired confirmation**
  - **Location** benchmarks/service/confirm/, docs/verification/latency/
  - **Work** Use three independent 10,000-request traces per declared profile and configuration. Preserve all outcomes, include drain, pair time blocks with the baseline and compute the page 64 bounds per run.
  - **Pass when** Publication requires every applicable bound in every run. Otherwise label the result exploratory or failed. Do not select only the fastest seed.

- [ ] **156 · Audit bottlenecks and reproducibility**
  - **Location** benchmarks/reports/, docs/verification/replay.md
  - **Work** Recompute results from saved raw events in a clean environment. Compare isolated and combined features. Attribute first-text delay, scheduling stalls, memory pressure and delivery delay separately.
  - **Pass when** A reviewer reproduces counts and percentiles from the trace. The release report identifies one measured bottleneck, one rejected alternative and any unresolved uncertainty.

> **M18 exit**  
> A correct release may have no latency guarantee. Publish its measured profile with limits and missing evidence. Claim strict service performance only for a tested configuration.

## 62 / Ship a result someone else can verify

**Phase III · M19   /   Project delivery**

Complete these tasks for the supported subset. Record untested tracks explicitly. A release on a single device does not close the wider research program.

- [ ] **157 · Freeze the release matrix**
  - **Location** docs/support/, docs/releases/, packaging/
  - **Work** Repeat M5 for every artifact. Record supported model, OS, CPU, backend, driver, topology, context, precision, features and memory cap. Keep rejected and unavailable rows visible. Attach rollback instructions.
  - **Pass when** Every supported combination has a package digest and native test log. No simulation, successful build or planned target is counted as a qualified device.

- [ ] **158 · Publish the engineering handbook**
  - **Location** docs/architecture/, docs/formats/, docs/operations/
  - **Work** Document one request and cancellation, weight bytes, KV indexing, kernel selection, memory lifetimes, scheduler deadlines and rank failure. Record alternatives, tradeoffs and reasons for disabling features.
  - **Pass when** A reviewer can reconstruct one packed row and trace one token from prompt through delivery. A second person can diagnose a forced memory refusal from the report.

- [ ] **159 · Assemble the benchmark record**
  - **Location** docs/benchmarks/, benchmarks/reports/, docs/decisions/
  - **Work** Bundle workload digests, calibration choices, run manifests, raw events and instructions for regenerating memory, latency and quality figures. Include matched external competitors and explain every mismatch.
  - **Pass when** A separate replay reproduces selected IDs, counts and comparisons. Every headline number names the hardware, build, profile, model precision and baseline.

- [ ] **160 · Record the project demonstration**
  - **Location** docs/demo/, docs/releases/limitations.md
  - **Work** Use the five-minute outline on page 68. Show a successful run, a deliberate resource refusal and recovery. Demonstrate optional paths only where verified. Retain one result that changed the design.
  - **Pass when** A viewer can see correctness, the limiting resource and the measured consequence of one choice. The backlog names remaining hardware, tests and next experiments.

> **Project exit**  
> Archive the smallest reproducible build and the strongest verified configuration. Preserve the scalar path and raw traces for regressions. A claim ends where its evidence ends.

## 63 / The latency contract

**Master plan · Measurement   /   Client timing**

These are proposed warm targets. Freeze the limits before confirmation. An exploratory timing does not establish a service-level objective.

| Profile and token counts | p99 TTFT | p99 TPOT | p99 max gap |
| --- | --- | --- | --- |
| 0.5B local, 128 in and 64 out | 750 ms | 50 ms | 90 ms |
| 0.5B local, 1,024 in and 128 out | 4,000 ms | 65 ms | 110 ms |
| 7B hybrid, 128 in and 64 out | 6,000 ms | 250 ms | 400 ms |
| 7B lab, 512 in and 128 out | 750 ms | 45 ms | 80 ms |

### What the client measures

1. Time to first token (TTFT) ends at the first nonempty text. Start at submission for local interaction or the scheduled arrival for open loads. Include queue time. Record first committed ID separately.
2. Time per output token (TPOT) is elapsed time from first to last delivered ID divided by the number of subsequent IDs. Timestamp all IDs in one delivery together. Record natural stops and empty results separately. A one-token TPOT is undefined.
3. Find each request’s longest interval between nonempty deliveries. Compute p99 across those maxima. Record a single delivery as zero subsequent wait and report its frequency. Also record first-to-final time and time to terminal status.
4. For fixed output, set the deadline to the TTFT allowance plus one TPOT allowance per subsequent token plus 250 ms for finalization. Count success only when all three limits, valid output length and the terminal deadline hold.

> **Test the measurement itself**  
> If 64 tokens arrive in four groups of 16 separated by 300 ms, TPOT is 900 divided by 63, about 14.3 ms. The maximum visible gap is still 300 ms. This fails the short local gap limit even if first text was fast.

## 64 / How to confirm p99

**Master plan · Measurement   /   Evidence**

Distinguish exploratory tests from confirmation. Measure the successful output of the whole system and preserve all unsuccessful attempts.

| Stage | Protocol | Decision |
| --- | --- | --- |
| Development | 10 warmups, then 100 measured calls per case. Use seeds 17, 29 and 43. | Inspect individual stalls and p95. Tune 0.25, 0.5, 1, 2, 4 and 8 requests per second, extending to overload. |
| Exploration | Use 61, 67 and 71. Replay the frozen choice and competitors once. Keep rate tuning on development traces. | Compare steady and burst traffic. Record why rising load breaks the target. |
| Confirmation | Hold back 101, 103 and 107. Use 10,000 offered requests per seed, profile and configuration. | Run the frozen baseline and candidate. Use fresh unused seeds for later retries. |
| Inference | Nearest-rank percentiles. Resample paired time blocks 2,000 times. Report 2.5th and 97.5th percentiles. | Require each upper latency bound within its cap. Weak tail evidence stays exploratory. |

### Counting outcomes

Generate steady exponential gaps. For bursts use 25 seconds at half the nominal rate then five seconds at 3.5 times the rate. Save actual arrival schedules. Resample whole requests in matched 60-second arrival blocks or longer when correlations persist. For local pairs group consecutive requests spanning at least 60 seconds in both runs.

Count every offered request once. Require the 95% lower bound of joint success to reach 99% and the upper bound of failure or rejection to stay at or below 0.5% per run. A zero-failure bootstrap alone is insufficient. Use a justified rare-event bound or leave the claim open. Goodput is successful requests divided by wall time including drain.

> **Budget for confirmation**  
> At 0.25 requests per second, 10,000 requests take about 11.1 hours before drain. Three runs for both baseline and candidate take about 66.7 hours in sequence for one profile. Do not hide that cost inside development estimates.

## 65 / What must fail in testing

**Master plan · Verification   /   Review gates**

Keep one minimal failure case for each new mechanism. Exercise fault controls in validation builds and qualification in the exact installed release. Preserve inputs and first divergence.

| Risk | Deliberate challenge | Required observation |
| --- | --- | --- |
| Wrong arithmetic | Swap a rotary pair, omit Q bias or select the wrong KV group. | First incorrect tensor is identified before token selection. |
| Packed storage | Reverse a nibble, shift a scale, truncate a shard or corrupt an alias. | Reject malformed storage or fail an exact comparison. Never accept a partial artifact. |
| Resource pressure | Make a host allocation fail after device credits, or close a view mid-transfer. | Restore credits and hold storage until readers finish. No partial plan is visible. |
| Ordering | Reuse a page or replay slot while its previous completion is delayed. | Epoch and generation prevent reuse. A later request matches a fresh run. |
| Cross-request state | Present identical suffixes under different prefixes, tenants or model revisions. | Zero unauthorized sharing. Output and cache state stay isolated. |
| Speculation | Reject the first and last proposals, then cancel before a bonus. | No rejected token reaches the stream. The next target distribution is unchanged. |
| Distribution | Delay or lose a rank in a collective. Return an old decision to a rebuilt group. | Bounded group teardown with no partial commit or silent replay. |
| Latency | Inject bursts, a blocked reader, an overloaded queue and a lagging load generator. | Every arrival is counted. Broken generator runs are invalidated and retained. |

### Promotion rule

For a speed optimization, compare one change at a time, then repeat in combination. Treat a p99 maximum gap regression above 3% or any missed hard limit as material. A capacity-only improvement may justify a separate profile. When evidence is inconclusive, keep the simpler qualified path.

> **Regression cadence**  
> Run tiny fixtures on each change, native checks on candidate merges, fault and hardware suites on scheduled runs, and complete installed-package tests before each release.

## 66 / Plan the work around available hardware

**Master plan · Delivery   /   Resource plan**

These are rough engineering budgets for one experienced full-time contributor. A day means a working day. They exclude lab queues, purchasing, lengthy confirmation, distribution approvals and extra OS ports.

| Scope | Working days | Re-estimate after |
| --- | --- | --- |
| I · M0-M5 | 31-51 | First installed text adapter and real-model load. CPU-only subset takes 24-39. |
| II · M6-M7 | 10-20 | Exact packed bytes and the first sustained 7B panel. |
| II · M8-M9 | 10-15 | First bounded conversion and the serialized CPU/GPU trace. |
| II · M10 | 10-15 | Feasible grid and pilot workloads. Phase II totals 30-50 days. |
| III · M11-M12 | 15-25 | First mixed batch, client cancellation and overload replay. |
| III · M13-M14 | 15-30 | First measured launch gap and proposal acceptance curve. |
| III · M15-M16 | 20-40 | Physical link measurements and degree-two correctness. |
| III · M17 | 15-30 | First working kernels on compatible NVIDIA and AMD hosts. |
| III · M18-M19 | 10-20 | First end-to-end soak, reproduction and release review. |

### Three useful stopping points

1. The portable CPU release can stand alone. Finish M4 and its M5 checks to demonstrate custom CUDA on a real device.
2. The strongest local portfolio milestone is the hybrid study. Allow 61-101 working days through Phase II including one CUDA target.
3. Exploring every Phase III track adds a provisional 75-145 days. All tracks total 136-246 working days, roughly 27-49 five-day weeks. Treat the lab range as low-confidence until the first real device trials.

> **Work that can proceed independently**  
> After M6, run mapping and platform probes alongside CPU optimization. After M12, prefix reuse, graph replay, speculation and distributed control have independent tests. The estimates count effort once even if work overlaps.

## 67 / Reproduce the larger-model study

**Master plan · Inputs   /   Research references**

The first checkpoint, exact prompt and platform references are on pages 23 and 29-30. Record local file hashes for every new artifact before conversion.

### Additional immutable inputs

Qwen/Qwen2.5-7B-Instruct revision

a09a35458c702b33eeacc393d103063234e8bc28

Salesforce/wikitext, wikitext-2-raw-v1 revision

b08601e04326c79dfdd32d625aee71d232d685c3

### Model, loading and runtime sources

21. [Qwen · 7B configuration and sharded tensor index](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28)
22. [Salesforce · WikiText-2 raw v1, fixed revision](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1)
23. [Microsoft · file mapping and view lifetimes](https://learn.microsoft.com/en-us/windows/win32/memory/file-mapping)
24. [Microsoft · CPU instruction-set discovery](https://learn.microsoft.com/en-us/cpp/intrinsics/cpuid-cpuidex?view=msvc-170)
25. [NVIDIA · CUDA C++ best practices for transfer and execution](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-best-practices-guide/index.html)
26. [Dao et al. · FlashAttention, tiled exact attention](https://arxiv.org/abs/2205.14135)
27. [Kwon et al. · PagedAttention and KV memory management](https://arxiv.org/abs/2309.06180)
28. [NVIDIA · CUDA Graphs, capture and execution](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)
29. [Agrawal et al. · Sarathi-Serve and chunked prefill](https://arxiv.org/abs/2403.02310)
30. [Leviathan et al. · speculative sampling and verification](https://arxiv.org/abs/2211.17192)

### Parallel execution, backends and evaluation

31. [Shoeybi et al. · Megatron-LM tensor partitioning](https://arxiv.org/abs/1909.08053)
32. [Triton · supported platforms and hardware](https://github.com/triton-lang/triton#compatibility)
33. [Triton · tiled matrix multiplication and tuning](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)
34. [AMD · HIP language extensions and hardware wave widths](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_cpp_language_extensions.html)
35. [NVIDIA · NCCL collective semantics](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)
36. [AMD · RCCL collective communication](https://rocm.docs.amd.com/projects/rccl/en/latest/)
37. [Zhong et al. · DistServe, goodput and latency objectives](https://arxiv.org/abs/2401.09670)
38. [Hugging Face · perplexity with finite context and overlapping windows](https://huggingface.co/docs/transformers/en/perplexity)
39. [llama.cpp · benchmark options and output fields](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md)
40. [vLLM · benchmark workload and measurement options](https://docs.vllm.ai/en/latest/benchmarking/cli/)

> **How to use the sources**  
> Use model files for tensor shapes and tokenizer data. Use papers and vendor references to specify behavior and tests. Implement the numerical kernels in the project. Run llama.cpp and vLLM only as external benchmarks under documented matching conditions.

## 68 / Make the result independently reviewable

**Master plan · Portfolio   /   Final demonstration**

The strongest demonstration links a constraint to an engineering choice and a reproducible measurement. Choose the highest verified release and keep unsupported options visible.

| Time | Demonstration | Evidence to show |
| --- | --- | --- |
| 0:00-0:45 | Open the offline 0.5B package and run the pinned prompt. | Exact prompt IDs, first greedy choice and largest raw logit error. |
| 0:45-1:35 | Change one kernel path on the same input. | CPU baseline, actual device or SIMD selection, numerical delta and elapsed time. |
| 1:35-2:50 | Load a packed model. Lower one memory cap and request the same context. | Owner-level byte counts, a feasible cut or explicit refusal, then a successful smaller profile. |
| 2:50-4:00 | Replay mixed prompts and cancel one request. If serving is pending, use the local cancellation trace. | Live and retired KV, visible gaps, final statuses and a clean retry. |
| 4:00-5:00 | Explain the most important comparison, including a miss or tie. | One trace, a feasible placement chart, a quality limit and the next measured bottleneck. |

### Minimum evidence bundle

1. A tagged source revision, build manifest, installed package digest, dependency notices, model and fixture digests, target identity and reproduction instructions.
2. Raw workload records, client event timings, machine state, failures, memory peaks and a summary that can be recomputed. Use public benchmark fixtures. Exclude private prompts and model payloads.
3. A decision log showing what shipped, what failed, what needs a different machine and which experiment would change the decision.

> **First action**  
> Start at task 01 on page 9. Use the page 69 route for the first correct scalar token. Prove the native text adapter separately, then qualify the package.

## 69 / Get a correct token earlier

**Master plan · Revision 2   /   Build sequence**

Run two workstreams on the same CPU. One proves the math from tiny arrays. The other proves the installed package can open a model and tokenize text. Neither needs a GPU.

**Parallel work** After the core checks, exercise the tiny model and the local text adapter independently. Join both results before step 24b on the real model.

| Review point | Work to take first | What to show |
| --- | --- | --- |
| Core is safe | 01-04. Pick one native CPU build. Freeze shape, byte, error and ownership rules. | Checked storage rejects a wrapped span. A small consumer opens and closes twice safely. |
| 24a · First token | Take the tiny portions of 13-14 and 16-24. Supply test-only in-memory tensors. Run the fixed ID on page 70. | Input 3 selects 5. All raw scores agree. The asymmetric version must also expose each injected mistake. |
| Text is portable | 05-12. Prove the installed adapter with miniature data, then the exact raw and chat IDs. Validate files through a retained handle. | A relocated package reads a Unicode path and the pinned tokenizer works offline. |
| 24b · Real model | Join both paths. Complete 13-18 for real assets, then 19-24 on the three anchors. | The 24-layer model meets the numerical gates. A deliberately wrong head group fails at the expected tensor. |
| First usable build | 25-36. Add admission, streaming, cancellation and recovery. Then 45-52 for the CPU artifact. | One local prompt, one rejected request and one clean retry on a machine without a GPU SDK. |

> **How to track partial work**  
> The task numbers stay stable. Record 24a in the evidence field and keep task 24 in progress until 24b passes. A missing model download can delay 24b without preventing the tiny tests. The package still requires every applicable earlier gate.

## 70 / A first prediction you can check by hand

**Master plan · Revision 2   /   Test fixtures**

Use these constructed examples before trusting any generated reference. They test the harness as well as the engine. The tiny model uses its own ID range.

### A two-block identity fixture for task 24a

Use the 32-channel model in step 13. Set all normalization gains to one, all block projections and biases to zero, and both residual paths to their usual addition. Tie the embedding and head. Fill row 3 with ones, row 5 with twos and every other row with zeros. Feed one token, ID 3. Use epsilon 0.000001 and FP32 activations.

Both blocks return the unmodified vector of ones. The final normalization divides every channel by the square root of 1.000001. Row 3 scores about 31.999984. Row 5 scores about 63.999968. Every other score is zero. The winning ID is 5. Compare scores before filtering.

| Independent check | Input or change | Expected result |
| --- | --- | --- |
| Head tie | Make row 4 equal row 5. Use input 3 again. | ID 4 wins the tie. An invalid row with a larger score still loses. |
| RMS normalization | Apply unit gain and the same epsilon to 3, 4, 0, 0. | First two elements are about 1.1999999 and 1.5999999. The others stay zero. |
| Split-half rotation | Use width 4, position 1, base 1,000,000 and vector 1, 2, 3, 4. | Before storage rounding expect -1.984111, 1.995999, 2.462378, 4.001998. |
| Causal visibility | Scores after scaling are ln(3) and 0. Values are (2, 6) and (10, -2). | Both visible gives (4, 4). Mask key two and the answer becomes (2, 6). |
| Packing tail | One W4 group starts with 7 and -7, the rest is padded zero. | Scale one. First byte 0x97. All remaining bytes are zero. |

> **Why a second fixture remains essential**  
> Zero projections hide wrong biases, misplaced rotary pairs and broken masks. Freeze a second asymmetric weight array with a digest and nonzero Q, K and V biases. Require all four step 16 mutations to fail there.

## 71 / Find every split that fits both pools

**Master plan · Revision 2   /   Capacity worksheet**

The workbook’s Placement tab estimates payload for the pinned 7B model. Change the net memory allowances, slot count, positions, weight precision and group width. Use the results to select trials.

### Rebuild the counts from model dimensions

Each layer has 233,046,016 matrix values. Count query and output at full width, two 512-wide key and value projections, and three 18,944-wide feed-forward matrices. Two normalization vectors and three biases add 11,776 FP16 values per layer. Each of the two separate vocabulary matrices contains 544,997,376 values.

A W4 group of 64 stores 32 code bytes plus a two-byte scale. Each layer then needs 123,829,248 bytes for weights. FP16 keys and values add 2,048 bytes per position per layer. A 16-position page adds 32 KiB per layer. Put the embedding on CPU and the head plus the final 7,168-byte norm on GPU.

| Example inputs at 4K per slot | GPU layer range | Decision at 17 GPU layers |
| --- | --- | --- |
| W4 group 64, one slot | 10 through 17 | Fits. GPU payload is about 2,419.70 MiB. |
| W4 group 64, two slots | 11 through 16 | Short by 32.95 MiB. Drain before changing the cut. |
| W4 group 32, one slot | 11 through 16 | More scales displace one GPU layer. |
| W4 group 64, five slots | 14 only | This is a capacity stress case outside the first service profile. |
| W8 group 64, one slot | None | No legal hybrid split under these allowances. |

### Limits of this screen

Start with 2,626 MiB host and 2,522.75 MiB device available after reserves. The worksheet assumes equal-length reservations and separate pools. Round each slot up before multiplying. For mixed lengths, sum individually rounded slots. Treat full CPU or GPU placement as separate endpoint plans.

> **A passing row permits a trial**  
> Replace estimates with exact padded bytes and observed peak scratch, staging, runtime, page metadata and safety margins. Test allocation, warmup and residency before real admission. Never add device and host budgets together.

## 72 / Who can publish or reclaim a token?

**Master plan · Revision 2   /   Failure semantics**

A cancelled request can still own a live GPU buffer. Give publication and reclamation different conditions. Use one commit owner per request even when many devices contribute.

| State | Only permitted transition | Evidence to retain |
| --- | --- | --- |
| Waiting | Accept into a bounded queue. Expire or reject without holding KV credits. | Submitted time, deadline, terminal reason and no page ownership. |
| Reserved | Acquire every owner’s credits plus output space and a descriptor. Roll back on any refusal. | Old length, exact write interval, epoch, plan generation, step and unique lease IDs. |
| Running | Read the committed prefix. Write only private ranges. Never reuse a mutable graph descriptor. | One completion per owner on its actual stream. Ignore duplicates and stale generations. |
| Ready | Recheck the epoch and step under the commit lock. A cancellation that won first discards the step. | All owners succeeded. Verify enough output space for the whole result, including a speculative burst. |
| Committed | Atomically advance valid length, pending ID, sampler cursor and sequence number. Enqueue immutable output. | One ordered event or terminal status. A disconnect can suppress queued bytes. Already delivered bytes stand. |
| Retiring | Wait for the last device reader, transport and writer. A timeout can trigger teardown, never unsafe reuse. | Return credits once. On lost device retire the entire affected generation and rebuild it. |

### A concrete race to replay

Delay the GPU completion for request 9, epoch 41. Cancel it, then submit request 9 at epoch 42. The new request may use different storage or wait. Deliver the old completion twice after the new request begins. Neither event can advance epoch 42 or return its credits.

> **Distributed failure rule**  
> One leader publishes only after all required acknowledgments. If it dies after a decision but before delivery is known, end the affected stream as indeterminate and rebuild the group. No transparent retry and no exactly-once network delivery claim.

## 73 / Check every speculative exit

**Master plan · Revision 2   /   Speculation**

Use the same prefix on the target-only and speculative paths. Begin with 17 valid KV rows and an already delivered pending ID A. The draft proposes B, C and D. No stop ID is visible text.

| Outcome | New visible IDs | Committed KV and next action |
| --- | --- | --- |
| B rejected for X | X | 18 rows through A. X is pending. Discard every proposed row. |
| B accepted, C rejected for X | B, X | 19 rows through B. X is pending. Drop C and D. |
| All accepted with room for Y | B, C, D, Y | 21 rows through D. Y is the target bonus and remains pending. |
| Only two outputs left | B, C if both match | Truncate the proposed depth before launch. End at the cap with no bonus or extra forward pass. Retire the private range. |
| C is an accepted stop | B | End once. Suppress the stop and later IDs. No draft continuation or bonus is released. |
| Cancelled before commit | None | The old 17 rows remain the last committed prefix. Retire every tentative write after completion. |

### A probability check with no model involved

For IDs A, B, C and D use target probabilities 0.5, 0.2, 0.2, 0.1 and draft probabilities 0.2, 0.5, 0.2, 0.1. The accepted mass per ID is the smaller of the two probabilities. That gives 0.2, 0.2, 0.2, 0.1. Only a proposed B can be rejected, with conditional probability 0.6.

The total rejected mass is 0.5 times 0.6, or 0.3. The only positive target deficit is on A. Every replacement must therefore be A. Final mass is exactly the target. Repeat with the 100,000-draw check from task 122 and preserve the seed [30].

> **Define what must match**  
> Greedy verification must reproduce target IDs. Correct stochastic verification must reproduce the distribution. Different valid random draws may yield different text. Freeze the random stream contract for deterministic replay of a single configuration.

## 74 / Can placement prediction beat a table?

**Master plan · Revision 2   /   Flagship experiment**

If the experiment times every candidate, a simple lookup can choose the best observed one. Beating only a maximum-layer rule would leave that alternative unanswered.

| Policy | Permitted information | What would make it useful |
| --- | --- | --- |
| A. Maximum layers | Memory-feasible cuts and the same calibration traces as B and C. Tune workers and chunk size at the largest suffix. | A small and predictable policy wins when moving weights to the GPU hides the CPU bottleneck. |
| B. Direct lookup | For each calibrated workload, retain the feasible row with the lowest p95 longest pause after TTFT and TPOT screening. | Gives the strongest measured simple alternative without a timing model. |
| C. Stage predictor | Use the same traces to estimate CPU, copy, GPU and flush dependencies. Keep fit and evaluation separate. | Predicts an advantageous cut when the workload mix changes or stage contention matters. |

### Freeze the decision before looking at final outcomes

1. Give all three policies the same 18-candidate grid and 100 calls per feasible row. Full coverage costs at most 1,800 calibration calls shared by the policies. Use the same prompt IDs, power mode, order balancing and overlap setting.
2. Choose the stronger of A and B on a separate development split by the same screening rule. Break a tie toward A. Record both finalists, their complete settings and the comparison against C. Never choose the comparator from confirmation results.
3. Report both simple results. For the primary comparison use the preselected one. If it chooses the same configuration as C, call a tie. Otherwise apply task 90 with paired confirmation traces.
4. For a separate generalization study, withhold one workload bucket entirely. Give the lookup a declared nearest-bucket fallback. Require a new memory check for every policy. Score prediction error on that withheld bucket.

> **What to ship**  
> Keep the simpler policy if the primary test misses or the evidence is inconclusive. Separately publish the feasible memory frontier, calibration cost, peak bytes, longest pauses and a trace explaining the choice.

## 75 / Keep throughput and latency comparable

**Master plan · Revision 2   /   Benchmark integrity**

A forced token sequence isolates computation. A live client measures user experience. Mixing these workloads can make an optimization look faster without improving generation.

| Mode | What stays fixed | What it can establish |
| --- | --- | --- |
| Teacher-forced replay | Identical prompt and continuation IDs, tensor layout and cache state. Run selection for diagnostics but feed the prescribed next ID. | Operator time, stage work, numerical agreement and matched throughput. Exclude these trials from service p99. |
| Fixed-length generation | Generate from the actual model. Use a declared harness-only stop mask for exactly N emitted IDs. Apply the same rule to draft, target and every competitor. | Client timing for a named synthetic length. A competitor that cannot match the stop policy belongs in a separate row. |
| Natural conversation | Same client prompt and normal stop policy. Preserve actual output length, first text, final status and delivered bytes. | Real completion behavior. Group by actual length. Report empty and single-ID outcomes separately. |
| Open load | Schedule arrivals independently of completions. Record every offered request, lag, failure and drain time. | Maximum goodput meeting all constraints. A lagging generator invalidates the trial. |

### A false pass to catch deliberately

Among 10,000 offered requests let 60 miss TTFT, another 60 miss TPOT and a different 60 miss the gap limit. Every marginal limit passes on 99.4% of requests. Only 9,820 meet all three. Joint success is 98.2%, so this profile fails the 99% gate before uncertainty is considered.

### Minimum data for one request

Keep run identity, anonymous request ID, scheduled and actual submission, first visible delta, per-fragment count and timestamp, total emitted IDs, terminal timestamp and reason. Use the client clock for differences. Keep correlated host and device spans separately.

> **Avoid test-set leakage**  
> Use validation data for quality tuning. Confirm the chosen model profile on the held-out test set once. New tuning after a failure requires fresh evaluation data. Never silently reuse reported confirmation traffic to tune the next winner.

## 76 / Separate progress from qualification

**Master plan · Revision 2   /   Release decisions**

Use one tracker for implementation progress. Issue distinct evidence records for native CPU, CUDA, hybrid and service claims. A task marked done on one device cannot qualify an untested device.

| Route | What it depends on | Proof required to publish |
| --- | --- | --- |
| Local CPU | 01-36 and 45-52 on one named CPU target. The eight M4 tasks are independent. | A frozen native package, offline text and clean retry, numerical report, raw timings and external comparison. |
| Local CUDA | CPU route and 37-44. Repeat 45-52 for the actual companion and host pair. | A forced device trace, same-host CPU comparison, compatibility and lifetime tests for the native companion. |
| Hybrid study | M6-M10 and a qualified device for the live split. Require a real 7B run to advertise 7B support. | A measured cut and quality report or a clearly labelled infeasibility study. A negative result can close the study only. |
| Eager service | M5 CPU, M11, M12, M18 and M19 for the selected artifact. | Mixed requests, isolation, bounded queues, cancellations, fault recovery and client traces. A p99 claim requires page 64. |
| Optional features | M13-M17 as applicable. Enable each separately, then run M18 on the actual combination. | Named package, model, host, driver, layout and topology. Never merge separate successes into an untested combination. |

### How to use the workbook

Use Tasks to record a result and its location. Milestones aggregates documented work. The Routes sheet counts progress for selected paths. Placement is a separate model of payload limits. A filled evidence cell records a reference. A reviewer still needs to check the underlying report.

> **What invalidates prior evidence**  
> A change to shipped bytes, layout, numerical policy, hardware target, driver or workload invalidates the affected claim. Retain the historical record with its original identity. Re-run affected checks before promoting the replacement.
