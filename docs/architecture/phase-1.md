# Phase I release contract

A local session accepts **one active request**. A second concurrent request is refused.
Input is raw text or a single user message rendered by the fixed chat template.
Decode greedily over valid IDs, breaking exact ties in favor of the lower ID.
The budget is **4,096 total positions** per request, including the formatted prompt,
special tokens and generated IDs. Reject over-budget requests before execution.
A synthetic token diagnostic exercises only the numerical path.

## Native CPU target matrix

The first packaging target is **Windows 11 x64**, matching the development host.
All six rows are unqualified. The toolchains below are packaging candidates.
A local diagnostic with a different compiler has its own evidence.

| Native target | Candidate toolchain | State | Missing evidence |
|---|---|---|---|
| Windows 11 x64 | VS 2022 MSVC x64, Windows SDK | planned | Clean offline install, CRT and DLL discovery, console and redirected I/O |
| Windows 11 ARM64 | VS 2022 MSVC ARM64, native Rust | planned | Native process, tokenizer and dependency architecture |
| Linux x86-64 | Ubuntu 24.04 LTS, GCC and Clang | planned | glibc and C++ symbol floors, baseline instruction run |
| Linux AArch64 | Ubuntu 24.04 LTS, GCC and Clang | planned | Native ABI, baseline instructions, constrained memory |
| macOS Intel | macOS 15, Apple Clang x86-64 | planned | Intel host, deployment floor and bundled libraries |
| macOS Apple silicon | macOS 15, Apple Clang arm64 | planned | Native process, SDK, dependencies and any universal slices |

Require C++20, a 64-bit address space, eight-bit bytes, little-endian IEEE binary32,
local files and software half conversion. Generic code and dependencies must run
on the target baseline without AVX2, F16C, optional ARM half arithmetic or a GPU.
Record exact OS patches, target triple, library versions and process architecture.
Translated runs are separate. A port starts at planned, can be build-only,
native-tested or failed, and earns release-qualified only for a matching artifact.
Each untested pair stays open. Demonstrating both architectures requires native
x86-64 and ARM64 reports.

## Evidence gates

* A **CPU package** must run offline without vendor software. Qualify an installed
  frozen archive on one native row via [cpu-release](../superpowers/plans/engine-v3/routes/cpu-release.json)
  through 052, including the 185 FP16 screen. Verify text, numerics, installation,
  memory, cancellation and timings.
* A **CUDA companion** has a separate planned row for Windows x64 on a 4 GB
  GTX 1650. No device result exists. Probe executable images, arithmetic and free
  memory at runtime. Record driver and device identity and force real kernels.
  Full Phase I requires the qualified CPU package, an external baseline and
  [cuda-release](../superpowers/plans/engine-v3/routes/cuda-release.json) through 165.
  Further platforms and devices need their own reports.
* Bind each claim to the [qualification record](../superpowers/plans/engine-v3/spec/qualification.md).
  Keep support, cross-platform coverage and measured performance separate. Broad
  CUDA coverage needs two tested generations. Tail latency needs its own study.
