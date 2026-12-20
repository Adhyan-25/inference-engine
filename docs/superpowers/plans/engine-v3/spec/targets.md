# What “portable” means here

The six rows below are proposed test environments. Each starts as planned. Image versions are candidate lab fixtures only. Run the same offline CPU path on all six. Record exact patch levels, target triple and library versions with each result.

|Native CPU target|Proposed first build|What needs separate proof|
|---|---|---|
|Windows 11 x64|24H2 image, VS 2022 MSVC x64 and Windows SDK.|Run without GPU or build tools. Test redirected text, DLL discovery and the C runtime.|
|Windows 11 ARM64|24H2 image, VS 2022 MSVC ARM64 and matching Rust target.|Verify native process, tokenizer and dependency architecture. An emulated x64 pass is a separate result.|
|Linux x86-64|Ubuntu 24.04 LTS, GCC release build and Clang cross-check.|Publish actual glibc and C++ symbol requirements. Test without optional instruction extensions.|
|Linux AArch64|Ubuntu 24.04 LTS, native GCC and Clang check.|Verify the ARM64 ABI and baseline on real hardware. Recheck output with a constrained memory limit.|
|macOS Intel|macOS 15 on compatible Intel hardware, Apple Clang x86-64.|Verify minimum deployment target and every bundled library. Run on Intel hardware for this row.|
|macOS Apple silicon|macOS 15, Apple Clang arm64, matching SDK.|Test a native arm64 process. Inspect both slices before proposing a universal package.|

## Common floor
Require C++20, 64-bit addressing, eight-bit bytes, little-endian representation, IEEE binary32 and local files. Include software half conversion. Allow only the declared target’s baseline instruction set in generic code and dependencies. Require no AVX2, F16C, optional ARM half arithmetic or GPU.

> **The accelerator is an additional row**  
> Treat the 4 GB GTX 1650 as the first constrained CUDA profile. Probe available memory, executable image and supported arithmetic at runtime. Never select a kernel by product name. Start CUDA qualification on Windows x64 or Linux x86-64. AMD, Intel and Apple GPU owners can use a qualified CPU package. HIP, Metal, other CUDA platforms, musl, mobile, RISC-V, 32-bit and big-endian hosts each require explicit porting or separate validation.
