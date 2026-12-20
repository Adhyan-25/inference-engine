# What earns a support label?

Each published artifact needs its own matching report. A Windows CPU pass gives no evidence about a Linux loader, an ARM64 dependency or a CUDA kernel.

## Four separate decisions

|Claim|Required evidence|
|---|---|
|CPU release|The cpu-release route through 052 on one native target, including the FP16 validation screen at 185. Verify text, numerical errors, installation, memory, cancellation and timing from the frozen archive.|
|Full Phase I|A qualified CPU package, one external baseline and the cuda-release route through 165 on at least one real CUDA target. Keep the CPU-only package usable without any vendor stack.|
|Portability|Require at least one native x86-64 and one native ARM64 CPU report to demonstrate both architectures. Name every supported OS and architecture pair individually. All six claims require all six reports.|
|Performance|Publish measured data with hardware and workload identity. Broad CUDA coverage requires at least two tested generations. A tail-latency claim requires its own confirmation protocol.|

## Required support record
1. Identify package digest, source revision, dependency locks, build flags, runtime floors, target triple, process architecture and execution mode. Include driver and compiled images when applicable.
2. Attach exact asset and fixture digests, deterministic repeats, worst errors, near ties, mutation outcomes, cancellation history, memory profiles and the smallest real profile exercised.
3. Attach raw timing data, reference configurations and exclusions, clean installation record, known failures and reproduction instructions. Keep downloaded weights and private prompts out of source control.
4. Use planned, build-only, native-tested, failed and release-qualified as distinct states. Record translated runs separately. Record the reason for every missing result.

> **How a seventh target joins**  
> Start with 01-08. Port only missing platform services and packaging. Reuse the decoder and fixtures. Run through M3 and the applicable M5 checks. Add a device module only when there is hardware to qualify it.
