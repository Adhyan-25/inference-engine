# Which tests run where?

Keep pre-merge checks small enough to run offline. Separate simulated error coverage, real-device evidence and clean-machine verification. A skipped test cannot become a green release check.

|Trigger|Workload and environment|Failure or evidence|
|---|---|---|
|Every change|Clean CPU diagnostic, installed text, tiny-model math, property tests for spans and cache, malformed inputs and forced provider failures.|Fail on numerical drift, missed negative control, optional vendor linkage or stale event. Save seed and smallest reproducer.|
|Merge candidate|Native x86-64 and ARM64 where available. Debug and optimized builds. Test on a baseline CPU with optional instructions unavailable. Recheck redirected I/O and relocation.|Inspect final instructions and the entire dependency graph. Run compiler-supported address and undefined-behavior checks. Use a separate race-detector build where supported.|
|Scheduled stress|Mutate bounded headers, UTF-8, lengths and cancellation timing. Run the 1,000-session tiny suite, 20 real requests in one session, constrained memory and long prefixes.|Check live bytes, high-water marks, event order and handles. Report retained allocator memory separately. Archive each regression as a minimal fixture.|
|Physical CUDA|Force CPU and CUDA on the same machine. Run code-image and driver checks, memory, initialization, shared-memory race and barrier diagnostics [08].|Record device ID and work performed. A fallback, unsupported tool or skipped diagnostic is visible. Document any alternative validation.|
|Release candidate|Install each frozen archive outside the source tree. Run full text, real-model conformance, cancellation and timings without developer tools.|Collect evidence for the exact target. Any repack requires fresh checks. Retain unavailable and failed results.|

## Boundary lengths
Use 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128 and 129 routinely. Add 1,024 and 4,095 on the real model. Run 4,096 as a forward-only case and reject a 4,096-token prompt plus one output. Measure memory separately from sanitizer runs.

> **Regression rule**  
> Keep every failing seed and expected first discrepancy. Redact prompts and machine paths. Give any skipped platform test a reason and an owner before making a claim about that platform.
