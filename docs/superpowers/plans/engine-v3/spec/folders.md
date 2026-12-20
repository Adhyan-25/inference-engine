# Proposed folder structure

Create each directory when its first test or implementation has a home. This map describes future work. The planning deliverable adds documentation only.

|Directory|Contents|Scope|
|---|---|---|
|include/inference/|session, request, result, diagnostics|Source-level C++ API|
|apps/cli/|inspect, generate, output|User entry point|
|src/core/|tensor/, numeric/, status/, sizes/|Types and bounds|
|src/platform/|files/, memory/, clock/, devices/|Host services|
|src/store/|manifest/, safetensors/, weights/|Model storage|
|src/models/qwen2/|config/, decoder/, positions/|Decoder order|
|src/text/|template/, codec/, stream/|Text and IDs|
|src/backends/|contract/, cpu/, bridge/, cuda/|Kernel ownership|
|src/runtime/|planning/, cache/, prefill/, output/, sampling/, session/|Single session|
|adapters/tokenizer/|native bridge and version lock|Private text library|
|cmake/|toolchains/, options/, packaging/|Target builds|
|packaging/|windows/, linux/, macos/|Installed bundles|
|assets/manifests/|model and tokenizer identities|No model payloads|
|tools/|assets/, reference/|Offline preparation|
|tests/|fixtures/, operators/, decoder/, cache/, selection/, conformance/, platform/, device/, lifecycle/, install/|Unit and integration|
|benchmarks/|workloads/, reports/|Reproducible runs|
|docs/|architecture/, verification/, numerics/, support/, decisions/, releases/|Design and evidence|
|.github/workflows/|CPU and device jobs|Proposed CI location|

## Repository rules
Expose the session, request, result and diagnostic types through the public include directory. Keep model details, device handles, tokenizer internals and scratch buffers private. Keep CMakeLists.txt, CMakePresets.json, README.md and the dependency lock at the repository root.

Group related tests under tests/ as each task lands. Version the small fixtures and manifests. Exclude downloaded weights, caches, generated build trees, machine-specific settings and private prompts. Store large numerical references by digest and keep instructions for reproducing them.

> **Growing the tree**  
> Add a device directory only with a working backend and conformance tests. Keep one decoder definition. A new machine should need a capability probe, a backend or a package recipe, never a copy of the model logic.
