# Inference engine

Phase I starts with the [release contract](docs/architecture/phase-1.md).
The development target is Windows 11 x64. No platform or package is qualified.
The current build runs a two-block synthetic transformer in memory. It predicts
token **5** from input **3**. The separate Windows checks load a pinned
Qwen2.5-0.5B tokenizer and run [all 24 layers on the CPU](docs/verification/checkpoint.md)
against a local, independently generated reference. The public session header
describes the future library API. Interactive generation is still pending.

## Windows text integration

Run `pwsh -NoProfile -File tools/build/text.ps1 -Provision` once and omit
`-Provision` for offline builds. This installs a miniature tokenizer test,
a source API consumer and the CPU diagnostic under `build/text-dist`.
For the real Qwen text cases, see the [setup and checks](docs/verification/text.md).
Downloaded weights stay outside Git.

The [runtime checks](docs/verification/runtime.md) cover admission, memory
reservations, contiguous FP16 KV, chunked prefill, UTF-8 output and synthetic
client timing. The real checkpoint tests run separately from the small
diagnostic and require the pinned local assets.

## Build the CPU diagnostic

Use CMake 3.25+, Ninja and an x64 C++20 compiler on PATH. The current scalar
worker checks the x64 floating-point environment and rejects other architectures.
The diagnostic requires no downloads, Python, Rust, tokenizer, checkpoint or GPU.

```sh
cmake --preset diagnostic
cmake --build --preset diagnostic
```

Run `build/diagnostic/engine-diagnostic` (append `.exe` on Windows).
On the development machine, `./tools/build/windows.ps1` builds the pinned
profile and runs the tests without changing the system PATH. On a fresh
Windows x64 developer machine with uv, curl and tar, add `-Provision` once
to fetch the compiler and build utilities into the local application cache.

Use the `verify` preset for tests. To reproduce the Windows development build,
put the tools in [dependencies.lock.json](dependencies.lock.json) on PATH
(LLVM-MinGW bin first), then run

```sh
cmake --preset windows-llvm
cmake --build --preset windows-llvm
ctest --preset windows-llvm
```

Use a fresh build tree after changing compilers. Supply a CMake toolchain
file for cross compilation. Tests build there, but only native configurations
register executables with CTest. Configure host tools in a separate native tree.
`ENGINE_CPU_PACKAGE` and `ENGINE_CUDA` are reserved for later deliverables.
Unsupported requests fail during configuration.

## Reproduce the synthetic references

See the [tiny model](docs/numerics/tiny.md) and
[independent oracles](tools/reference/README.md). In a separate native build
tree, `-DENGINE_HOST_TOOLS=ON` enables the `check-fixtures` target with
CPython 3.13.18. The diagnostic has no dependency on the reference tools.

```sh
python -B tests/fixtures/tiny/generate.py
python -B tools/reference/tiny.py
python -B tests/negative/mutations.py
ctest --preset windows-llvm -V -R tiny-forward
```

The [validation notes](docs/verification/tiny.md) describe the comparisons.
The [implementation handoff](docs/superpowers/plans/engine-v3/handoff.json)
lists the evidence and next task. Run `python -B tools/verification/check.py`
to verify the current records, their prerequisites and the file digests.
Run 01 preserves the initial checks. Run 02 covers the tiny build, and
run 03 records the native text and checkpoint work.
