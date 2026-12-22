# Inference engine

Phase I starts with the [release contract](docs/architecture/phase-1.md).
The development target is Windows 11 x64. No platform or package is qualified.
The [Windows CLI](apps/cli/README.md) and [C++ API](include/inference/cpu.hpp)
generate local text with Qwen2.5-0.5B-Instruct on CPU. The
[checkpoint tests](docs/verification/checkpoint.md) compare all 24 layers
against a separate offline reference. The lightweight two-block diagnostic
predicts token **5** from input **3** without a model download.

<p align="center">
  <img src="docs/media/demo.gif" width="880" alt="The synthetic CPU diagnostic takes token 3 and selects token 5 with the higher score.">
</p>

[Recorded CPU diagnostic](evidence/023/win11-x64-tiny/04/result.txt) using the tiny test model.

## Run the CPU model

Prepare the [five pinned files](tools/assets/README.md) and the text build
below. With the locked LLVM-MinGW tools, Ninja, CMake and Python on PATH,
run these commands in PowerShell from the repository root.

```powershell
cmake -S packaging/cpu -B build/cpu -G Ninja -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_RC_COMPILER=llvm-windres -DCMAKE_BUILD_TYPE=Release -DENGINE_CPU_TESTS=ON
cmake --build build/cpu
ctest --test-dir build/cpu -V
./build/cpu/inference.exe --model assets/weights/qwen2.5-0.5b --inspect
./build/cpu/inference.exe --model assets/weights/qwen2.5-0.5b --chat --max-output 16
```

The session admits one request at a time. It uses a default 1,536 MiB cap,
a 256 MiB tokenizer allowance and 32-token prefill chunks. Its memory plan
includes explicit allowances for private allocations. Keep the session
handle alive through calls and callbacks. Logical close is idempotent. Read
the report once generation returns. Only committed non-stop IDs enter the
report. Optional scores are the last raw row, before filtering.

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
