# Windows x64 text and checkpoint checks

The tokenizer runs in a C++ executable with a private Rust static library.
It uses Tokenizers 0.21.4 with `fancy-regex` and the Rust implementation of
`esaxx-rs`. Cargo defaults, the Oniguruma backend, C++ suffix-array code and
Hub access are disabled. The build reads [Cargo.lock](../../adapters/tokenizer/Cargo.lock)
in frozen mode. The installed executable accepts local data only.

## Developer setup

Run from the repository root in PowerShell 7 with Python 3.10+ on PATH,
curl, tar and pip for initial preparation. Use a child process so that the
toolchain environment stays local to the build.

```powershell
pwsh -NoProfile -File tools/build/text.ps1 -Provision
pwsh -NoProfile -File tools/build/text.ps1
```

Provisioning fetches the locked LLVM-MinGW toolchain, CMake, Ninja, Rust
1.90.0 for `x86_64-pc-windows-gnu` and the locked crates. The second command
works offline. Rust uses its bundled GNU build tools and LLVM's dlltool.
Rerun with a fresh build tree after changing toolchains.

The install directory defaults to `build/text-dist`. It contains the diagnostic,
a consumer built against installed public headers, the multilingual miniature
fixture, its native consumer, an import list and the resolved dependency
versions, license expressions and features in `rust-licenses.tsv`. The public
consumer checks the request and event contract. A linked session library and
a distributable package remain separate milestones.

[Windows integration](../../.github/workflows/text-offline.yml) checks the
installed executables for unexpected dependencies, architecture and development
paths. It mounts only the installed bin directory read-only in Windows Server
Core with networking disabled. The script checks for compilers on PATH before
running all three programs. The Windows runner and the clean Server Core
container are separate environments. Neither is an ARM64 report.

## Real tokenizer

Prepare the [pinned snapshot](../../tools/assets/README.md). Keep the five
downloaded files under the ignored `assets/weights/qwen2.5-0.5b` directory.

```powershell
pwsh -NoProfile -File tools/build/text.ps1 -RealText
```

The test copies at most the expected tokenizer length plus one byte and verifies
the digest before invoking the native binary. It compares original rendering,
normalized decoding and exact IDs for eight raw and eight single-user inputs.
The production prompt renderer accepts one complete user string, checks
reserved tokens before and after normalization, and checks every user ID.
It uses fixed text for the system message, role delimiters and assistant prefix.
Only the independent offline Python oracle evaluates the digest-pinned template.

## Request and output policy

Admission rejects malformed UTF-8, an empty raw prompt, a nonpositive output
limit and any request exceeding 4,096 positions including template tokens.
Output events with `ok` carry nonempty text. Every terminal event carries an
empty string. A first-token stop terminates without decoding or emitting text.

| Status | Meaning |
|---|---|
| stopped | A stop ID was selected |
| length_limit | The last allowed non-stop token was delivered |
| cancelled | The cancellation decision won before another terminal status |
| invalid_input | Format, encoding, control, token or position checks failed |
| unsupported_profile | The requested backend or execution mode is unavailable |
| corrupt_artifact | A pinned asset failed validation |
| out_of_memory | The memory budget or allocation failed |
| backend_failure | Execution failed or selected an invalid output ID |
| busy | Another request owns the session |
| output_failure | The sink refused delivery or threw |

Delivery is synchronous and single-owner. The sink can retain a copy of an
event. A failed sink closes delivery and makes the failure retrievable through
the return status. Further text or terminal attempts cannot replay a fragment.
Concurrency, cancellation races and queued delivery need the later runtime tests.

## Checkpoint source

With the pinned compiler, CMake and Ninja on PATH, run the Windows-only source
test below. It needs a temporary copy of the checkpoint for mutation checks.
The reader supports the exact pinned Safetensors header layout, enforces a
1 MiB header limit and consumes at most 1 MiB of payload per tile. Windows
CNG hashes the pinned file and each tile. Conversion must discard tentative
output if any tile fails before completion.

```powershell
cmake -S tests/model -B build/model -G Ninja -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_RC_COMPILER=llvm-windres -DCMAKE_BUILD_TYPE=Release
cmake --build build/model
ctest --test-dir build/model -V
```
