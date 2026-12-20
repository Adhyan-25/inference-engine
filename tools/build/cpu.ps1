# Run in its own PowerShell 7 process. Only -Provision fetches build inputs.
[CmdletBinding()]
param(
    [string]$ToolRoot = (Join-Path $env:LOCALAPPDATA 'inference-engine\toolchains'),
    [switch]$Provision,
    [string]$Destination = 'build/cpu-package'
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $root
if (Test-Path -LiteralPath $Destination) { throw 'Use a new, empty destination path' }
& ./tools/build/text.ps1 -ToolRoot $ToolRoot -Provision:$Provision
if ($LASTEXITCODE) { throw 'Text build failed' }
$lock = Get-Content -Raw dependencies.lock.json | ConvertFrom-Json
$llvm = Join-Path $ToolRoot ([IO.Path]::GetFileNameWithoutExtension($lock.toolchain))
$tools = Join-Path $ToolRoot 'build-tools'
$env:Path = "$llvm\bin;$tools\cmake\data\bin;$tools\bin;$env:Path"
cmake -S packaging/cpu -B build/cpu-package-build -G Ninja -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_RC_COMPILER=llvm-windres -DCMAKE_BUILD_TYPE=Release -DENGINE_CPU_TESTS=OFF
if ($LASTEXITCODE) { throw 'CPU configuration failed' }
cmake --build build/cpu-package-build --parallel 3
if ($LASTEXITCODE) { throw 'CPU build failed' }
$dir = (New-Item -ItemType Directory -Path $Destination).FullName
$bin = (New-Item -ItemType Directory -Path "$dir/bin").FullName
$notices = (New-Item -ItemType Directory -Path "$dir/notices").FullName
Copy-Item -LiteralPath 'build/cpu-package-build/inference.exe' -Destination $bin
Copy-Item -LiteralPath 'apps/cli/README.md' -Destination "$dir/CLI.md"
Copy-Item -LiteralPath 'packaging/cpu/MODEL.md' -Destination "$dir/MODEL.md"
Copy-Item -LiteralPath 'assets/manifests/qwen2.5-0.5b.json' -Destination "$dir/model-manifest.json"
Copy-Item -LiteralPath 'packaging/cpu/NOTICE.md' -Destination $dir
Copy-Item -LiteralPath "$llvm/LICENSE.TXT" -Destination "$notices/LLVM-MinGW.txt"
Copy-Item -LiteralPath 'build/text-dist/rust-licenses.tsv' -Destination $notices
$rustDocs = Join-Path (rustc --print sysroot) 'share/doc/rust'
New-Item -ItemType Directory -Path "$notices/rust" | Out-Null
Copy-Item -LiteralPath "$rustDocs/licenses" -Destination "$notices/rust" -Recurse
Copy-Item -LiteralPath "$rustDocs/COPYRIGHT-library.html" -Destination "$notices/rust"
$meta = cargo metadata --manifest-path adapters/tokenizer/Cargo.toml --format-version 1 --filter-platform x86_64-pc-windows-gnu --frozen | ConvertFrom-Json
if ($LASTEXITCODE) { throw 'Cannot inventory locked crates' }
foreach ($crate in $meta.packages) {
    if (!$crate.source) { continue }
    $folder = Split-Path -Parent $crate.manifest_path
    $licenses = @(Get-ChildItem -LiteralPath $folder -File | Where-Object { $_.Name -match '^(LICEN[SC]E|COPYING|NOTICE|UNLICENSE|COPYRIGHT)' })
    $dest = (New-Item -ItemType Directory -Path "$notices/$($crate.name)-$($crate.version)").FullName
    if (!$licenses.Count) {
        Copy-Item -LiteralPath $crate.manifest_path -Destination $dest
        Write-Output "No standalone license in registry crate $($crate.name) $($crate.version) ($($crate.license))"
    }
    foreach ($item in $licenses) { Copy-Item -LiteralPath $item.FullName -Destination $dest }
}
python -I -B tests/install/inspect_cpu.py "$dir"
if ($LASTEXITCODE) { throw 'Package dependency or layout check failed' }
Get-FileHash -LiteralPath "$bin/inference.exe" | ForEach-Object { "CPU SHA256 $($_.Hash)" }
$archive = "$dir.zip"
if (Test-Path -LiteralPath $archive) { throw "Archive already exists at $archive" }
Compress-Archive -LiteralPath (Get-ChildItem -LiteralPath $dir).FullName -DestinationPath $archive
Get-FileHash -LiteralPath $archive | ForEach-Object { "Package SHA256 $($_.Hash)" }
