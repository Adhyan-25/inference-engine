# Run in a fresh PowerShell process. -Provision is the only networked step.
[CmdletBinding()]
param(
    [string]$ToolRoot = (Join-Path $env:LOCALAPPDATA 'inference-engine\toolchains'),
    [string]$Install = 'build/text-dist',
    [switch]$Provision,
    [switch]$RealText
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $root
$lock = Get-Content -Raw dependencies.lock.json | ConvertFrom-Json
$rust = Get-Content -Raw packaging/text/lock.json | ConvertFrom-Json
$llvm = Join-Path $ToolRoot ([IO.Path]::GetFileNameWithoutExtension($lock.toolchain))
$tools = Join-Path $ToolRoot 'build-tools'
$env:CARGO_HOME = Join-Path $ToolRoot 'cargo'
$env:RUSTUP_HOME = Join-Path $ToolRoot 'rustup'
$env:RUSTUP_TOOLCHAIN = "$($rust.rust)-$($rust.host)"
$env:Path = "$env:CARGO_HOME\bin;$llvm\bin;$tools\cmake\data\bin;$tools\bin;$env:Path"
$env:CARGO_BUILD_JOBS = '4'
$env:CARGO_TARGET_DIR = Join-Path $root 'build/tokenizer/cargo'
$manifest = 'adapters/tokenizer/Cargo.toml'

function Get-VerifiedTool([string]$FileName, [string]$Url, [string]$Digest) {
    $path = Join-Path $ToolRoot $FileName
    if (!(Test-Path -LiteralPath $path)) {
        curl.exe -fsSL --retry 2 -o $path $Url
        if ($LASTEXITCODE) { throw "Download failed for $FileName" }
    }
    if ((Get-FileHash -LiteralPath $path).Hash -ne $Digest) { throw "Digest mismatch for $FileName" }
}

if ($Provision) {
    New-Item -ItemType Directory -Force -Path $ToolRoot | Out-Null
    Get-VerifiedTool $lock.toolchain $lock.url $lock.sha256
    if (!(Test-Path "$llvm/bin/clang++.exe")) {
        tar.exe -xf (Join-Path $ToolRoot $lock.toolchain) -C $ToolRoot
        if ($LASTEXITCODE) { throw 'LLVM extraction failed' }
    }
    if (!(Test-Path "$tools/cmake/data/bin/cmake.exe")) {
        python -m pip install --target $tools "cmake==$($lock.cmake)" "ninja==$($lock.ninja_pypi)"
        if ($LASTEXITCODE) { throw 'CMake/Ninja provisioning failed' }
    }
    Get-VerifiedTool 'rustup-init.exe' $rust.rustup $rust.sha256
    if (!(Test-Path "$env:RUSTUP_HOME/toolchains/$env:RUSTUP_TOOLCHAIN/bin/rustc.exe")) {
        & "$ToolRoot/rustup-init.exe" -y --no-modify-path --profile minimal --default-host $rust.host --default-toolchain $rust.rust
        if ($LASTEXITCODE) { throw 'Rust provisioning failed' }
    }
    cargo fetch --manifest-path $manifest --locked --target $rust.host
    if ($LASTEXITCODE) { throw 'Locked dependency preparation failed' }
}

$env:RUSTUP_AUTO_INSTALL = '0'
$env:CARGO_NET_OFFLINE = 'true'
$env:Path = "$(rustc --print sysroot)\lib\rustlib\$($rust.host)\bin\self-contained;$env:Path"
$env:CARGO_ENCODED_RUSTFLAGS = @(
    '-C', 'link-self-contained=yes', '-C', 'dlltool=llvm-dlltool.exe', '-C', 'target-cpu=x86-64',
    "--remap-path-prefix=$env:CARGO_HOME=/cargo", "--remap-path-prefix=$root=/source"
) -join [char]31
$env:CC_x86_64_pc_windows_gnu = "$llvm\bin\clang.exe"
$env:CXX_x86_64_pc_windows_gnu = "$llvm\bin\clang++.exe"
$info = rustc -vV
if ($info -notcontains "host: $($rust.host)" -or $info -notcontains "release: $($rust.rust)") {
    throw 'Rust toolchain mismatch'
}
$info
$meta = cargo metadata --manifest-path $manifest --format-version 1 --filter-platform $rust.host --frozen | ConvertFrom-Json
if ($LASTEXITCODE) { throw 'Metadata check failed' }
$features = @{}
foreach ($node in $meta.resolve.nodes) { $features[$node.id] = ($node.features -join ',') }
$inventory = foreach ($package in $meta.packages | Sort-Object name,version) {
    if (!$package.source) { continue }
    $enabled = $features[$package.id]
    if (!$package.license -or $package.name -in 'onig','onig_sys','hf-hub' -or
        ($package.name -eq 'esaxx-rs' -and $enabled) -or
        ($package.name -eq 'tokenizers' -and $enabled -ne 'fancy-regex')) {
        throw "Check dependencies of $($package.name)"
    }
    "$($package.name)`t$($package.version)`t$($package.license)`t$enabled"
}

cmake -S packaging/text -B build/tokenizer -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_RC_COMPILER=llvm-windres "-DENGINE_REAL_TEXT=$($RealText.IsPresent)"
if ($LASTEXITCODE) { throw 'Text configuration failed' }
cmake --build build/tokenizer --parallel 3
if ($LASTEXITCODE) { throw 'Text build failed' }
cargo test --release --frozen --manifest-path $manifest
if ($LASTEXITCODE) { throw 'Bridge panic control failed' }
ctest --test-dir build/tokenizer --output-on-failure
if ($LASTEXITCODE) { throw 'Text tests failed' }
cmake --install build/tokenizer --prefix $Install
if ($LASTEXITCODE) { throw 'Text install failed' }
$prefix = (Resolve-Path -LiteralPath $Install).Path
cmake -S tests/build/api -B build/api-check -G Ninja --fresh "-DENGINE_PREFIX=$prefix" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_RC_COMPILER=llvm-windres
if ($LASTEXITCODE) { throw 'API configuration failed' }
cmake --build build/api-check
if ($LASTEXITCODE) { throw 'API consumer build failed' }
cmake --install build/api-check --prefix $prefix
if ($LASTEXITCODE) { throw 'API consumer install failed' }
$inventory | Set-Content -Encoding utf8 "$Install/rust-licenses.tsv"
$imports = llvm-readobj --coff-imports "$Install/bin/text-consumer.exe" | Select-String '^(Format:|Arch:|  Name:)'
if ($LASTEXITCODE -or !($imports -match 'Arch: x86_64')) { throw 'Invalid text binary' }
$imports.Line | Set-Content -Encoding utf8 "$Install/imports.txt"
$imports.Line
Push-Location "$Install/bin"
try {
    ./api-consumer.exe
    if ($LASTEXITCODE) { throw 'Installed API consumer failed' }
    ./engine-diagnostic.exe
    if ($LASTEXITCODE) { throw 'Installed CPU diagnostic failed' }
    ./text-consumer.exe
    if ($LASTEXITCODE) { throw 'Installed text consumer failed' }
    Get-FileHash text-consumer.exe,mini.json | Format-Table Hash,Path -AutoSize
} finally { Pop-Location }
