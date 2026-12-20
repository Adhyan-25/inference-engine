# Use the pinned tools in a process-local environment. Never edit the user's PATH.
[CmdletBinding()]
param(
    [string]$ToolRoot = (Join-Path $env:LOCALAPPDATA 'inference-engine\toolchains'),
    [switch]$Provision
)
$ErrorActionPreference = 'Stop'
$previousPath = $env:Path
Push-Location (Join-Path $PSScriptRoot '..\..')
try {
    $lock = Get-Content -Raw -LiteralPath dependencies.lock.json | ConvertFrom-Json
    $llvm = Join-Path $ToolRoot ([IO.Path]::GetFileNameWithoutExtension($lock.toolchain))
    $buildTools = Join-Path $ToolRoot 'build-tools'
    if ($Provision) {
        New-Item -ItemType Directory -Path $ToolRoot -Force | Out-Null
        $archive = Join-Path $ToolRoot $lock.toolchain
        if (!(Test-Path -LiteralPath $archive)) {
            curl.exe -fsSL --retry 2 -o $archive $lock.url
            if ($LASTEXITCODE) { throw 'LLVM-MinGW download failed' }
        }
        if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $lock.sha256) {
            throw "Unexpected SHA-256 digest for $archive"
        }
        tar.exe -xf $archive -C $ToolRoot
        if ($LASTEXITCODE) { throw 'LLVM-MinGW extraction failed' }
        uv pip install --target $buildTools --python 3.13 "cmake==$($lock.cmake)" "ninja==$($lock.ninja_pypi)"
        if ($LASTEXITCODE) { throw 'CMake and Ninja installation failed' }
    }
    $env:Path = "$llvm\bin;$buildTools\cmake\data\bin;$buildTools\bin;$previousPath"
    cmake --preset windows-llvm
    if ($LASTEXITCODE) { throw 'Configuration failed' }
    cmake --build --preset windows-llvm --parallel 4
    if ($LASTEXITCODE) { throw 'Build failed' }
    ctest --preset windows-llvm
    if ($LASTEXITCODE) { throw 'Tests failed' }
} finally {
    $env:Path = $previousPath
    Pop-Location
}
