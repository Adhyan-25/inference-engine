# Prepare public model inputs on the runner, then launch a disconnected container.
[CmdletBinding()]
param([string]$Archive = 'build/cpu-package.zip')
$ErrorActionPreference = 'Stop'
$package = Join-Path $env:RUNNER_TEMP "relocated cpu $([guid]::NewGuid())"
Expand-Archive -LiteralPath $Archive -DestinationPath $package
$inputDir = (New-Item -ItemType Directory -Path (Join-Path $env:RUNNER_TEMP "model $([guid]::NewGuid())")).FullName
$manifest = Get-Content -LiteralPath 'assets/manifests/qwen2.5-0.5b.json' -Raw | ConvertFrom-Json
foreach ($property in $manifest.files.PSObject.Properties) {
    $file = Join-Path $inputDir $property.Name
    $uri = "https://huggingface.co/$($manifest.repository)/resolve/$($manifest.revision)/$($property.Name)"
    curl.exe --fail --silent --show-error --location --retry 3 --max-time 420 -o $file $uri
    if ($LASTEXITCODE -or (Get-FileHash -LiteralPath $file).Hash -ne $property.Value.sha256) {
        throw "Snapshot verification failed for $($property.Name)"
    }
    Write-Output "PASS $($property.Name) SHA256 $($property.Value.sha256)"
}
$checks = (Resolve-Path -LiteralPath 'tests/install/offline').Path
$image = 'mcr.microsoft.com/windows/servercore:ltsc2022'
docker image inspect $image --format '{{.Id}} {{.OsVersion}} {{.Architecture}}' 2>$null
if ($LASTEXITCODE) {
    docker pull $image
    if ($LASTEXITCODE) { throw 'Cannot obtain Server Core' }
}
$id = docker create --isolation process --network none --mount "type=bind,source=$package,target=C:\Moved CPU,readonly" --mount "type=bind,source=$inputDir,target=C:\external model,readonly" --mount "type=bind,source=$checks,target=C:\checks,readonly" $image powershell.exe -NoProfile -File C:\checks\check.ps1
if ($LASTEXITCODE) { throw 'Container creation failed' }
try {
    $mode = docker inspect --format '{{.HostConfig.NetworkMode}}' $id
    if ($LASTEXITCODE -or $mode -ne 'none') { throw 'Unexpected container network' }
    Write-Output "Container network: $mode"
    docker start --attach $id
    if ($LASTEXITCODE) { throw 'Offline process failed' }
    $code = docker inspect --format '{{.State.ExitCode}}' $id
    if ($LASTEXITCODE -or $code -ne '0') { throw "Offline control exited $code" }
} finally {
    docker rm --force $id | Out-Null
}
