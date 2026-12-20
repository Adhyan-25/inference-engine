# Requires a Windows Server 2022 Docker host with process isolation.
[CmdletBinding()]
param([string]$Install = 'build/text-dist')
$ErrorActionPreference = 'Stop'
$image = 'mcr.microsoft.com/windows/servercore:ltsc2022'
$bin = (Resolve-Path -LiteralPath "$Install/bin").Path
$files = @(Get-ChildItem -LiteralPath $bin -File)
if ($files.Count -ne 4 -or $files.Name -notcontains 'mini.json' -or
    $files.Name -notcontains 'engine-diagnostic.exe' -or $files.Name -notcontains 'api-consumer.exe' -or
    $files.Name -notcontains 'text-consumer.exe') { throw 'Unexpected installed probe payload' }
foreach ($file in $files) {
    Write-Output "$($file.Name) SHA256 $((Get-FileHash $file.FullName).Hash)"
}
docker image inspect $image --format '{{.Id}}' 2>$null
if ($LASTEXITCODE) {
    docker pull $image
    if ($LASTEXITCODE) { throw 'Cannot obtain the clean Windows base image' }
}
docker image inspect $image --format '{{.Id}} {{.OsVersion}} {{.Architecture}}'
$mount = "type=bind,source=$bin,target=C:\probe,readonly"
$command = 'ver & where.exe cmd.exe || exit /b 11 & where.exe cl.exe gcc.exe g++.exe clang.exe clang++.exe rustc.exe cargo.exe cmake.exe && exit /b 10 & echo No native build tools on PATH & api-consumer.exe && engine-diagnostic.exe && text-consumer.exe'
$id = docker create --isolation process --network none --mount $mount --workdir C:\probe $image cmd.exe /d /c $command
if ($LASTEXITCODE) { throw 'Unable to create the isolated test container' }
try {
    $mode = docker inspect --format '{{.HostConfig.NetworkMode}}' $id
    if ($LASTEXITCODE -or $mode -ne 'none') { throw 'Offline network check failed' }
    Write-Output "Container network: $mode"
    docker start --attach $id
    if ($LASTEXITCODE) { throw 'Offline execution failed' }
    $code = docker inspect --format '{{.State.ExitCode}}' $id
    if ($LASTEXITCODE -or $code -ne '0') { throw "Offline consumer exited $code" }
} finally {
    docker rm --force $id | Out-Null
}
