# This script runs inside the isolated Windows Server Core test environment.
param([string]$Package = 'C:\Moved CPU', [string]$Model = 'C:\external model', [switch]$Local)
$ErrorActionPreference = 'Stop'
if (!$Local) {
    foreach ($tool in 'cl.exe','gcc.exe','clang.exe','clang++.exe','python.exe','python3.exe','rustc.exe','cargo.exe','cmake.exe','nvidia-smi.exe','nvcc.exe') {
        if (Get-Command $tool -ErrorAction SilentlyContinue) { throw "Unexpected development tool $tool" }
    }
    if (Test-Path -LiteralPath "$env:WINDIR\System32\nvcuda.dll") { throw 'Unexpected CUDA driver' }
    Write-Output 'PASS no compiler, Python, Rust or CUDA driver'
}
$exe = Join-Path $Package 'bin\inference.exe'
Write-Output "CPU SHA256 $((Get-FileHash -LiteralPath $exe).Hash)"
Write-Output "Host $([Environment]::OSVersion.Version) $env:PROCESSOR_ARCHITECTURE"

function Invoke-InstalledCpu([string]$Mode, [string]$ExpectedIds, [string]$ExpectedBytes) {
    $start = New-Object System.Diagnostics.ProcessStartInfo
    $start.FileName = $exe
    $start.Arguments = '--model "' + $Model + '" --' + $Mode + ' --ids --max-output 1'
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardInput = $true
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $process = [Diagnostics.Process]::Start($start)
    try {
        $diagnostics = $process.StandardError.ReadToEndAsync()
        $bytes = [Text.Encoding]::UTF8.GetBytes('Hello')
        $process.StandardInput.BaseStream.Write($bytes,0,$bytes.Length)
        $process.StandardInput.BaseStream.Close()
        $stream = $process.StandardOutput.BaseStream
        $first = $stream.ReadByte()
        $firstMs = $clock.ElapsedMilliseconds
        $peak = 0
        if (!$process.HasExited) {
            try { $peak = $process.PeakWorkingSet64 } catch [System.InvalidOperationException] {}
        }
        $data = New-Object IO.MemoryStream
        if ($first -ge 0) { $data.WriteByte($first) }
        $stream.CopyTo($data)
        $process.WaitForExit()
        $elapsed = $clock.ElapsedMilliseconds
        $diagnostic = $diagnostics.GetAwaiter().GetResult()
        Write-Output $diagnostic.Trim()
        $actual = [BitConverter]::ToString($data.ToArray())
        if ($process.ExitCode -ne 0 -or $actual -ne $ExpectedBytes -or
            $diagnostic -notmatch "(?m)^ids=$ExpectedIds\r?$" -or
            $diagnostic -notmatch '(?m)^status=length_limit\r?$') { throw "Invalid $Mode prediction $actual" }
        Write-Output "PASS offline $Mode bytes=$actual ids=$ExpectedIds first_ms=$firstMs total_ms=$elapsed peak_at_first=$peak"
    } finally {
        $process.Dispose()
    }
}

Invoke-InstalledCpu 'raw' '271' '0A-0A'
Invoke-InstalledCpu 'chat' '9707' '48-65-6C-6C-6F'
