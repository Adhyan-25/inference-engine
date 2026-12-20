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
    $bytes = [Text.Encoding]::UTF8.GetBytes('Hello')
    if ($Local) {
        $start.FileName = $exe
        $start.Arguments = '--model "' + $Model + '" --' + $Mode + ' --ids --max-output 1'
        $start.RedirectStandardInput = $true
    } else {
        # .NET Framework can write the console code page's preamble before
        # the first byte passed to StandardInput.BaseStream. Redirect a fixed
        # binary file instead. Both command lines are literal test fixtures.
        [IO.File]::WriteAllBytes('C:\hello.bin',$bytes)
        $hex = [BitConverter]::ToString([IO.File]::ReadAllBytes('C:\hello.bin'))
        if ($hex -ne '48-65-6C-6C-6F') { throw 'Invalid fixture bytes' }
        Write-Output "Input bytes=$hex"
        $start.FileName = 'C:\Windows\System32\cmd.exe'
        if ($Mode -eq 'raw') {
            $start.Arguments = '/d /s /c ""C:\Moved CPU\bin\inference.exe" --model "C:\external model" --raw --ids --max-output 1 < C:\hello.bin"'
        } else {
            $start.Arguments = '/d /s /c ""C:\Moved CPU\bin\inference.exe" --model "C:\external model" --chat --ids --max-output 1 < C:\hello.bin"'
        }
    }
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $process = [Diagnostics.Process]::Start($start)
    try {
        $diagnostics = $process.StandardError.ReadToEndAsync()
        if ($Local) {
            $process.StandardInput.BaseStream.Write($bytes,0,$bytes.Length)
            $process.StandardInput.BaseStream.Close()
        }
        $stream = $process.StandardOutput.BaseStream
        $first = $stream.ReadByte()
        $firstMs = $clock.ElapsedMilliseconds
        $peak = 0
        if ($Local -and !$process.HasExited) {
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
