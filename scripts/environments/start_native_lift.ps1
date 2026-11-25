# Native-only, finite daily Lift launch. No installation, fallback or system configuration changes.
[CmdletBinding()]
param(
    [ValidateSet(4)][int]$NumEnvs = 4,
    [ValidateRange(1, 330)][int]$MaxSteps = 330,
    [string]$ProjectPath,
    [string]$AssetRoot,
    [switch]$CheckOnly
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$process = $null
$workerProcess = $null
$runDir = $null
$launchToken = [guid]::NewGuid().ToString('N')
$exitCode = 2
try {
    $lab = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
    $workspace = Split-Path -Parent $lab
    if (-not $ProjectPath) { $ProjectPath = Join-Path $workspace 'IsaacLabO3DEProject-ptc17' }
    if (-not $AssetRoot) { $AssetRoot = Join-Path $workspace 'asset_mirror\https\omniverse-content-production.s3-us-west-2.amazonaws.com\Assets\Isaac\6.2' }
    $python = Join-Path $lab '.venv\Scripts\python.exe'
    foreach ($path in @($lab, $ProjectPath, $AssetRoot, $python)) {
        if (-not [IO.Path]::IsPathRooted($path) -or [IO.Path]::GetPathRoot($path).ToUpperInvariant() -ne 'C:\') {
            throw "Only existing local C: paths are supported: $path"
        }
        if (-not (Test-Path -LiteralPath $path)) { throw "Missing existing path: $path (nothing will be installed)" }
        if ($path.Contains('"') -or $path.EndsWith('\')) { throw "Unsupported quote or trailing separator in path: $path" }
    }
    $runDir = Join-Path $workspace ('tmp\native-lift\' + (Get-Date -Format 'yyyyMMdd_HHmmss') + '_' + $launchToken.Substring(0,8))
    New-Item -ItemType Directory -Path $runDir -Force | Out-Null
    $epoch = [datetime]::SpecifyKind([datetime]'1970-01-01', [DateTimeKind]::Utc)
    $deadline = (([datetime]::UtcNow - $epoch).TotalSeconds + 165).ToString('R', [Globalization.CultureInfo]::InvariantCulture)
    $arguments = @('-B', '-m', 'isaaclab_o3de.native.launch_lift', '--num-envs', "$NumEnvs", '--max-steps', "$MaxSteps",
                   '--project-path', ('"' + $ProjectPath + '"'), '--asset-root', ('"' + $AssetRoot + '"'),
                   '--run-dir', ('"' + $runDir + '"'), '--deadline-unix', $deadline, '--launch-token', $launchToken)
    if ($CheckOnly) { $arguments += '--check-only' }
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $process = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $lab -NoNewWindow -PassThru `
        -RedirectStandardOutput (Join-Path $runDir 'stdout.log') -RedirectStandardError (Join-Path $runDir 'stderr.log')
    $null = $process.Handle
    Write-Host "Native Lift venv launcher PID=$($process.Id); finite steps=$MaxSteps; logs=$runDir"
    $exitCode = 124
    while ($true) {
        if ($null -ne $workerProcess) {
            if ($workerProcess.WaitForExit(100)) {
                $exitCode = $workerProcess.ExitCode
                if ($workerProcess.Id -ne $process.Id -and -not $process.WaitForExit(5000)) {
                    throw 'Owned venv redirector did not finish after actual Python exited'
                }
                break
            }
            if ($workerProcess.Id -ne $process.Id -and $process.HasExited) {
                throw 'Owned venv redirector exited while actual Python was still running'
            }
        } elseif ($CheckOnly) {
            if ($process.WaitForExit(100)) { $exitCode = $process.ExitCode; break }
        } else {
            $packetPath = Join-Path $runDir 'worker.json'
            if (Test-Path -LiteralPath $packetPath) {
                $packet = Get-Content -LiteralPath $packetPath -Raw | ConvertFrom-Json
                if ($packet.token -ne $launchToken -or ($packet.pid -ne $process.Id -and $packet.ppid -ne $process.Id)) {
                    throw 'Actual Python ownership packet does not match this launch'
                }
                if ($packet.pid -eq $process.Id) {
                    $workerProcess = $process
                } else {
                    $candidate = [Diagnostics.Process]::GetProcessById([int]$packet.pid)
                    try {
                        $null = $candidate.Handle
                        $metadata = Get-CimInstance -OperationTimeoutSec 3 -ClassName Win32_Process -Filter "ProcessId=$($candidate.Id)"
                        if ($null -eq $metadata -or $metadata.ParentProcessId -ne $process.Id -or $candidate.StartTime -lt $process.StartTime) {
                            throw 'Actual Python OS parent/creation identity does not match this owned venv launcher'
                        }
                        $workerProcess = $candidate
                    } finally {
                        if ($null -eq $workerProcess) { $candidate.Dispose() }
                    }
                }
                # The worker cannot import/start O3DE until its exact process handle is retained.
                $ack = @{ pid=$workerProcess.Id; token=$launchToken } | ConvertTo-Json -Compress
                $ackTemporary = Join-Path $runDir 'worker-ack.json.tmp'
                [IO.File]::WriteAllText($ackTemporary, $ack)
                Move-Item -LiteralPath $ackTemporary -Destination (Join-Path $runDir 'worker-ack.json')
                Write-Host "Native Lift actual owned Python PID=$($workerProcess.Id); supervisor bound=180s/cooperative=165s"
            } elseif ($process.WaitForExit(100)) {
                $exitCode = $process.ExitCode
                if ($exitCode -eq 0) { throw 'Python exited without the required actual-worker ownership handshake' }
                break
            }
        }
        if ($clock.Elapsed.TotalSeconds -ge 180) {
            Write-Warning 'Native Lift hard 180-second budget exhausted; stopping only retained owned Python processes.'
            $exitCode = 124
            break
        }
    }
    if ($clock.Elapsed.TotalSeconds -ge 180) { $exitCode = 124 }
    Write-Host "Native Lift exit=$exitCode; stdout/stderr and summary (when available): $runDir"
} catch {
    if ($null -ne $process) { $exitCode = 1 }
    [Console]::Error.WriteLine($_.Exception.Message)
} finally {
    if ($null -eq $workerProcess -and $null -ne $runDir -and (Test-Path -LiteralPath (Join-Path $runDir 'worker.json'))) {
        # Reject an unacknowledged worker rather than allowing it to start a host after a supervisor error.
        [IO.File]::WriteAllText((Join-Path $runDir 'worker-ack.json'), '{"pid":-1,"token":"rejected"}')
    }
    if ($null -ne $workerProcess -and $workerProcess.Id -ne $process.Id) {
        if (-not $workerProcess.HasExited) { $workerProcess.Kill(); $null = $workerProcess.WaitForExit(5000) }
        $workerProcess.Dispose()
    }
    if ($null -ne $process) {
        if (-not $process.HasExited) { $process.Kill(); $null = $process.WaitForExit(5000) }
        $process.Dispose()
    }
}
exit $exitCode
