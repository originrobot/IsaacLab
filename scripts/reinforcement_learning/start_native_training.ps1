# Native-only bounded registered-task state PPO: original RSL, existing Release, no fallback or installation.
[CmdletBinding()]
param(
    [ValidateSet('Train', 'Play', 'Resume')][string]$Mode = 'Train',
    [ValidatePattern('^[A-Za-z0-9_][A-Za-z0-9_.-]*$')][string]$Task = 'Isaac-Lift-Franka',
    [ValidateSet(4)][int]$NumEnvs = 4,
    [ValidateRange(1, 12)][int]$Iterations = 2,
    [ValidateRange(1, 330)][int]$PlaySteps = 64,
    [ValidateRange(1, 384)][int]$MaxSteps = 384,
    [string]$Checkpoint,
    [string]$RunDirectory,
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
$nativeOsRc = $null
$forcedOwnedCleanup = $false
$workerIdentity = $null
$workerFinished = $null
$redirectorFinished = $null
$hardSeconds = 180
$cooperativeSeconds = 165
if ($Mode -eq 'Resume') { $hardSeconds = 300; $cooperativeSeconds = 270 }
$clock = [Diagnostics.Stopwatch]::StartNew()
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
    if ($Mode -in @('Play', 'Resume') -and -not $Checkpoint) { throw 'Play/Resume requires an explicit trusted local checkpoint' }
    if ($Mode -eq 'Train' -and $Checkpoint) { throw 'Use Resume explicitly for a checkpoint' }
    if ($Checkpoint) {
        $Checkpoint = [IO.Path]::GetFullPath($Checkpoint)
        if ([IO.Path]::GetPathRoot($Checkpoint).ToUpperInvariant() -ne 'C:\' -or
            [IO.Path]::GetExtension($Checkpoint) -ne '.pt' -or -not (Test-Path -LiteralPath $Checkpoint -PathType Leaf) -or $Checkpoint.Contains('"')) {
            throw 'Checkpoint must be an existing trusted C: .pt file'
        }
    }
    if ($RunDirectory) { $runDir = [IO.Path]::GetFullPath($RunDirectory) }
    else { $runDir = Join-Path $workspace ('tmp\native-state-training\' + (Get-Date -Format 'yyyyMMdd_HHmmss') + '_' + $launchToken.Substring(0,8)) }
    $allowedRoot = [IO.Path]::GetFullPath((Join-Path $workspace 'tmp')) + '\'
    if (-not $runDir.StartsWith($allowedRoot, [StringComparison]::OrdinalIgnoreCase) -or $runDir.Contains('"') -or (Test-Path -LiteralPath $runDir)) {
        throw 'RunDirectory must be a new unique directory under this Workspace\tmp'
    }
    New-Item -ItemType Directory -Path $runDir -Force | Out-Null
    $epoch = [datetime]::SpecifyKind([datetime]'1970-01-01', [DateTimeKind]::Utc)
    $deadline = (([datetime]::UtcNow - $epoch).TotalSeconds + $cooperativeSeconds).ToString('R', [Globalization.CultureInfo]::InvariantCulture)
    $arguments = @('-B', '-m', 'isaaclab_o3de.native.train_native', '--mode', $Mode, '--task', $Task, '--num-envs', "$NumEnvs", '--iterations', "$Iterations", '--play-steps', "$PlaySteps", '--max-steps', "$MaxSteps",
                   '--project-path', ('"' + $ProjectPath + '"'), '--asset-root', ('"' + $AssetRoot + '"'),
                   '--run-dir', ('"' + $runDir + '"'), '--deadline-unix', $deadline, '--launch-token', $launchToken)
    if ($Checkpoint) { $arguments += @('--checkpoint', ('"' + $Checkpoint + '"')) }
    if ($CheckOnly) { $arguments += '--check-only' }
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $process = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $lab -NoNewWindow -PassThru `
        -RedirectStandardOutput (Join-Path $runDir 'stdout.log') -RedirectStandardError (Join-Path $runDir 'stderr.log')
    $null = $process.Handle
    Write-Host "Native $Task venv launcher PID=$($process.Id); finite mode=$Mode iterations=$Iterations playSteps=$PlaySteps; logs=$runDir"
    $exitCode = 124
    while ($true) {
        if ($null -ne $workerProcess) {
            if ($workerProcess.WaitForExit(100)) {
                $nativeOsRc = $workerProcess.ExitCode
                $exitCode = $nativeOsRc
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
                $workerIdentity = @{ pid=$workerProcess.Id; startTimeUtc=$workerProcess.StartTime.ToUniversalTime().ToString('o'); packet=$packet }
                # The worker cannot import/start O3DE until its exact process handle is retained.
                $ack = @{ pid=$workerProcess.Id; token=$launchToken } | ConvertTo-Json -Compress
                $ackTemporary = Join-Path $runDir 'worker-ack.json.tmp'
                [IO.File]::WriteAllText($ackTemporary, $ack)
                Move-Item -LiteralPath $ackTemporary -Destination (Join-Path $runDir 'worker-ack.json')
                Write-Host "Native $Task actual owned Python PID=$($workerProcess.Id); supervisor hard=$hardSeconds cooperative=$cooperativeSeconds"
            } elseif ($process.WaitForExit(100)) {
                $exitCode = $process.ExitCode
                if ($exitCode -eq 0) { throw 'Python exited without the required actual-worker ownership handshake' }
                break
            }
        }
        if ($clock.Elapsed.TotalSeconds -ge $hardSeconds) {
            Write-Warning "Native RL hard $hardSeconds-second budget exhausted; stopping only retained owned Python processes."
            $exitCode = 124
            break
        }
    }
    if ($clock.Elapsed.TotalSeconds -ge $hardSeconds) { $exitCode = 124 }
    Write-Host "Native $Task exit=$exitCode; stdout/stderr and summary (when available): $runDir"
} catch {
    if ($null -ne $process) { $exitCode = 1 }
    [Console]::Error.WriteLine($_.Exception.Message)
} finally {
    if ($null -eq $workerProcess -and $null -ne $runDir -and (Test-Path -LiteralPath (Join-Path $runDir 'worker.json'))) {
        # Reject an unacknowledged worker rather than allowing it to start a host after a supervisor error.
        [IO.File]::WriteAllText((Join-Path $runDir 'worker-ack.json'), '{"pid":-1,"token":"rejected"}')
    }
    if ($null -ne $workerProcess -and $workerProcess.Id -ne $process.Id) {
        if (-not $workerProcess.HasExited) { $forcedOwnedCleanup = $true; $workerProcess.Kill(); $null = $workerProcess.WaitForExit(5000) }
        $workerFinished = $workerProcess.HasExited
        $workerProcess.Dispose()
    }
    if ($null -ne $process) {
        if (-not $process.HasExited) { $forcedOwnedCleanup = $true; $process.Kill(); $null = $process.WaitForExit(5000) }
        $redirectorFinished = $process.HasExited
        if ($null -ne $workerProcess -and $workerProcess.Id -eq $process.Id) { $workerFinished = $redirectorFinished }
        $process.Dispose()
    }
    if ($runDir -and (Test-Path -LiteralPath $runDir)) {
        $record = @{ mode=$Mode; task=$Task; max_steps=$MaxSteps; exit_code=$exitCode; actual_python_os_rc=$nativeOsRc; worker_identity=$workerIdentity;
                     forced_owned_cleanup=$forcedOwnedCleanup; elapsed_seconds=$clock.Elapsed.TotalSeconds;
                     cooperative_seconds=$cooperativeSeconds; hard_seconds=$hardSeconds; owned_processes_finished=($redirectorFinished -and ($null -eq $workerProcess -or $workerFinished)) }
        [IO.File]::WriteAllText((Join-Path $runDir 'supervisor.json'), ($record | ConvertTo-Json -Depth 6))
    }
}
exit $exitCode
