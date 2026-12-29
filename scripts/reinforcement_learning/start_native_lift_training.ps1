# Compatibility entry: Lift/Anymal aliases forward to the generic registered-task native supervisor.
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
& (Join-Path $PSScriptRoot 'start_native_training.ps1') @PSBoundParameters
exit $LASTEXITCODE
