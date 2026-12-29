#Requires -Version 5.1
<#
.SYNOPSIS
    Print a connect-only O3DE viewer command for this MyIsaacLab checkout.

.DESCRIPTION
    This entry is print-only. It never starts a process: no GameLauncher, no
    training, no APB, and no isaaclab invocation. -NoRun is accepted so callers
    can require the flag explicitly; it does not change the behavior.

    The O3DE viewport must already be listening (default 127.0.0.1:7432).
    Reuse the existing native project and mappings; pass the project with
    -O3DEProjectPath or ISAACLAB_O3DE_PROJECT_PATH. This script does not
    dot-source o3de_fork/_local/scripts/env.ps1 and does not change $ILAB.

.PARAMETER Task
    Isaac Lab task name (required to complete the printed command). This
    script does not assume a default task; list available names after the
    target venv is installed with: python -m isaaclab list_envs

.PARAMETER Action
    CLI subcommand to print. Verified in source/isaaclab/isaaclab/cli/__init__.py:
    random_agent (default), zero_agent, play, or train. Printed only.

.PARAMETER O3DEProjectPath
    O3DE project folder. Falls back to ISAACLAB_O3DE_PROJECT_PATH.

.PARAMETER Mapping
    Mapping resource: auto (default), a file name, or a full path. Passed as
    O3DE_MAPPING_RESOURCE. Not limited to a fixed set of tasks.

.PARAMETER NumEnvs
    Parallel environment count to print. Default 16.

.PARAMETER NoRun
    Accepted for compatibility. This entry never starts anything.
#>
[CmdletBinding()]
param(
    [string] $Task,
    [ValidateSet('random_agent', 'zero_agent', 'play', 'train')]
    [string] $Action = 'random_agent',
    [string] $O3DEProjectPath,
    [string] $Mapping = 'auto',
    [int] $NumEnvs = 16,
    [switch] $NoRun
)

$ErrorActionPreference = 'Stop'
$RepoRoot = Split-Path -Parent $PSScriptRoot
if (-not $O3DEProjectPath) { $O3DEProjectPath = $env:ISAACLAB_O3DE_PROJECT_PATH }
if ($O3DEProjectPath) { $O3DEProjectPath = $O3DEProjectPath.Trim() }

# Direct interpreter after the authorized target venv is installed.
# Do not print `uv run`: it may trigger another uv sync.
$VenvPython = Join-Path $RepoRoot '.venv\Scripts\python.exe'
$IsaaclabExe = Join-Path $RepoRoot '.venv\Scripts\isaaclab.exe'

Write-Output "This script is print-only: it never starts GameLauncher, training, APB, or isaaclab."
Write-Output "NoRun: $NoRun (accepted; no start side effects either way)."
Write-Output "Repo: $RepoRoot"
Write-Output "Visualizer: o3de (connect-only, not a camera renderer)"
if ($O3DEProjectPath) {
    Write-Output "ISAACLAB_O3DE_PROJECT_PATH=$O3DEProjectPath"
} else {
    Write-Output "ISAACLAB_O3DE_PROJECT_PATH is unset; pass -O3DEProjectPath or set the env var."
}
Write-Output "O3DE_MAPPING_RESOURCE=$Mapping"

$taskToken = if ($Task) { $Task } else { '<TASK>' }
$cmd = "& '$VenvPython' -m isaaclab $Action --task $taskToken"
if ($NumEnvs -gt 0) { $cmd += " --num_envs $NumEnvs" }
$cmd += " --viz o3de"

Write-Output ""
Write-Output "Environment for the printed command:"
Write-Output "  `$env:ISAACLAB_O3DE_PROJECT_PATH = '<O3DE project dir>'"
Write-Output "  `$env:O3DE_MAPPING_RESOURCE = '$Mapping'"
Write-Output "Start the existing GameLauncher yourself first (listen on 127.0.0.1:7432)."
Write-Output "Suggested exe: <project>\build\windows\bin\profile\IsaacLabO3DEProject.GameLauncher.exe"
Write-Output "Required regset (do not skip):"
Write-Output "  --regset=/Amazon/AzCore/Streamer/UseAllHardware=true"
Write-Output "  --regset=/Amazon/AzCore/Bootstrap/wait_for_connect=0"
Write-Output ""
Write-Output "Printed command (not executed). Use the target venv interpreter directly;"
Write-Output "do not use 'uv run' (it may sync again)."
Write-Output "CLI source of truth: isaaclab.cli:cli (random_agent / zero_agent / play / train;"
Write-Output "--task and --num_envs on the RL entrypoints; --viz via add_launcher_args,"
Write-Output "validated by sim_launcher.validate_launch; 'o3de' is a registered type)."
Write-Output "This script does not assume a task name is installed; after the venv exists:"
Write-Output "  & '$VenvPython' -m isaaclab list_envs"
Write-Output "Direct command once the target venv is installed:"
Write-Output "  $cmd"
if (Test-Path $IsaaclabExe) {
    $exeCmd = "& '$IsaaclabExe' $Action --task $taskToken"
    if ($NumEnvs -gt 0) { $exeCmd += " --num_envs $NumEnvs" }
    $exeCmd += " --viz o3de"
    Write-Output "Equivalent console script (same venv, after install):"
    Write-Output "  $exeCmd"
}
if (-not $Task) { Write-Output "Supply -Task to fill the task name. No default task is assumed." }
exit 0
