# Native Lift daily launcher (Windows)

## Verification status (2026-11-25, Asia/Shanghai)

**Validated once through the actual user entrypoint.** Under t442u's fresh one-run authorization, the unchanged socketpair-fixed runtime completed **4 environments x 330 agent steps**, with **52 ready/applied native objects**, final native frame329, and finite changed native world poses. Actual Python/native PID62952 (venv redirector14780, PS66404); held actual-worker OS rc0, PS rc0, host closed, owned processes exited without force, pre/post7432/4600 listener snapshots empty. Total supervised launch including startup/exit was132.922 seconds, 14:39:13-14:41:27 Shanghai time, within165/180-second limits. This is a functional launch check, not a performance result; no image was captured, so no visual pass or GPU completion is claimed. The prior13:35 failed attempt remains preserved separately, not overwritten.

Observed engine images match the frozen Release hashes. Eight DLLs were selected from the historical host_profile directory as byte-identical copies of the matching Release DLLs (not the same file IDs); the directory name alone is not their build-configuration evidence. No loader or binary change was needed.

From PowerShell, one command:

```powershell
& 'C:\Users\cloud.jin\Workspace\IsaacLab\scripts\environments\start_native_lift.ps1'
```

This is the new **in-process O3DE native** path. It does not launch or control an external Game, use the old TCP 7432/shared-memory bridge, or fall back to legacy. Do not start a Game first. The ordinary `--viz o3de` CLI still defaults to legacy for compatibility and is not this entrypoint.

## Supported load and limits

- Only the existing Windows deployment, **Isaac-Lift-Franka, 4 environments**, random actions, Newton MJWarp, `cuda:0`, Torch seed 42. This is not training or a general task launcher.
- Default `-NumEnvs 4 -MaxSteps 330`. Only 4 environments are currently accepted; `-MaxSteps` accepts 1 through 330, never unbounded. No repeat/retry is performed.
- Cooperative deadline 165 seconds includes startup/imports; the PowerShell watchdog stops only its retained actual Python worker and venv redirector at 180 seconds if necessary. The worker waits for a validated PID/OS-parent/creation-time acknowledgement before importing/starting O3DE; the watchdog is not attached merely to the venv redirector. It never kills other applications or an existing Game.
- Ctrl+C interrupts the launch; cleanup runs where possible, with the owned-process watchdog/finally as the backstop. A hard kill cannot guarantee graceful engine resource cleanup.
- Startup may wait for existing Lift reset-buffer prefill (4096 reset states were logged in this check) and cold Warp/Newton kernel JIT. These are initialization, separate from the330 requested agent steps. Environment seed remains the task default (the log warns it is unset); Torch seed42 is not a bitwise-determinism guarantee.
- Cold Warp/Newton kernels may JIT compile. No cache deletion, dependency installation, asset download/export, O3DE rebuild, new executable or firewall change is performed.

## Paths and output

The script finds the existing `.venv\Scripts\python.exe` from its checkout. Defaults are sibling `IsaacLabO3DEProject-ptc17` and `asset_mirror\https\omniverse-content-production.s3-us-west-2.amazonaws.com\Assets\Isaac\6.2`. Optional `-ProjectPath`/`-AssetRoot` must resolve to existing local C: paths. The current loader is deployed for the existing project path only; another project is rejected rather than silently loading mismatched binaries.

The existing module is `build\windows\bin\host_profile\isaaclab_o3de_native.pyd`; despite that historical folder name, the matching runtime is **bin\release**. Missing binaries or required cached visual products fail closed; nothing is built or exported. The explicit mapping `mappings_v2.7\lift_franka.json` is resolved by the product `clone_source_visuals` helper against the official clone plan, keeping published destination identities and the most-specific unique authored source.

Logs and a small startup/exit `summary.json` go under `Workspace\tmp\native-lift\<unique run>`. The summary records actual PID/module, requested/completed steps, final native frame/count, and two boundary pose reads; there is no per-frame diagnostic recorder, benchmark or screenshot code. Host RemoteConsole is disabled/verified via its existing native API immediately after owned host creation, before mapping/ticks. This is not a system firewall change or a full-lifetime OS network trace. The process-local Python audit policy rejects ordinary network connections/downloads, legacy transport imports, and explicit non-C: filesystem paths. Only the exact stdlib socketpair connector/listener/code/loopback endpoint used by Windows asyncio is allowed, never service ports 7432/4600.

File-only check (no native module import or host):

```powershell
& 'C:\Users\cloud.jin\Workspace\IsaacLab\scripts\environments\start_native_lift.ps1' -CheckOnly
```

Shorter finite run: add `-MaxSteps 120`. If local PowerShell policy disallows this file, the script does not change that policy; have the policy reviewed rather than changing system settings automatically.

Exit codes: 0 = requested finite run completed (or file-only check passed); 2 = Python input/preflight or script path/start error; 1 = runtime/cleanup/PowerShell runtime failure (PowerShell parameter binding also returns 1); 124 = budget expired; 130 = Python interruption. PowerShell/console termination can have its own nonzero host exit status. The previous engine shutdown resource-assertion limitation remains open; a window disappearing alone is not proof of graceful resource release or GPU completion.


## Bounded state PPO candidate (T-9)

`..\..\..\scripts\reinforcement_learning\start_native_lift_training.ps1` uses the original
RSL-RL train/play backends, the original Lift PPO/state task and Newton MJWarp. The native
viewer is display-only; the 64 geometry/pose points are state observations, not camera pixels.
Only this existing 4env Lift mapping is supported. No camera/video/F01, external Game, transport
fallback, installs or native rebuilds. The existing random daily entry remains unchanged.

```powershell
& 'C:\Users\cloud.jin\Workspace\IsaacLab\scripts\reinforcement_learning\start_native_lift_training.ps1'
# Explicit local trusted checkpoint required for Play or Resume:
# & $script -Mode Play -Checkpoint $checkpoint -PlaySteps 64
# & $script -Mode Resume -Checkpoint $checkpoint -Iterations 12
```

Default Train: 4env, 2 PPO iterations =64 vector steps, seed42, cuda:0, local TensorBoard.
Train/Play 165s cooperative /180s hard; Resume 270/300. Iterations1..12, play steps1..330;
never unlimited. Logs and independently preserved boundary arrays/states are under
Workspace\tmp\native-lift-training. Successful training writes its normal checkpoint under
IsaacLab\logs\rsl_rl\lift_franka. Missing assets/dependencies or viewer removal fail closed.
Normal completion closes the owned host and returns0; timeout124, interruption130, other
errors nonzero. Ctrl+C interrupts and cleans only owned children; hard termination is not
graceful resource-release evidence. The task registration/legacy defaults are not overwritten.

The optional `on_rsl_runner_event` wrapper callback only observes constructed/loaded/final
runner states; no runner/algorithm replacement. Exact normalizer, optimizer and iteration
loading is checked; inference uses --train_env_cfg to avoid play-mode task changes. The
existing play backend still exports JIT/ONNX. The checkpoint is not a complete physics/RNG/
reset-bank/ADR snapshot. RSL5.5.1 saves the last iteration index: train2 saves iter1, loading
iter1 and executing12 more loops saves iter12, not iter13. No convergence is claimed.

Status: A/B/C each passed exactly once on 2026-11-25 (Asia/Shanghai):
A train2/64 steps; B load/play64; C resume12/384. Held actual Python OS rc0 each,
normal host close, no forced cleanup. Actor/critic weights changed, optimizer steps
40 -> loaded40 ->280, actor normalizer count256 ->loaded256 ->1792. C observed
3 timeouts and6 episode resets with the original360-step limit unchanged. No image
was captured, so visual appearance is NOT accepted. This is an engineering smoke,
not evidence that the policy has converged. Detailed immutable evidence is at
Workspace\tmp\t9-native-state-training-20261125-1533 (A/B/C results, original
state tensors, source/actual pose arrays and hashes). The native runtime files used
by these runs are unchanged; only this documentation was updated afterward.
