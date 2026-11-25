# Bounded native state training (current Windows deployment)

Run from `C:\Users\cloud.jin\Workspace\IsaacLab` in PowerShell:

```powershell
.\scripts\reinforcement_learning\start_native_training.ps1 -Task Isaac-Lift-Franka -CheckOnly
.\scripts\reinforcement_learning\start_native_training.ps1 -Task Isaac-Lift-Franka
.\scripts\reinforcement_learning\start_native_training.ps1 -Task Isaac-Velocity-Flat-AnymalD
.\scripts\reinforcement_learning\start_native_training.ps1 -Task Isaac-Cartpole
```

The task argument is a formal Gym/Isaac Lab registered ID, not a list of task-specific viewer implementations. `Lift`, `AnymalDFlat` and the two historical native aliases remain accepted. `start_native_lift_training.ps1` forwards its parameters to this entry. The old `train_lift` Python module remains available for historical compatibility, not the generic implementation.

## Bounds and modes

- Default `-Mode Train -NumEnvs 4 -Iterations 2 -MaxSteps 384`. Only four environments are currently admitted. Original PPO rollout is preserved (Lift32 / flat ANYmal24 / Cartpole16); the total vector-step request must fit `MaxSteps` (1..384).
- Train/Play: cooperative165s, hard180s including worker startup. Resume: cooperative270s, hard300s. There is no infinite mode or automatic retry.
- `-Mode Play -Checkpoint 'C:\...\model_1.pt' -PlaySteps 64` loads a trusted explicit checkpoint and exits after the finite replay. `-PlaySteps`1..330, also bounded by `MaxSteps`.
- `-Mode Resume -Checkpoint 'C:\...\model_1.pt' -Iterations 2` loads the original RSL actor/critic/normalizer/optimizer/iteration state, then runs the additional iterations. This is **not** full simulator-state restoration. RSL stores the last iteration index, so a fresh two-iteration run saves `model_1.pt`; resumed indexing follows the original runner.
- Checkpoints are deserialized only from an explicit existing trusted local C: `.pt` file. Do not use an untrusted model. No automatic download, checkpoint selector, installation or conversion occurs.
- `-RunDirectory` must be a new directory below this Workspace's `tmp`. Default logs are below `tmp\native-state-training`. The final summary names the actual RSL checkpoint/log directory, pose arrays and source mapping proof. Nonzero exit means failure, including viewer loss or incomplete cleanup. Ctrl+C requests interruption; the existing supervisor cleans only retained owned worker handles.

## What is generic, and what is not

The resolver loads the **original registered env/PPO configuration** and its original Newton MJWarp preset. It replaces only the viewer through a deterministic native alias/external callback. Task observations, action space, rewards, physics implementation and PPO settings are not edited. O3DE is display-only: the policy receives the original state observations. Lift's geometric point cloud is retained; it is not a camera image.

Current capability domain: manager-based `ManagerBasedRLEnv`, installed/importable original RSL PPO, existing Newton MJWarp support, no camera/image-policy model. Direct/custom env entry points, camera tasks, other physics, unproven terrain and unsupported geometry fail closed. This does **not** promise all registered tasks work.

`-CheckOnly` imports configuration/dependencies and reads local USD/GLB/cache data but never imports/creates the native host or runs physics. It checks all configured MultiAsset alternatives without changing their selection. Procedural Mesh/Cube preview compares the original in-memory geometry with an already exported asset; it never exports or builds assets. The complete mapping remains explicitly **pending the actual provider/official clone plan**, which is checked before creating O3DE or training.

At runtime every published provider body and all its visible default/render geometry must bind. The mapper joins the official source prim (including authored Sdf identities and actual round-trip Pcp composition namespace maps/source-layer hashes) to existing kit-manifest records, verifies full triangle geometry or the exact Cube surface against the exported GLB, checks cached `.azmodel` files and records their hashes/local transforms. It never guesses a mesh by leaf name, rewrites environment numbers, inserts placeholders or silently omits a published body. Missing/ambiguous geometry or source provenance is an error, even if a visually similar asset exists. Shared static ground planes/lights/debug markers outside the published-body stream are explicitly not reproduced by this viewer mapping.

Resources are limited to this existing deployed C: project, asset mirror and existing v2 exports/cache. The pyd's historical `host_profile` directory name is not its build mode: the existing Release module and Release runtime are required. No external Game, old TCP7432/shared-memory bridge or legacy fallback is started. RemoteConsole is disabled immediately after native initialization, without changing system networking/firewall. Defaults for other backend users remain legacy unless they explicitly opt into native mode.

First use may wait for the existing Newton/Warp kernel cache; this entry never builds the pyd or assets, and the same hard deadline still applies. Short bounded training demonstrates plumbing/updates/save, not learning, convergence or full-episode/reset coverage. Rendered appearance requires separate owned-Atom image evidence; transform/model readiness alone is not a visual acceptance.
