# O3DE Viewer for Isaac Lab

The compatibility default is the legacy, visualization-only, out-of-process viewer: it mirrors simulation state into an already-running O3DE viewport over the protocol-3 bridge. It is **not a camera renderer** and does not provide local frame capture (unlike Kit / Newton RTX). It does not change physics or materials.

## 中文说明

O3DE viewer 只做可视化镜像，不是 camera renderer，也不替代 Kit / Newton RTX 的画面采集。接入后用 `--viz o3de` 启用。O3DE 工程必须先自行处于连接模式监听（默认 `127.0.0.1:7432`）；本包不会拉起 GameLauncher。

建议复用现有原生项目与 mapping（例如已有 PTC17 工程的 `IsaacLabO3DEProject.GameLauncher.exe` 与 `mappings_v2.7`），路径通过环境变量或参数传入，不要改旧的 `o3de_fork/_local/scripts/env.ps1` 里的 `$ILAB`，也不要写 `a drive-root O3DE install path` 硬引用。

配置方式：

- `ISAACLAB_O3DE_PROJECT_PATH`：O3DE 项目目录
- `O3DE_MAPPING_RESOURCE`：`auto`、mapping 文件名或完整路径（不把某几个任务写死为唯一支持集）
- `O3DE_CAMERA_FOLLOW`、`ISAACLAB_O3DE_PROJECT_CHECK`

推荐的 Viewer 配置（`max_visible_envs` 等共享字段在 `VisualizerCfg` 上）：

```python
from isaaclab.visualizers import VisualizerCfg
from isaaclab_o3de.visualizers import O3DEBackendCfg

VisualizerCfg(
    backend=O3DEBackendCfg(),
    max_visible_envs=16,
    randomly_sample_visible_envs=False,
)
```

目标 `.venv` 安装完成后，用该解释器直接调用 CLI（不要用 `uv run`，以免再次 sync）。子命令与开关已对照 `isaaclab.cli:cli`：`--viz` 由 `add_launcher_args` 注册，经 `validate_launch` 校验；不要假定某个 `--task` 一定还在，先 `list_envs`：

```text
.venv\Scripts\python.exe -m isaaclab list_envs
.venv\Scripts\python.exe -m isaaclab random_agent --task <TASK> --num_envs 16 --viz o3de
```

若 console script 已生成，也可用 `.venv\Scripts\isaaclab.exe` 加上同样的参数。更完整的可打印命令见仓库根目录 `scripts/o3de_viewer.ps1`（该入口只打印、不启动任何进程；`-NoRun` 无额外副作用）。


## N03 native provider mode (Windows Release)

Select `mode="native"` explicitly. Existing presets retain their legacy default for
compatibility; this is not a fallback. Native initialization errors never start a
GameLauncher, connect TCP, or open the old pose shared-memory channel. Do not activate
the old `IsaacLabBridgeSystemComponent` to obtain a native provider.

```python
from isaaclab_o3de.visualizers import O3DEBackendCfg

backend = O3DEBackendCfg(
    mode="native",
    native_objects=[{
        "path": "/World/envs/env_0/Cube",  # exact SceneDataProvider transform path
        "visuals": [{
            "product": "objects/_primitives/_box_1x1.fbx.azmodel",
            "scale": [0.3, 0.2, 0.1],
        }],
    }],
)
```

Use `backend` in `VisualizerCfg`; the normal config class routing selects
`NativeO3DEVisualizer`. The default native loader uses the existing Release runtime
and host output, registers only their DLL directories, and does not maintain `deps`.
The host directory's historical `host_profile` name does not imply its configuration.
No assets are exported or built by this adapter. Every model must already resolve in
the current project's catalog; missing models are hard errors, not invisible success.

`NativeSceneBinding` freezes the publication path order and assigns int64 IDs in
sorted mapped-path order for the binding's lifetime. `snapshot()` samples the provider
immediately before submission, creates owned CPU/native-endian/C-contiguous int64 IDs,
float32 world positions and float32 **xyzw** quaternions. It never advances physics or
writes the provider. World/environment offsets already present in the publication
are not added again. Bad quaternions are rejected, not silently normalized. A changed
publication layout requires a new context/binding instead of reusing stale handles.

Each `step(dt)` submits one monotonically ordered N02 frame and ticks once. Read-only
`scene_info` exposes the actual generation, owner/visual IDs, names, cached products,
asset IDs and model readiness. Native `get_world_transforms` reads those same owners.
`step(dt, paths=[...])` submits only an explicitly selected visible subset; other
mapped objects retain their last applied poses. Visuals are children of their body
owner, with optional local position/quaternion/positive scale. `close()` destroys
visual children before owners, releases the owned Host, and is idempotent.

N03 is the synchronous CPU pose path only. Camera observations, automatic task/robot
mapping, physics/solver integration and N04 task validation are not provided by this
feature. Host cleanup observations remain a separately tracked known issue, not a
claim of a cleanup fix. Offline fixtures exercise mapping/lifecycle contracts only;
real provider/Host evidence must be collected separately before acceptance.
