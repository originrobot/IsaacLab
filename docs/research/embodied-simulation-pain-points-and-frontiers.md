# 具身仿真痛点全景与前沿方向调研：覆盖主流引擎、平台与 benchmark

调研日期：2026-12-03
代码基线：本仓库 commit `944900a93`（Isaac Lab 3.0.0）
相关调研：[O3DE 与 Blender 的编辑与渲染替代](simulation-backend-o3de-vs-blender.md)、
[国产芯片生态适配](domestic-accelerator-adaptation.md)、
[Isaac Sim 全功能替代](isaac-sim-full-replacement-without-nvidia.md)

## 结论先行

截至 2026 年 12 月，具身仿真的主要矛盾已经不是"能不能大规模并行"，而是"并行出来的状态、
渲染出来的图像、跑出来的分数是否可信"。把 Isaac、Newton/Warp、MuJoCo、Genesis、SAPIEN 等引擎与
Habitat、BEHAVIOR、LIBERO、RoboTwin、SIMPLER 等平台和 benchmark 放在一起看，痛点可归为六类 32
条（第三、四节），核心结论九条：

1. **GPU 并行仿真最一致的痛点是"静默失败"。** PhysX 分区混叠让互不相关的环境关节速度飙到 1e19 rad/s
   再变 NaN 且不报错；RTX 相机在 176 路负载下静默返回 120 张全黑图，训练照常结束；MuJoCo Warp
   预分配缓冲溢出即"未定义行为"；渲染分区超过 15,625 后环境互相串图。
   四个独立机制的共同表现是"训练继续跑，但数据是错的"（P8）。
2. **物理保真的短板是结构性的，换引擎只是换一组伪影。** 凸松弛（MuJoCo、Drake SAP）
   带来隔空作用力与滑移，线性化摩擦锥加截断迭代（PhysX、Bullet、ODE）带来各向异性、穿透与不收敛，
   PBD 系的刚度与迭代数、步长耦合。紧公差装配在大量工程投入后真机成功率为 83%–99%，螺母旋拧只有
   36%–69%；人形的主要动力学缺口在执行器与传动；物理保真度至今没有公认的度量标准（P1–P7）。
3. **渲染分化为两级，写实批量渲染仍是未解决的工程问题。** 10^5 env-steps/s 量级的吞吐只出现在
   64–128 像素、直接光照的批渲染器上；VLA 常用的 2–3 路 224–640 像素相机恰好落在显存与缓冲上限处。
   视觉 gap 的现有证据排序是：相机与场景的几何对齐和空间多样性，其次是外观随机化，
   再次才是渲染保真度的增量；但 3DGS 重建和生成式重渲染在作者自测中比传统视觉域随机化高 2–7 倍，
   且尚无独立复现（P12–P15）。
4. **内容比引擎更卡规模。** 几何资产已到千万级（Objaverse-XL 10.2M+），
   带运动学标注的只有千级（PartNet-Mobility 2,346）且不含物理参数；URDF、MJCF、USD
   之间的转换必然有损；仿真数据对 VLA 的正面证据全部集中在抓取、抓放、开关门这类"几何主导"任务，
   接触丰富、可变形、长时程任务上没有仿真为主的成功证据（P16–P20）。
5. **评测层的可信度问题比仿真器本身更突出。** LIBERO 已饱和且可被一个约 0.09B 参数、
   无语言编码器的探针解到 92%–100%；LIBERO 与 SimplerEnv 上只有约 20% 的 SOTA 声明在统计上可证显著；
   SIMPLER 的仿真-真机相关性从作者自测的 0.924 掉到独立横评的 0.402（条件不同，非严格复现）；
   单个未文档化参数可使成功率摆动 55 个百分点；MuJoCo 一次小版本升级让同一 checkpoint 在 LIBERO
   某任务上从 98% 掉到 12%（P29–P32）。
6. **工程层在"变轻"的同时在"变窄"。** Isaac Lab 3.0 把 Isaac Sim 降为可选依赖、mjlab 以"无
   Omniverse"为卖点，安装负担明显下降；但版本窗口收窄到单一 Python、CUDA 与驱动号，NVIDIA 锁定从
   Kit 运行时转移到 CUDA 与 RT 核心，Isaac Lab 3.0、Gazebo Classic EOL、MJX 到 MuJoCo Warp
   三次换代同时发生。最贵的 bug 不是物理 bug，而是关节顺序、四元数约定、观测布局这类"契约
   bug"（P21–P28）。
7. **前沿方向已形成"科研"与"工程"两条主线。** 科研侧是 GPU 上的 IPC 与 hydroelastic 接触、
   残差与学习型动力学、触觉仿真、3DGS real2sim、生成式重渲染、世界模型作评测器与数据引擎、仿真内 RL
   后训练 VLA、评测科学（第六节）。工程侧是去 Omniverse 的 kit-less 栈、多求解器统一接口与开放治理、
   静默失败显式化、引擎级确定性、sim-to-sim 门禁、统一评测调用层、非 NVIDIA 硬件移植、agent
   skills（第七节）。
8. **世界模型尚未替代物理引擎，主流立场是分层互补。** 视频世界模型作评测器已有 Pearson 0.86–0.99
   的相关性报告，但多为小规模同实验室自评；独立基准 WorldArena 2.0
   的结论是"世界模型内训练的策略没有超过物理仿真器内训练的策略，生成数据没有追平真机示范"；
   本轮读到的综述没有一篇主张世界模型取代物理仿真器。
9. **国内生态是"平台不自主、引擎缺验证"。** InternUtopia、Genie Sim、宇树工具链、
   光轮智能等应用层平台深度构建在 Isaac Sim 上；MotrixSim、ORCA、DexVerse
   等国产引擎的性能与"替代"声明全部为厂商自报、无第三方评测；政策层以训练场、
   数据集质量标准和基准测试标准（YD/T 6770—2026）推进"实景实训加标准先行"。

证据质量本身也是结论的一部分：跨仿真器的独立、同条件基准几乎不存在，吞吐、相关性、
成本数字绝大多数由厂商或论文作者自测；凡此类数字本文均标注等级，冲突与空白集中列在第十节。

对本仓库的含义见第九节（明确标注为推断与建议）：优先把"静默失败显式化、物理回归基线、sim-to-sim
契约门禁、评测可复现"做成平台的一等能力，其次才是追求更高吞吐或更多求解器。

## 一、范围、方法与证据等级

### 1.1 范围与分层

本文按五层组织对象，痛点与方向都会标注所属层。

| 层 | 覆盖对象 | 主要出现在 |
| --- | --- | --- |
| 引擎层 | PhysX/OvPhysX、Newton 各求解器、MuJoCo/MJX/MuJoCo Warp、Genesis、Bullet、Drake、RaiSim、Brax、Dojo、MotrixSim | 第二、三节 |
| 框架层 | Isaac Sim、Isaac Lab、Isaac Gym、Playground、mjlab、SAPIEN/ManiSkill、Gazebo、Webots、CoppeliaSim、Unity/Unreal 系、RoboVerse/MetaSim | 第二、三节 |
| 平台与 benchmark 层 | Habitat、AI2-THOR、OmniGibson/BEHAVIOR、robosuite/RoboCasa、LIBERO、CALVIN、RoboTwin、SIMPLER、Isaac Lab-Arena、CARLA 等 | 第四节 |
| 内容与数据层 | 资产、场景、任务、奖励、示教、合成数据 | 第三节 D 类 |
| 世界模型与生成式层 | 视频世界模型、生成式重渲染、生成式仿真 | 第六节 |

国内生态横跨以上各层，单列第五节。

### 1.2 证据等级标注约定

研究笔记对每条结论都标了来源等级，本文原样保留并统一为下表的标记。一个数字可以同时带两个标记，
例如"〔一手，自报〕"表示数字确实出自已读原文，但由厂商或作者自测、没有独立复现。
标记内还可以附来源性质，如"厂商""官方媒体""较旧""仅摘要"。

| 标记 | 含义 | 使用注意 |
| --- | --- | --- |
| 〔一手〕 | 已打开并读过论文正文、官方文档、发布说明、GitHub API 数据，或直接读取本仓库检出中的官方文档 | 可信度最高；本地文档对应的线上 URL 部分为按路径推导 |
| 〔摘要〕 | 只见到搜索结果摘要，未打开原文；写作"仅摘要"时指打开了论文摘要页但未核对正文与表格 | 数字需二次核实，不作为决策唯一依据 |
| 〔自报〕 | 厂商或论文作者自测自报，未见独立复现 | 可用于判断量级，不可横向比较 |
| 〔二手〕 | 媒体、聚合站或第三方博客的转述 | 以原始出处为准 |
| 〔回忆〕 | 研究员对经典论文的既有了解，本轮未重新抓取 | 多为 2025 年以前信息，可能过时 |
| 〔公告〕 | 发布或路线声明，没有量化验证 | 只说明"有这件事"，不说明效果 |
| 〔推断〕 | 研究员或本文作者基于证据的归纳 | 不是事实陈述 |

### 1.3 本轮调研的已知局限

- 多个研究线的网页搜索配额在后段用尽，Reddit、Discord、知乎等社区一手吐槽基本没有取到；Drake、
  Webots、CoppeliaSim、O3DE、Jolt、Unreal 系仿真器只有仓库活跃度与官网信息。
- 若干长页面只读到前 10 万字符，个别论文的后段（含 Future Work）未读完。
- GitHub stars、release、issue 数据为 2026-12-03 的 API 快照，没有时间序列，不能量化增速。
- 2025 年以前的材料在文中标注"较旧"或"可能过时"。
- 中文产业信息中有一部分来自 CSDN 等转载或疑似 AI 生成的行业文章，本文仅在明确标注低可信度时引用。

## 二、全景：主流框架对比与逐框架痛点

### 2.1 全景对比表

许可、版本与 stars 均为 2026-12-03 的 GitHub API 快照〔一手〕，其余单元格的证据等级见 2.2 至 2.8
的逐框架表。"—"表示本轮笔记没有取到可引用的信息，不等于没有。

| 框架 | 定位 | 引擎/后端 | 许可 | 维护状态 | 最突出的痛点 |
| --- | --- | --- | --- | --- | --- |
| Isaac Sim 6.x | 基于 Omniverse Kit 与 OpenUSD 的全功能机器人仿真应用 | PhysX 物理、RTX 渲染 | 源码 Apache-2.0；Kit SDK 与资产受附加许可 | v6.2.0（2026-10-14），4,575 stars | RTX 硬件门槛与锁定；已知问题多为"只有绕过" |
| Isaac Lab 3.0 | 多后端机器人学习框架 | 物理：Newton MJWarp / OvPhysX / Isaac Sim PhysX；渲染：Newton Warp / OVRTX / Isaac RTX | 框架 BSD-3，mimic 部分 Apache-2.0 | v3.0.0（2026-10-20），8,785 stars，427 open issues | 2.x 到 3.0 破坏性迁移；GPU PhysX 与 RTX 的静默失败；版本窗口窄 |
| PhysX 5 / OvPhysX | GPU 刚体、关节、可变形引擎；OvPhysX 为无 Kit 形态 | TGS/PGS 迭代求解 | 仓库 BSD-3 | 最新 tag `ovphysx-0.8.1`（2026-12-01），4,875 stars | 固定容量缓冲；GPU 动力学下无 CCD；版本间关节模型断裂 |
| Isaac Gym / IsaacGymEnvs / legged_gym | 上一代 GPU 并行 RL 环境 | PhysX（Preview 4 二进制） | — | 官方标题"Now Deprecated"；IsaacGymEnvs 已归档 | 新 GPU 无法运行（用户帖）；Python 3.6–3.8 钉死 |
| Newton | Linux Foundation 托管的多求解器开放物理引擎 | Warp 与 OpenUSD；MJWarp、Kamino、VBD、MPM、XPBD、Featherstone、实验性 SolverSteel | Apache-2.0 | v1.8.0（2026-11-11），6,039 stars，509 open issues，月度发版 | 求解器能力碎片化；参数不可跨求解器移植；API 仍在变 |
| Warp | GPU kernel 编译与数据层 | CUDA（PyPI wheel 仅 CUDA） | Apache-2.0 | v1.20.0（2026-11-30），7,393 stars | 非 CUDA 后端停留在厂商分支 |
| MuJoCo 4.x | CPU 物理引擎，RL 研究主流 | 软凸接触求解 | Apache-2.0 | 4.1.0（2026-12-01），18,686 stars | 小版本改变物理行为；破坏性变更节奏快；渲染与传感器弱 |
| MJX-JAX | MuJoCo 的 JAX 实现，可微，小场景 | JAX/XLA（NVIDIA 与 AMD GPU、Apple Silicon、TPU） | Apache-2.0 | 定位收缩到"小场景加梯度"，未声明维护模式 | 接触成本按可能接触数计；多接触退化快；功能缺口 |
| MuJoCo Warp（MJWarp） | MuJoCo 的 GPU 主线 | Warp | Apache-2.0 | v4.1.0（2026-12-01），1,676 stars | 缓冲溢出即未定义行为；不可微；默认非确定 |
| MuJoCo Playground | 基于 MJX 与 MJWarp 的任务与训练集合 | MJX-JAX / MJWarp 加批渲染 | Apache-2.0 | v1.1.0（2026-11-23），2,361 stars | 视觉训练早期；Warp 后端的视觉支持断档；代码重复 |
| mjlab | Isaac Lab 式 manager API 加 MuJoCo Warp | MuJoCo Warp | Apache-2.0 | 最后 push 2026-11-29，3,497 stars | 写实渲染与跨仿真器可移植被列为非目标；继承 MJWarp 溢出与 NaN |
| Genesis（Genesis World 1.x） | 多物理仿真平台加 Nyx 渲染器加 Quadrants 编译器 | 自研；Quadrants 面向 CUDA、ROCm、Metal、Vulkan、x86、ARM64 | Apache-2.0 | v1.5.0（2026-11-23），30,350 stars，167 open issues | 速度宣传争议；承诺与交付落差；官方数字未经独立验证 |
| SAPIEN / ManiSkill3 | GPU 并行操作仿真与基准 | PhysX 物理、SAPIEN 光栅化渲染 | Apache-2.0 | ManiSkill v3.0.1（2026-04-21），最后 commit 2026-08-02，3,567 stars | 仅 Linux 加 NVIDIA 完整支持；软体不批量；维护节奏放缓 |
| PyBullet / Bullet | CPU 基线 | Bullet | zlib | 最新 GitHub release 3.25（2022-04-24），issue tracker 关闭 | 实质停更；CPU 瓶颈 |
| Drake | 数值严谨的多体动力学与优化工具箱 | 自研（SAP、hydroelastic） | BSD-3 | v1.59.0（2026-11-17），4,266 stars，625 open issues | 吞吐不是目标；hydroelastic 慢；打包负担 |
| Gazebo Classic | 上一代 ROS 系统仿真器 | — | — | 2025-01 EOL，仓库归档，仍挂 1,477 个 open issue | 已终止；ROS 2 Jazzy 不支持 |
| 现代 Gazebo（gz-sim） | ROS 2 系统级仿真 | — | Apache-2.0 | gz-sim10 10.0.0（2025-10-14，Jetty LTS），1,604 stars，711 open issues | 功能未对齐 Classic；与学习框架互操作差 |
| Webots | 通用机器人仿真器 | — | Apache-2.0 | 持续 nightly，4,789 stars | arm64 与新 Ubuntu 的安装和交互问题 |
| CoppeliaSim | 商业通用机器人仿真器 | MuJoCo、Bullet、ODE、Newton、Vortex 五引擎 | 商业（Lite/Pro/Edu） | V4.10.0 rev0 | Edu 版排除公司与研究机构；未提并行与 GPU |
| RaiSim | 足式机器人仿真 | 自研（逐接触二分求解） | v1 归档；RaiSim2 为闭源二进制分发 | raisimLib 归档；raisim2Lib 49 stars | 闭源、社区萎缩 |
| Brax | 曾为 JAX 物理引擎，现为 RL 库 | JAX | Apache-2.0 | v0.14.2（2026-03-15），仅 `brax/training` 维护 | 物理部分停更 |
| Dojo | 可微物理引擎 | Julia | MIT | 自 2023-04 停止开发 | 停更 |
| Unity（Robotics Hub、ML-Agents） | 游戏引擎系 | Unity | — | Robotics Hub 最后 release v0.7.0（2022-02-03）；ML-Agents release_23（2025-09-02），19,928 stars | 机器人方向转向需联系销售的 Simulation Pro |
| Unreal 系（CARLA、AirSim） | 驾驶与无人机 | Unreal Engine | — | AirSim 已归档，社区分支兼容性参差；CARLA 2026 状态未检索 | 上游停更；分数绑定自身仿真器分布 |
| O3DE | 开源游戏引擎 | — | 默认 Apache-2.0 | 2610.0（2026-11-20），9,963 stars，3,524 open issues | 本轮无机器人仿真材料，见相关调研 |
| Jolt Physics | 游戏物理库 | — | MIT | v5.7.0（2026-11-14），12,709 stars | 本轮无材料 |
| MotrixSim / MotrixLab | 国产物理引擎加 RL 框架 | 自研（CPU 核用 Rust），兼容 MJCF | 引擎未声明开源许可；MotrixLab Apache-2.0 | MotrixLab v0.5.0（2026-11-20），182 stars | 性能声明全部厂商自报 |
| RoboVerse / MetaSim | 跨仿真器统一层 | 多后端 | Apache-2.0 | 1,886 stars；发布状态两处口径不一（见 10.1） | 统一愿景收窄到 MuJoCo 与 Isaac Sim 6 |

数据来源：各仓库页与 GitHub API，如（[IsaacSim][is-repo]、[IsaacLab][il-rel]、[PhysX][physx-repo]、
[Newton][newton-repo]、[Warp][warp-repo]、[MuJoCo][mujoco-repo]、[MuJoCo Warp][mjwarp-repo]、
[Playground][pg-repo]、[mjlab][mjlab-repo]、[Genesis][genesis-repo]、[ManiSkill][ms-repo]、
[SAPIEN][sapien-repo]、[bullet3][bullet]、[Drake][drake-repo]、[gz-sim][gz-sim]、
[gazebo-classic][gz-classic]、[Webots][webots]、[CoppeliaSim][coppelia]、[raisimLib][raisim1]、
[raisim2Lib][raisim2]、[Brax][brax]、[Dojo][dojo]、[Unity Robotics Hub][unity-hub]、
[ML-Agents][mlagents]、[O3DE][o3de]、[Jolt][jolt]、[MotrixLab][motrixlab]、
[RoboVerse][roboverse-repo]）。

### 2.2 NVIDIA 系：Isaac Sim、Isaac Lab、PhysX/OvPhysX、Isaac Gym

| 框架 | 痛点 | 证据与数字 | 等级与来源 |
| --- | --- | --- | --- |
| Isaac Sim | 硬件门槛与锁定 | 最低 RTX 4080、16 GB VRAM、32 GB RAM、50 GB SSD；"GPUs without RT Cores (A100, H100) are not supported"；Windows 10 不支持，aarch64 仅 DGX Spark，容器仅 Linux；默认资产根需访问 AWS S3 | 〔一手〕厂商文档（[Requirements][is-req]） |
| Isaac Sim | 已知问题多为"无修复、只有绕过" | Blackwell GPU 上 Franka drawer 示例需把物理频率调到 600；RTX Lidar `echoId` 在 6.0/6.1 恒为 0 且无 workaround；RTX Radar 需 Ampere 以上 GPU 否则 fatal error；多机器人 Nav2 教程 CPU 占用高到影响碰撞与定位 | 〔一手〕（[Known Issues][is-known]） |
| Isaac Sim | 高讨论度 issue | #46 Lidar 点云经 ROS 2 OmniGraph 发布异常（25 评论）、#509 Viewport Flickering（22）、#732 6.0.1 在 DGX Spark 构建失败（14）、#802 Newton 下 raycast 传感器穿透（13）、#805 Newton 下无可视化（13） | 〔一手〕GitHub API（[issues][is-issues]） |
| Isaac Sim | 混合许可边界 | 源码 Apache-2.0，Kit SDK、模型、贴图受附加许可、不得修改或再分发；再分发、作为服务交付、turn-key 安装需 NVIDIA AI Enterprise | 〔一手〕（[License FAQ 6.2.0][is-faq620]、[6.0.1][is-faq601]） |
| Isaac Sim | 平台级封装缺位 | "high hardware, environment configuration, and version compatibility requirements"，云规模部署与多团队标准化使用"still require platform-level encapsulation" | 〔一手〕第三方论文（[arXiv 2606.27962][jd-cloud]） |
| Isaac Sim | 官方资产与单位不稳定的个例 | 2025-06 论坛帖报告官方 UR5e 资产 prim 引用错误、关节抖动、最大关节速度在 deg/s 与 rad/s 间随取值切换；官方仅回复请在新版复测 | 〔一手〕较旧个例（[论坛帖][nv-forum-notsim]） |
| Isaac Sim | 体积 | 安装包约 25 GB、素材约 30 GB | 〔摘要〕CSDN，未经官方核实（[CSDN][csdn-size]） |
| Isaac Lab | 2.x 到 3.0 破坏性迁移 | 迁移文档 5,097 行；`uv` 成为唯一安装方式并要求新建环境；`isaaclab.sh` 被移除；数据属性改为 `ProxyArray`；四元数由 WXYZ 改为 XYZW | 〔一手〕本地文档（[migrating][il-migrating]） |
| Isaac Lab | GPU PhysX 静默数据损坏 | 默认 `gpu_max_num_partitions=8`、articulation 超过 64 link 且实例数大于 32 时环境互相污染，速度到 1e19 rad/s 再 NaN，"No error is reported"；官方 workaround 是分区数设 1 | 〔一手〕（[#8121][il-8121]、[Known Issues][il-known]） |
| Isaac Lab | RTX 相机静默黑图 | 176 路 582×300、5 spp：120 张全黑；Path Tracing 采样缓冲 4,448,808,000 字节超过 Vulkan descriptor 上限 4,294,967,295 字节，"This occurs with ample VRAM" | 〔一手〕（[#8412][il-8412]） |
| Isaac Lab | 渲染分区上限 | `rtx.scenedb.plugin` 固定池上限 15,625，超出后环境共享分区，tiled camera 可能渲染到别的环境 | 〔一手〕（[Known Issues][il-known]） |
| Isaac Lab | reset 后传感器陈旧 | PhysX 只有合并的 `step()`，reset 与下一步之间读到上一帧，"no direct workaround for the sensor case" | 〔一手〕（[Known Issues][il-known]） |
| Isaac Lab | 确定性有限 | PhysX 对非刚体不保证确定性；跨硬件结果可不同；OvPhysX 的 enhanced determinism "best-effort ... not verified end to end" | 〔一手〕（[reproducibility][il-repro]） |
| Isaac Lab | 论文自述的结构性限制 | 摩擦、质量、关节属性"must still be set via the PhysX CPU APIs"；USD-Camera 超过 48 路即 OOM；manager 层比 direct 平均慢约 3.53%；单核 CPU 仍是瓶颈 | 〔一手，自报〕（[Isaac Lab 论文][il-paper]） |
| Isaac Lab | 安装与驱动类 issue 最热 | #4576 `No module named 'isaaclab'`（17 评论）、#5520 nvrtc 架构参数错误（16）、#3477 Blackwell 加驱动 580.65.06 下 Warp `cuDeviceGetUuid` 错误（自 2025-09-17 起 open） | 〔一手〕GitHub API（[issues][il-issues-gh]） |
| Isaac Lab | 驱动与版本下限高 | 默认 CUDA 13.0，Linux x86_64 驱动 595.58.03；仅 Python 3.12；Isaac Sim 5.1 及更早不再支持 | 〔一手〕（[installation][il-install]） |
| Isaac Lab | 表面吸盘只能 CPU | surface gripper 任务要求 CPU 仿真，显式 GPU 覆盖不支持 | 〔一手〕（[Known Issues][il-known]） |
| PhysX / OvPhysX | 不能与 Kit 同进程 | `physics=ovphysx --visualizer kit` 不支持，两者各带一套 USD 与插件栈 | 〔一手〕（[ovphysx 文档][il-ovphysx]） |
| PhysX / OvPhysX | 版本间关节模型断裂 | OvPhysX 0.7 不再读取 `PhysxJointAPI`；旧的无量纲关节摩擦非零时直接报错；兼容层"does not promise identical trajectories across PhysX engine versions" | 〔一手〕（[ovphysx 文档][il-ovphysx]） |
| PhysX / OvPhysX | GPU 动力学下无 CCD、接触力读数受稳定化影响 | Isaac Lab 在 GPU dynamics 下强制关闭 `enable_ccd`；stabilization pass 让接触传感器力不准 | 〔一手〕（[solver differences][il-solverdiff]） |
| PhysX / OvPhysX | 官方局限页 | D6 闭环"can become unstable"；肌腱保真"can be inadequate"；GPU 凸包上限 64 个顶点与面；可变形体无接触报告、无静摩擦 | 〔一手〕（[Omni Physics limitations][physx-limits]） |
| PhysX / OvPhysX | 可调试性欠账与精度评级 | "was closed-source until recently"；2025 综述 Table 1 评 PhysX 精度 Medium，MuJoCo、DART、Chrono 为 High | 〔一手〕（[mjlab 论文][mjlab-paper]、[综述][survey-tud]） |
| Isaac Gym 系 | 官方弃用 | 页面标题"Isaac Gym - Now Deprecated"；IsaacGymEnvs 归档，最后 push 2024-10-26；legged_gym 仍要求 Python 3.6–3.8、PyTorch 1.10 加 CUDA 11.3 | 〔摘要〕加〔一手〕（[Isaac Gym][isaacgym]、[IsaacGymEnvs][isaacgymenvs]、[legged_gym][legged-gym]） |
| Isaac Gym 系 | 新 GPU 跑不了 | Preview 4 的 `libPhysXGpu_64.so` 缺少 RTX 50 系 kernel | 〔摘要〕用户论坛帖，非官方声明（[论坛][isaacgym-5080]） |

### 2.3 Newton 与 Warp

| 痛点 | 证据与数字 | 等级与来源 |
| --- | --- | --- |
| 求解器能力碎片化 | MJWarp 不支持布料、软体、线缆；VBD 只有"Limited maximal-coordinate joints"；MPM 无关节动力学；实际做法是机器人交给 MJWarp、可变形体交给 VBD，再做"one-step lagged, staggered coupling" | 〔一手〕（[solver differences][il-solverdiff]、[NVIDIA Newton 博客][newton-blog]） |
| 参数不可跨求解器移植 | "Equal material coefficients do not guarantee equal slip, grasp stability, or contact counts"；MJWarp 的 `ccd_iterations` 只是 GJK/EPA 收敛上限，不是 PhysX 式 CCD | 〔一手〕（[solver differences][il-solverdiff]） |
| 确定性模式代价大 | MJWarp 确定性要求 `disable_sensors=True`，同时使 IMU、PVA、joint-wrench 传感器不可用；确定性接触排序增加内存与运行时开销 | 〔一手〕（[reproducibility][il-repro]） |
| 闭链机器人未验证 | 带闭合运动链的机器人（如 Agility Digit）在 `newton_kamino` 上未验证 | 〔一手〕（[Known Issues][il-known]） |
| OpenUSD 线程安全崩溃 | OpenUSD 低于 26.05 时多 collider 刚体加载可致 segfault 或堆损坏，workaround 是 `PXR_WORK_THREAD_LIMIT=1` | 〔一手〕（[Known Issues][il-known]） |
| API 与数值行为仍在变 | 月度发版；1.7.0 修正 MPM 应力归一化，用户需把杨氏模量等减半才能匹配旧场景；1.8.0 把 VBD 默认刚体接触改为柔顺 ALM 并默认开启 CUDA fast-math，"changes numerical output" | 〔一手〕（[Newton releases][newton-rel]） |
| 高讨论度 issue | #1384 `Builder.replicate` 不复制重力（17 评论）、#2009 MuJoCo 求解器下 `shape_material_ke/kd` 单位不一致（13）、#980 Menagerie 转换的 FR3 USD 无法加载（17） | 〔一手〕GitHub API（[Newton issues][newton-issues]） |
| 下游版本滞后与钉提交 | Isaac Lab v3.0.0 发布说明的目标栈是 Newton 1.6.1 与 Warp 1.17，同期上游已到 Newton 1.8.0 与 Warp 1.20.0。本仓库基线 `944900a93` 的 `pyproject.toml` 则把 Newton 钉在 git 提交 `7f0c13af`（`uv.lock` 记为 1.9.0.dev0，由 2026-11-06 的 #8953 引入），Warp 仍为 `warp-lang==1.17.0`，MuJoCo 与 MuJoCo Warp 为 `~=3.17.0`：Newton 跟的是未发版的开发提交，Warp 与 MuJoCo 落后上游 | 〔一手〕（[Isaac Lab release][il-rel]、[Newton releases][newton-rel]；本仓库 `pyproject.toml` 与 `uv.lock`） |
| 参数多、工具不可靠（用户侧） | Ken Goldberg 称 Newton 功能强但有数百个参数、现有工具"问题很多"，因此学生做了 RoboSimStudio | 〔二手〕（[The Robot Report][rr-goldberg]） |
| Warp 的 CUDA 绑定 | PyPI `warp-lang` wheel 仅面向 CUDA；AMD 的 ROCm 版需从源码构建，文档称移植"still in development" | 〔摘要〕（[AMD ROCm 文档][amd-rocm-mjw]） |

### 2.4 MuJoCo 系：MuJoCo、MJX、MuJoCo Warp、Playground、mjlab

| 框架 | 痛点 | 证据与数字 | 等级与来源 |
| --- | --- | --- | --- |
| MuJoCo | 小版本改变物理行为 | 3.4.0 的 changelog 只有一项 box-box 距离修复，但 LIBERO task 5 上同一 checkpoint 从 98% 掉到 12%，SmolVLA 80% 到 28%，OpenVLA-OFT 96% 到 52% | 〔二手〕第三方博客（[Particula][particula]） |
| MuJoCo | 破坏性变更节奏快 | 自 3.5 起中间版本号即代表破坏性变更；2026-10-05 至 12-01 间连发 3.15、3.16、3.17、4.0.0、4.0.1、4.1.0 | 〔一手〕（[4.0 公告][mj4]、[releases][mj-rel]） |
| MuJoCo | 4.0 移除项 | `<composite>`、cable/shell 插件、`flexvert` equality 被移除；Python 3.10 不再支持 | 〔一手〕（[4.0 公告][mj4]） |
| MuJoCo | 新功能先到 CPU | speculative contacts 目前只覆盖凸基元与网格、只在 CPU，"heightfields, SDFs, flexes, MJX and MuJoCo Warp will follow" | 〔一手〕（[4.0 公告][mj4]） |
| MuJoCo | 软接触的固有违背 | "the only way to initiate slip is to generate some motion in the normal direction"；非凸网格被替换为凸包；通用凸算法"always return a single contact point" | 〔一手〕（[MuJoCo Computation][mj-comp]） |
| MuJoCo | 渲染与传感器不是强项 | 2025 综述标注"Limited (Camera, no LiDAR)"、无 GPU；VLA 场景"often needs to be combined with other rendering ... tools" | 〔一手〕（[综述][survey-tud]、[arXiv 2606.27962][jd-cloud]） |
| MJX-JAX | 接触成本与 JIT | 接触代价"does not scale like the number of active contacts"；JIT 编译"1-3 minutes on Playground's tasks" | 〔一手〕较旧（[Playground 论文][pg-paper]） |
| MJX-JAX | 单场景慢、网格受限、功能缺口 | "MJX-JAX can be 10x slower than MuJoCo"；凸网格建议约 200 顶点以下；只支持四种关节、CG 与 NEWTON 求解器，不支持 flex 与 SDF | 〔一手〕（[MJX 文档][mjx-docs]） |
| MuJoCo Warp | 缓冲溢出即未定义行为 | "an overflow occurs, leading to undefined behavior"；`nconmax`/`njmax` 不从 XML 读取；"does not automatically reset unstable worlds" | 〔一手〕（[MJWarp 文档][mjwarp-docs]） |
| MuJoCo Warp | 大型单一机构性能 | "Improving performance for single connected mechanisms beyond ~60 DoFs remains an active priority" | 〔一手〕（[MJWarp 文档][mjwarp-docs]） |
| MuJoCo Warp | 不可微 | "not currently differentiable via Warp's automatic differentiation"；issue #500 自 2025-07-13 起 open | 〔一手〕（[MJWarp 文档][mjwarp-docs]、[#500][mjw-500]） |
| MuJoCo Warp | float32 与非确定性 | 默认 float32 且 GPU 非确定；用户报告 weld 约束箱子堆在 MJWarp 毫米级稳态振荡，而 classic MuJoCo 漂移仅 0.040 mm | 〔一手〕（[MJWarp 文档][mjwarp-docs]、[#1510][mjw-1510]） |
| MuJoCo Warp | 显存与 OOM | MyoSim 肌骨模型训练遇 `convex_narrowphase` OOM；官方例子里 Aloha clutter 的 dense `efc.J` 约 408 MB、稀疏约 84 MB | 〔一手〕（[#926][mjw-926]、[MJWarp 文档][mjwarp-docs]） |
| MuJoCo Warp | 批渲染保真度低且无路线图 | 内置渲染器是"single hit raycaster optimized for high throughput and low fidelity"；维护者称低保真渲染是否足以 sim-to-real 是"an open research question"，PBR 与镜头效果"no roadmap" | 〔一手〕（[MJWarp 文档][mjwarp-docs]、[discussion #1337][mjw-1337]） |
| Playground | 视觉训练早期且 Warp 后端断档 | 论文称 Madrona 视觉训练"still at an early stage"；issue #224 "Warp + Madrona Support" 自 2025-10-10 起 open | 〔一手〕（[Playground 论文][pg-paper]、[#224][pg-224]） |
| Playground | 训练崩溃与基元碰撞失败 | #153 HumanoidRun/Walk/Stand 训练崩溃或 NaN；#191 基元间碰撞频繁失败 | 〔一手〕GitHub API（[issues][pg-issues]） |
| Playground | 代码重复 | "code duplication across robots and tasks accumulates quickly" | 〔一手〕mjlab 论文的批评（[mjlab 论文][mjlab-paper]） |
| mjlab | 范围自限 | "Photorealistic rendering is out of scope"；"A non-goal is cross-simulator portability"；论文不给任何与 Isaac Lab 的性能对比或安装启动时间数字 | 〔一手〕（[mjlab 论文][mjlab-paper]） |
| mjlab | 仅 NVIDIA GPU 可训练 | 训练需 NVIDIA GPU，macOS 只支持评估且明显更慢 | 〔摘要〕（[mjlab 仓库][mjlab-repo]） |
| mjlab | 继承 MJWarp 的溢出与 NaN | #224 多环境训练因 `std` 非法频繁崩溃（34 评论）、#414 G1 粗糙地形因 `nefc overflow` 崩溃（11）、#520 传感器 NaN 未被 nan guard 捕获（12）、#475 非驱动 ball joint 导致关节 id 映射错误（24） | 〔一手〕GitHub API（[mjlab issues][mjlab-issues]） |

### 2.5 Genesis

| 痛点 | 证据与数字 | 等级与来源 |
| --- | --- | --- |
| 速度宣传争议（2024-12，历史事件） | 宣称 Franka 43M FPS，独立复测修正后约 0.29M FPS（约 150 倍差距），操作任务上比 ManiSkill 慢 3–10 倍；原基准 substeps=1、机器人 90% 以上时间静止、默认关闭自碰撞。复测者为 ManiSkill 主要开发者，存在利益相关；其后注记称 Genesis 在仅机械臂场景开自碰撞可达 43M+、随机动作 27M | 〔一手〕独立复测，单一作者（[Stone Tao][stonetao]） |
| 承诺与交付 | 演示视频中的生成式技术从未开源；1.0 的叙事从"一句话生成物理世界"转为"evaluation and iteration engine" | 〔一手〕加〔二手〕（[Stone Tao][stonetao]、[36Kr][kr36-genesis]） |
| 官方数字未经独立验证 | 仿真评测与真机相关性约 89%（一处报道给出 Pearson 0.8996、14 个任务，另一处称未说明方法）；"启动快 10 倍、运行时最高 4.6 倍"均为公司自述 | 〔自报〕经媒体转述（[36Kr][kr36-genesis]、[R&A News][genesis-ran]、[Dealroom][dealroom]） |
| 稳定性、显存与渲染 issue | #1425 刚体碰撞检测无法返回碰撞信息（41 评论）；#1740 "10K envs 仅 7 GB，20K envs 即 CUDA 内存错误"；#2133 批渲染崩溃；多条"Building visualizer"卡死 | 〔一手〕GitHub API（[issues][genesis-issues]） |
| 与 PyTorch 的数据交换拷贝 | `to_torch()` 与 `from_torch()` 为完整拷贝，在 RL 训练循环中成为瓶颈 | 〔一手〕（[#2225][genesis-2225]） |
| 生态缺口 | 无演示生成工具、LeRobot 不带 Genesis wrapper；2025 综述评精度 Medium、"Partially documented"、传感器 Limited | 〔二手〕加〔一手〕（[Particula][particula]、[综述][survey-tud]） |

需要并列记录的第三方数据：GPUSimBench 在单台 RTX 5070 上、关渲染的 Franka 场景测得 Genesis 最大并行
2^17、约 11.12M FPS，并建议"大并行关节机器人选 Genesis"
〔一手；数字由抓取工具从表格换算，引用前需对照原文〕（[GPUSimBench][gpusimbench]）。这与 Stone Tao
的 0.29M 并不直接矛盾，两者的场景、动作、substep 设置不同，恰好说明 FPS
数字离开设置就没有信息量（见 P10）。

### 2.6 SAPIEN 与 ManiSkill

| 痛点 | 证据与数字 | 等级与来源 |
| --- | --- | --- |
| 平台支持窄 | 仅 Linux 加 NVIDIA GPU 完整支持；Windows 无 GPU 仿真；WSL 只有 CPU 仿真；macOS 全不支持；渲染依赖 Vulkan | 〔摘要〕官方安装文档（[安装文档][ms-install]） |
| 软体不能批量并行 | "The soft body environments are not batched as they use a significant portion of the GPU"；sim2real 演示只用静态相机且需绿幕 | 〔一手〕较旧（[ManiSkill3 论文][ms3-paper]） |
| 并行渲染是光栅化 | 光追只在非并行模式；"shadows aren't modeled accurately" | 〔一手，自报〕（[ManiSkill3 论文][ms3-paper]） |
| 服务器与无头配置 | #1131 在 A100 服务器上配置（15 评论）、#1298 WSL 找不到 cuda；SAPIEN #261 不明显存增长、#299 官网挂了（2026-07-17，open） | 〔一手〕GitHub API（[ManiSkill issues][ms-issues]、[SAPIEN issues][sapien-issues]） |
| 运行时域随机化受限 | Isaac Lab 与 ManiSkill 的部分物理参数"have to be fixed when the simulation starts" | 〔一手〕（[综述][survey-tud]） |
| 维护节奏放缓 | ManiSkill 自 2026-08 起无新 commit、自 2026-04 起无 release；SAPIEN 版权行转为 Hillbot Inc. | 〔一手〕事实；"重心转向商业实体"为〔推断〕，无官方说明 |

### 2.7 传统与 CPU 时代引擎

| 框架 | 痛点 | 证据与数字 | 等级与来源 |
| --- | --- | --- | --- |
| PyBullet / Bullet | 实质停更 | README："The Issue tracker was flooded with support questions and is closed"；PyPI 最新 3.2.7（2025-01-30）；Snyk 评为 Inactive | 〔一手〕加〔摘要〕（[bullet3][bullet]、[PyPI][pybullet-pypi]、[Snyk][snyk]） |
| PyBullet / Bullet | 只适合 CPU 基线 | NVIDIA 定位为"useful CPU baseline for quick prototyping"；综述评精度 Medium、"CPU bottlenecks" | 〔一手〕竞争方观点加综述（[HF 博客][hf-state]、[综述][survey-tud]） |
| Drake | 吞吐不是目标 | 被称为接触隐式轨迹优化的"gold standard"，但回答不了"4,096 humanoids on one GPU" | 〔一手〕竞争方观点（[HF 博客][hf-state]） |
| Drake | hydroelastic 慢且有回退 | 比点接触慢；两个 rigid-hydroelastic 体相遇时回退到点接触 | 〔摘要〕（[Drake hydroelastic 指南][drake-hydro]） |
| Gazebo Classic | 终止 | 2025-01 EOL（来源间有 1-29 与 1-31 两个日期）；ROS 2 Jazzy 不支持；迁移被官方承认"can be a difficult process" | 〔摘要〕（[EOL 公告][gz-eol]、[Jazzy][gz-jazzy]、[office hours][gz-office]） |
| gz-sim | 功能未对齐 Classic | Ray、RFID、Sonar 传感器尚不可用；不支持 multi-camera；GUI 缺 reset、undo/redo、model editor；保存仿真状态未实现；Windows 仅低层库可用 | 〔一手〕官方对比页（[对比页][gz-compare]） |
| gz-sim | 机器人学习适配差 | 2025 综述 Table 2 中"与学习框架互操作""域随机化课程""高保真渲染"三项均为否 | 〔一手〕（[综述][survey-tud]） |
| Webots | 新平台安装与交互 | #6760 "Cannot install webots on arm64"（28 评论，自 2025-01-15 起 open）；Ubuntu 24.04 上鼠标拖拽失效与 ARM 构建失败 | 〔一手〕GitHub API（[Webots issues][webots-issues]） |
| CoppeliaSim | 许可与并行 | Edu 版排除公司、研究机构和非营利组织，Pro 需询价；官网未提及并行或 GPU 仿真；综述 Table 2 中域随机化与高保真渲染均为否 | 〔一手〕（[官网][coppelia]、[综述][survey-tud]） |
| RaiSim | 闭源化 | raisimLib README："We no longer support Raisim"；RaiSim2 以二进制包分发 | 〔一手〕（[raisimLib][raisim1]、[raisim2Lib][raisim2]） |
| Brax / Dojo | 第一代可微引擎退场 | Brax："Only `brax/training` is actively being maintained"；Dojo 自 2023-04 不再开发 | 〔一手〕（[Brax][brax]、[Dojo][dojo]） |

Drake 的 GPU 路线、Webots 与 CoppeliaSim 的 RL 相关痛点只有 issue 标题与官网信息，没有社区一手材料。

### 2.8 游戏引擎系与 2025–2026 新进入者

| 框架 | 现状与痛点 | 等级与来源 |
| --- | --- | --- |
| Unity | Robotics Hub 的 README 已改为推广"Simulation Pro"，入口是销售表单；2024 综述评其易用但"lacks scalability and simulation fidelity"（可能过时） | 〔一手〕（[Robotics Hub][unity-hub]、[九引擎综述][nine-engines]） |
| AirSim（Unreal） | 微软称研究项目"已完成使命"并归档；社区分支 Colosseum 有下游反映在 Ubuntu 22 上不可用 | 〔摘要〕（[AirSim 公告][airsim]） |
| CARLA（Unreal） | 综述指出 CARLA 类分数"仍绑定于 CARLA 自身的仿真器分布"；2026 年现状未检索 | 〔摘要〕（[综述][carla-survey]） |
| O3DE、Jolt | 只有仓库活跃度数据，没有机器人仿真痛点材料；O3DE 的评估见同目录的[编辑与渲染替代调研](simulation-backend-o3de-vs-blender.md)与[全功能替代调研](isaac-sim-full-replacement-without-nvidia.md) | 〔一手〕仅活跃度（[O3DE][o3de]、[Jolt][jolt]） |
| MotrixSim | 1.0 "ships a GPU build optimized for massively parallel simulation"，文档未写许可；摩擦、重力、执行器增益随机化是"conditional capabilities"，惯量与 armature 随机化未列入能力集 | 〔一手〕（[MotrixSim 文档][motrix-docs]、[UniLab 论文][unilab]） |
| UniLab | CPU 仿真加 GPU 学习的异构架构；自述局限为只做刚体、结论限于单 CPU 单 GPU、同步或视觉密集管线收益更小 | 〔一手，自报〕（[UniLab 论文][unilab]） |
| RoboVerse / MetaSim | README 写明 1.0 只为"MuJoCo and Isaac Sim 6"背书，任务须过 replay gate，退役任务单列；PolySim 论文批评其未实现跨环境并行 RL | 〔一手〕加〔摘要〕（[RoboVerse][roboverse-repo]、[PolySim][polysim]） |
| Newton SolverSteel | 1.8.0 新增的实验性求解器，与 Skild AI 合作，定位"面向接触丰富 RL 的高吞吐、内存高效仿真" | 〔一手〕（[Newton releases][newton-rel]） |

### 2.9 关注度迁移

2026 年底的格局可以概括为"分层加重组"。关注度向"轻量、Apache 许可、pip 可装、基于 MuJoCo 或
Warp"的栈集中；Isaac 系靠 3.0 的多后端自我重构留住用户；Genesis 星数最高但口碑受速度争议拖累；CPU
时代引擎与第一代可微引擎集体退场。

| 迁移 | 证据 | 等级与来源 |
| --- | --- | --- |
| Isaac Gym 到 Isaac Lab | NVIDIA 官方弃用并指向 Isaac Lab；legged_gym 于 2024-01-09 公告迁移 | 〔摘要〕加〔一手〕（[Isaac Gym][isaacgym]、[legged_gym][legged-gym]） |
| Isaac Lab 到 mjlab | mjlab 提供官方迁移指南；动机是 Omniverse 带来"installation complexity and startup latency"；3,497 stars 已超过 legged_gym 的 3,210；Unitree 官方有 `unitree_rl_mjlab`（747 stars） | 〔一手〕（[mjlab 论文][mjlab-paper]、[unitree_rl_mjlab][unitree-mjlab]） |
| MJX 到 MuJoCo Warp | 文档称"MJX-Warp mitigates many of the performance issues with MJX-JAX"；Brax 让用户改用 MJX 或 MuJoCo Warp | 〔一手〕（[MJX 文档][mjx-docs]、[Brax][brax]） |
| Isaac Lab 自我轻量化 | 3.0 让 Isaac Sim "fully optional"；NVIDIA 自称"a lightweight, multi backend Robot learning framework" | 〔一手〕（[Isaac Lab release][il-rel]、[HF 博客][hf-state]） |
| Genesis 叙事收缩 | 从"生成物理世界"转为评测引擎 | 〔二手〕（[36Kr][kr36-genesis]） |
| 生态判断 | 生态正在"fragmenting and recomposing into a layered stack"，哪些层会成为共享基础设施"no definite answer" | 〔一手〕NVIDIA 观点（[HF 博客][hf-state]） |

三点推断〔推断〕：stars 不等于使用量，Genesis 星数是 Isaac Lab 的约 3.5 倍，但 2025 综述统计的
2018–2024 论文中"most recent locomotion papers rely on Isaac Lab"（[综述][survey-tud]）；MuJoCo
生态正在成为事实上的公共底座，Newton、Isaac Lab 3.0 的 Newton 后端、mjlab、Playground、Brax
都汇聚到 MuJoCo Warp，CoppeliaSim 与 MotrixSim 兼容 MuJoCo 或 MJCF；
从材料归纳的迁移动因排序是安装与启动成本、可调试性与源码透明度、许可简洁度，最后才是原始吞吐。

## 三、痛点分类与逐条论证（引擎、框架与内容层）

### 3.1 分类总览

每条痛点按"现象、根因、证据与数字、受影响框架、当前缓解、仍未解决"六个维度论证。平台与 benchmark
层的四条（P29–P32）放在第四节。

| 类别 | 编号 | 痛点 |
| --- | --- | --- |
| A 物理保真与动力学 | P1 | 接触与摩擦模型的结构性伪影 |
| A | P2 | 执行器、传动与硬件建模缺口 |
| A | P3 | 可变形体、流体与颗粒：可算但不可信 |
| A | P4 | 触觉与力传感仿真粗糙 |
| A | P5 | 域随机化的上限与参数辨识困难 |
| A | P6 | 可微仿真与学习型物理尚未成熟 |
| A | P7 | 物理保真度没有公认的度量 |
| B GPU 并行范式的代价 | P8 | 静默失败 |
| B | P9 | 确定性与可复现性有限 |
| B | P10 | 吞吐数字不可比、独立基准稀缺 |
| B | P11 | GPU 批量范式的能力边界 |
| C 渲染与传感器 | P12 | 写实批量渲染的吞吐与显存 |
| C | P13 | 视觉 sim-to-real gap |
| C | P14 | 传感器物理模型缺位 |
| C | P15 | 3DGS real2sim 与生成式重渲染的局限 |
| D 资产、场景、任务与数据 | P16 | sim-ready 资产稀缺与许可受限 |
| D | P17 | URDF、MJCF、USD 的转换损失 |
| D | P18 | 场景、任务、奖励自动生成的验证缺口 |
| D | P19 | 仿真内示教与运动数据的任务上限 |
| D | P20 | 仿真数据价值之争与成本不透明 |
| E 工程系统与工作流 | P21 | 安装负担与版本钉死 |
| E | P22 | 硬件与许可锁定 |
| E | P23 | API 换代税与"版本即隐变量" |
| E | P24 | 规模化、多 GPU 与云成本 |
| E | P25 | 调试、可观测性与契约类 bug |
| E | P26 | 碎片化与跨仿真器不可移植 |
| E | P27 | 部署工程与系统级仿真脱节 |
| E | P28 | 学习曲线与人才 |
| F 评测可信度 | P29 | 基准饱和、捷径与协议缺陷 |
| F | P30 | 仿真-真机相关性只在窄条件下成立 |
| F | P31 | 评测不可复现与碎片化 |
| F | P32 | 统计功效、治理与长期维护缺位 |

### 3.2 A 类：物理保真与动力学

#### P1 接触与摩擦模型的结构性伪影

| 维度 | 内容 |
| --- | --- |
| 现象 | 滑移、隔空作用力、穿透、静止抖动；误差集中在静摩擦、小间隙、薄壁或非凸几何、闭链这些操作任务最依赖的地方。按对静摩擦与亚毫米几何的依赖程度，任务难度排序为：行走，抓取，插孔与齿轮装配，螺纹旋拧与小物体手内操作〔推断〕 |
| 根因 | 每个主流引擎都为可解性或速度做了不同的折中。LCP 系（ODE、Bullet、PhysX、DART）把摩擦锥线性化为棱锥，摩擦各向异性；CCP 系（MuJoCo、Drake）放松互补条件，滑动时法向力在正间隙处起作用，作用距离约为 Δt·μ·‖c_T‖；RaiSim 违反最大耗散原理；逐接触 Gauss-Seidel（PGS、RaiSim）在强耦合病态问题上撞到迭代上限。SAP 的 gliding 被 Drake 作者自己描述为"does not go away as δt→0" |
| 证据与数字 | 接触模型对比论文结论：常见近似"can severely widen the reality gap"〔一手〕（[Le Lidec 等][lelidec]）。MuJoCo 文档自述：软模型"the only way to initiate slip is to generate some motion in the normal direction"，NoSlip 是"ad-hoc correction that can occasionally cause instabilities"〔一手〕（[MuJoCo Computation][mj-comp]）。PhysX 局限页：GPU 凸包上限 64 个顶点与面，凸分解与单凸包行为可不同〔一手〕（[Omni Physics limitations][physx-limits]）。装配任务真机成功率：IndustReal 83%–99%（600 次试验）〔摘要〕（[IndustReal][industreal]）；AutoMate 20 个装配体平均 86.5%，比仿真低约 4.2 点〔摘要〕（[AutoMate][automate]）；FORGE 每行 45 次真机试验，8 mm 插销 0.84、中齿轮 0.98、M16 螺母旋拧 0.69，IndustReal 基线为 0.82、0.87、0.36〔一手〕（[FORGE][forge]）。Isaac Lab 齿轮装配教程承认摩擦值与求解器参数"were determined through iterative visual comparison"〔一手〕（[gear assembly][il-gear]） |
| 受影响框架 | 全部。凸松弛伪影：MuJoCo、MJX、MuJoCo Warp、Drake；棱锥与截断迭代伪影：PhysX、Bullet、ODE；刚度与迭代耦合：XPBD、VBD |
| 当前缓解 | SDF 碰撞与基于 SDF 的奖励（IndustReal）；对控制器增益、动作尺度、力死区一并随机化（FORGE 随机化了增益 400–800、动作尺度 1.6–2.5 cm、力死区 0–5 N）；提高迭代数（官方示例从 4 提到 196，需 40 GB 以上显存）；每个求解器单独验证滑移、穿透与接触数；Newton 1.0 引入 SDF 碰撞与 hydroelastic 接触 |
| 仍未解决 | 没有在同一真实插接或抓取数据上对比 MuJoCo、PhysX TGS、Drake、XPBD、IPC 的基准；已发表的穿透数字因载荷与工况不同而不可比；成功管线里的摩擦系数是"让行为看起来对"的求解器有效参数而非材料属性，无法跨求解器、跨物体迁移；IPC 与 Affine Body Dynamics 到 2026 年底只有速度声明与集成，没有机器人 sim-to-real 证据 |

#### P2 执行器、传动与硬件建模缺口

| 维度 | 内容 |
| --- | --- |
| 现象 | 人形策略"定性上迁移成功，但力交互不对"；操作中 0.25 度的稳态偏差或几牛顿的力差就决定成败；动态动作数据采集会损坏硬件 |
| 根因 | 真实执行器是带相位滞后、死区、回差、迟滞的高阶系统，另有电力电子与通信延迟、电池压降（"rarely modeled"）、磨损与热效应〔一手〕（[Reality Gap 综述][reality-gap]）；并联连杆腿被建成串联树，丢失执行器惯量与阻尼的重新分配；腱绳与连杆传动的摩擦依赖状态与历史；多数灵巧手没有力矩传感，足式机器人常用的监督信号不可得 |
| 证据与数字 | ASAP（Unitree G1）：跨仿真器开环回放 1.0 s 的全局 MPJPE 从 80.8 mm 降到 37.9 mm（IsaacGym 到 IsaacSim）、82.5 到 36.9 mm（到 Genesis）；真机踢腿 61.2 到 50.2 mm、分布外动作 159 到 112 mm（约 18% 与 30%）。代价：真机只训练了 4 自由度踝关节的 delta 模型，完整 23 自由度需要"over 400 real-world motion clips"，"two Unitree G1 robots broke during data collection"〔一手〕（[ASAP][asap]）。论文结论中的"up to 52.7%"在已读表格中找不到对应数值，见 10.1。Contact-UAN：6.5 分钟真机行走数据、仅用本体感知，奔跑力矩降 20%、力跟踪误差降 43%〔一手〕（[Contact-UAN][contact-uan]）。闭链腿：仿真器侧归一化使 2 自由度台架的关节位置 RMSE 降 80.9%、力矩 RMSE 降 82.1%，行走 sim-to-real gap 从 17.3% 降到 9.9%〔一手〕（[S3N][s3n]）。UR10e 齿轮装配：阻抗控制器因静摩擦有约 0.25 度稳态偏差，对策是把关节摩擦随机化 0.3–0.7 Nm、增益随机化到 75%–150%；Flexiv Rizon 4s 不需要〔一手〕（[gear assembly][il-gear]）。字节 Seed 灵巧手：回差建成随机死区，手上没有关节力矩传感器，用归一化电机电流作力矩代理〔一手〕（[Seed 灵巧手][seed-hand]） |
| 受影响框架 | 与引擎无关的模型层问题，所有框架默认都把机器人当作直驱关节系统。Isaac Lab 的 PhysX 到 Newton 迁移指南点名 armature、逐关节力矩、刚度、阻尼、摩擦以及执行器与求解器速度上限的区分，是策略能否跨求解器存活的决定参数〔一手〕（[迁移指南][il-transfer]） |
| 当前缓解 | 两套配方并存：一是"精确建模加少量定向随机化"（BeyondMimic 称无需 real-to-sim 适配即可获得小 gap〔摘要〕（[BeyondMimic][beyondmimic]））；二是"在真机数据上拟合残差"（ASAP、Contact-UAN），所需数据已从动捕加数百段片段降到几分钟本体感知数据。另有学习型执行器网络〔回忆〕、Newton 1.7 的 GRU 神经执行器驱动、腱绳力 transformer 模型（单指验证，预测误差在最大电机力 3% 以内〔摘要〕（[腱绳模型][tendon]）） |
| 仍未解决 | 热效应"人人承认、几乎无人建模"，最强证据是损坏的机器人而不是模型；没有研究在真实操作任务上把执行器误差与接触误差分离；谐波减速器柔度与迟滞的建模误差没有量化来源 |

#### P3 可变形体、流体与颗粒：可算但不可信

| 维度 | 内容 |
| --- | --- |
| 现象 | GPU 上的求解器菜单已经很全（PhysX FEM、Newton VBD 与隐式 MPM、XPBD、GPU IPC），但官方定位普遍是实验性、非确定、对参数敏感，且基本没有对照真实世界验证；刚体与可变形体不能在同一求解器内大规模并行 |
| 根因 | PBD 系"does not simulate forces accurately, and system stiffness is tied to the time-step size"，参数辨识只能定性；质点弹簧参数与材料属性没有直接对应；FEM 参数有物理含义但难以实时〔一手〕（[可变形操作展望][deform-persp]）。多物理依赖求解器耦合，代理耦合"timestep- and ordering-sensitive"，ADMM 耦合支持的约束行更少，"Neither approach is uniformly more accurate"〔一手〕（[Coupled solvers][il-coupled]） |
| 证据与数字 | Isaac Lab 能力表：PhysX 布料与软体为"GPU, experimental"，Newton MPM 为实验性，MJWarp 与 Kamino 不支持任何可变形体〔一手〕（[solver differences][il-solverdiff]）。PhysX 可变形体与粒子：无接触报告、无静摩擦，粒子"can roll off flat surfaces ... because of solver ghost forces"，粒子布料计划弃用〔一手〕（[Omni Physics limitations][physx-limits]）。Newton 在 2026 下半年连续三个版本改动保真相关行为（见 2.3）。MPM 预设明确不是材料模型："A high-friction label is not a water-content model"〔一手〕（[MPM 调参][il-mpm]）。布料 real-to-sim 评测：引擎与辨识方法都"显著"影响操作表现，准静态拟合最好的 PINN 在动态场景受限〔一手，仅摘要无数字〕（[布料评测][fabric-r2s]）。更丰富的接触模型开销巨大：Newton 1.6.0 把 64 世界的 hydroelastic 负载缓冲从约 54.5 GiB 优化到 3.75 GB〔一手〕（[Newton releases][newton-rel]） |
| 受影响框架 | PhysX（实验性、不保证确定性）、Newton（VBD、MPM 实验性）、MuJoCo flex（部分组合不支持）、ManiSkill3（软体不批量）、MotrixSim 与 UniLab（只做刚体）；Genesis 的可变形与 MPM 求解器没有独立精度基准 |
| 当前缓解 | "机器人给 MJWarp、可变形体给 VBD"的代理耦合；GPU IPC（libuipc、IsaacIPC 预印本）；软体数字孪生加高斯泼溅做评测，三个任务相关系数 0.944、0.901、0.915，对比 Isaac Lab 基线的 0.237 与 0.649〔二手转述〕（[软体评测][soft-gs-eval]、[Bifrost][bifrost]） |
| 仍未解决 | 没有找到在 Newton、Genesis、FluidLab、SoftGym 中训练的流体、食物或颗粒操作的定量 sim-to-real 结果（可能受检索覆盖限制）；VBD、XPBD、FEM、IPC 在同一真实数据集上的精度对比缺失；带材料标注的大规模可变形数据集不存在；基准仍以仿真内结果为主 |

#### P4 触觉与力传感仿真粗糙

| 维度 | 内容 |
| --- | --- |
| 现象 | 触觉仿真器能渲染看似合理的图像，但剪切、黏滑与路径相关的弹性体形变是错的；主流栈里的量产触觉支持仍是罚函数式且只在 PhysX 上 |
| 根因 | "visual fidelity has outpaced dynamic fidelity for vision-based tactile sensors"：罚函数剪切只基于瞬时穿透与速度；FEM 准确但对大规模 RL 太贵；触觉仿真器建在刚体引擎的柔顺接触之上，继承其穿透与摩擦误差〔一手〕（[HydroShear][hydroshear]） |
| 证据与数字 | 只改接触物理模型，同一组任务的零样本真机成功率（120 次试验）：TacSL 触觉图像 34%、TacSL 剪切 58%、FOTS 34%、FOTS 重实现 61%、HydroShear 93%〔一手，自报〕（[HydroShear][hydroshear]）。Taccel（IPC 加 Affine Body Dynamics，H100）：低分辨率插孔 4,096 环境 915 FPS，但全手高分辨率触觉在 256 环境下只有 12.67 FPS（0.25 倍实时）；仿真训练的分类器仿真 86.5%、真机 70.94%〔一手，自报〕（[Taccel][taccel]）。字节 Seed：600 个虚拟 taxel 用线性弹簧近似，自述为"a geometric approximation"；但真机手内旋转仍依赖它，完整触觉 25.1 次连续成功，无触觉项 7.5，无任何接触感知 1.1〔一手〕（[Seed 灵巧手][seed-hand]）。113 篇灵巧操作论文中 8 篇用了手上触觉，多数只用二值接触〔一手〕（[灵巧操作综述][dex-survey]） |
| 受影响框架 | Isaac Lab：视触觉传感器基于 TacSL，"currently supports only the PhysX simulation backend"，示例针对已停产的 GelSight R1.5〔一手〕（[视触觉传感器][il-tactile]）；Newton：确定性模式下 MuJoCo Warp 触觉 kernel 无法编译；所有以柔顺接触为底的刚体引擎 |
| 当前缓解 | 两条路线：改进接触物理（HydroShear、基于 IPC 的 Taccel 与 Tac2Real、Newton 的 hydroelastic 接触），或把观测降到可仿真的形式（二值接触、穿透深度图）；多数真机部署用后者 |
| 仍未解决 | 曲面指尖、可变形物体、非光学传感器；触觉仿真器之间没有 sim-to-real 误差的横向基准；HydroShear 的数字没有独立复现；没有来源量化仿真与实测接触压力分布的差异 |

#### P5 域随机化的上限与参数辨识困难

| 维度 | 内容 |
| --- | --- |
| 现象 | 随机化范围越宽，策略越保守、越难学；分布要靠人工试错设计；对需要精确运动的任务不够 |
| 根因 | 同一仿真器内的随机化"usually preserves the engine's underlying transition model, leaving model-class mismatch unaddressed"〔摘要〕（[PolySim][polysim]）。域随机化对正确模型类内的参数不确定性最有效，对结构性错误（缺闭链、摩擦律不对）最弱，而 P1、P2 的最大缺口正是结构性的〔推断〕 |
| 证据与数字 | 预算研究（钟摆 sim-to-sim，两个未知参数）："broad randomization that contained the true system did not substitute for measurement"，作者自注这是良性可辨识工况〔一手〕（[预算研究][budget]）。FORGE：位置噪声超过 σ=2.5 mm 时训练"unstable"〔一手〕（[FORGE][forge]）。Isaac Lab 实践指南："Increasing randomization ranges makes it harder for the policy to learn"，只在实测有偏差处加随机化〔一手〕（[gear assembly][il-gear]）。GPU 侧限制：PhysX 的摩擦、质量、关节属性仍须走 CPU API；GPU 上运行时随机化物理材质会引入"determinacy and simulation issues"〔一手〕（[Isaac Lab 论文][il-paper]、[reproducibility][il-repro]） |
| 受影响框架 | 全部；Isaac Lab 与 ManiSkill 的部分物理参数须在仿真启动时固定 |
| 当前缓解 | 正在形成的共识配方：能测的先测（质量、增益、关节摩擦、延迟），测不了的拟合残差（传动、接触），只对剩余不确定性做窄随机化；自动范围选择（ADR）；在线适应（RMA）；跨多个仿真器训练（PolySim） |
| 仍未解决 | 没有在固定真实数据预算下对比域随机化、系统辨识、real2sim2real 的大规模真机研究；"先辨识优于随机化"的证据仍是小规模；接触丰富操作上的自适应随机化没有 2025–2026 年定量证据 |

#### P6 可微仿真与学习型物理尚未成熟

| 维度 | 内容 |
| --- | --- |
| 现象 | 可微仿真的真机成果只出现在动力学光滑或被简化的场合（无人机点质量、带专用接触模型的四足）；主流 GPU 引擎路线把可微边缘化；神经物理只有"机器人专用"或"残差"两种形态可信 |
| 根因 | 接触破坏梯度：硬接触梯度"biased, often yielding zero or misleading directions near discontinuities"，超过 16 步后梯度范数指数增长；提高接触刚度以求真实会让梯度失稳。每个真机成功案例都为了梯度改了物理，梯度友好的模型于是成为带自己 gap 的第二个仿真器〔推断〕。NeRD 类模型模仿解析仿真器，不加真实数据时上限就是那个仿真器 |
| 证据与数字 | ANYmal 可微仿真：SHAC 以高一个量级以上的样本效率追平 PPO（64 环境、每次迭代 2,048 样本，对 2,048 环境、49,152 样本），但单次迭代更慢（约 0.33 s 对 0.18 s）；软罚接触需要 0.0005 s 步长；执行器网络被换成简单 PD 才可微〔一手〕（[可微仿真行走][diffsim-loco]）。MuJoCo Warp"not currently differentiable"，MJX-Warp 近期无自动微分计划；Newton 1.5 至 1.8 的发布说明未提可微；Brax 物理与 Dojo 停更〔一手〕（[MJWarp 文档][mjwarp-docs]、[Newton releases][newton-rel]、[Brax][brax]）。FlashNeRD 自陈原 NeRD 相对被模仿的仿真器几乎没有加速、只在预定义点接触；新版称比优化后的 NeRD 快 55 倍、PPO 34 秒训出 ANYmal 策略，摘要没有真机结果〔一手，自报〕（[FlashNeRD][flashnerd]） |
| 受影响框架 | MuJoCo Warp、Newton（可微状态无来源）、MJX-JAX（仅小场景可用）、Brax、Dojo |
| 当前缓解 | 只在反向传播中加入"隔空接触力"项与自适应积分（DiffMJX〔摘要〕（[DiffMJX][diffmjx]））；按不连续检测切换的梯度估计器；残差模型把解析仿真器保留为先验 |
| 仍未解决 | 用解析梯度做接触丰富操作，在已找到的材料里没有真机结果；没有找到给出对真机接触 rollout 误差的"物理基础模型"；综述原话是"an open question remains as to how to best leverage differentiable simulation"（[Reality Gap 综述][reality-gap]） |

#### P7 物理保真度没有公认的度量

| 维度 | 内容 |
| --- | --- |
| 现象 | 2026 年的做法是拼凑：开环回放误差、仿真-真机成功率相关性、逐论文的真实数据拟合、sim-to-sim 迁移当健全性检查；论文普遍不报告求解器设置 |
| 根因 | 任务成功率相关性衡量的是"仿真器能否把策略排对序"，不是"物理对不对"，一个仿真器可以在抓放上相关性超过 0.95 而力是错的；每篇论文用自己的数据与指标〔推断〕 |
| 证据与数字 | Reality Gap 综述只列出 sim-to-real 相关系数与离线回放误差两种度量，没有点名任何物理保真基准，并称"it will be challenging to provide standardization across benchmarks"〔一手〕（[Reality Gap 综述][reality-gap]）。113 篇灵巧操作论文的审计：没有一篇报告抓握载荷下的指尖穿透深度；只有 70 篇写明试验次数；98 篇给出成功判据，"and no two state the same one"；36 篇没有说明用了哪个仿真器；Isaac Gym 占 35 篇〔一手〕（[灵巧操作综述][dex-survey]）。对照真实数据验证引擎的工作稀少且陈旧（2022 年的方块撞击与 Cassie 落地）〔一手，仅摘要〕（[Acosta 等][acosta]） |
| 受影响框架 | 全部 |
| 当前缓解 | 组件级对照硬件测量的验证（HydroShear 的逐 taxel RMSE、S3N 的关节、力矩与地面反力 RMSE）；开环回放（ASAP）；Isaac Lab 把 PhysX 与 Newton 互迁定位为测试"behavior, not identical trajectories"，并规定逐求解器的固定状态检查〔一手〕（[迁移指南][il-transfer]）；综述提出的报告协议（试验次数、可比的成功判据、求解器设置、载荷下穿透、跨引擎的逐手一致性套件） |
| 仍未解决 | 没有找到被社区接受的、带力真值的真实接触丰富轨迹数据集，也没有标准化组织的相关工作；sim-to-sim 一致成本低，但两个仿真器可以共享同一个结构性错误（例如串联树踝关节），它约束的是对单一引擎的过拟合而不是保真度 |

### 3.3 B 类：GPU 并行范式的代价

#### P8 静默失败

| 维度 | 内容 |
| --- | --- |
| 现象 | 训练或数据生成不报错地继续，但状态或观测是错的。这是 2026 年 GPU 并行仿真器最一致的痛点 |
| 根因 | GPU 吞吐靠固定大小缓冲、固定池与静态形状换来；容量被超出时的行为是丢弃、混叠或越界，而不是报错。批量仿真里坏状态稀疏且会传染，几千个环境里一个 NaN 或一次丢接触既难定位，又会经共享缓冲或求解器分区影响其他环境 |
| 证据与数字 | 至少七个独立机制有一手记录。其一，PhysX GPU articulation 求解器分区混叠：按分区的位域索引缺 stride，速度到 1e19 rad/s 后 NaN，"No error is reported"（[#8121][il-8121]）。其二，RTX 黑图：176 路相机 120 张全黑，仿真正常退出，官方文档确认"Simulation and training can continue with invalid observations"（[#8412][il-8412]、[Known Issues][il-known]）。其三，渲染分区上限 15,625，超出后共享分区（[Renderers][il-renderers]）。其四，MuJoCo Warp 缓冲溢出为未定义行为，NaN 持续传播（[MJWarp 文档][mjwarp-docs]）。其五，PhysX GPU 场景缓冲容量固定，超出时"can drop contacts"（[PhysX 调参][il-physx-tune]）。其六，reset 后传感器读数陈旧（[Known Issues][il-known]）。其七，基准本身被静默污染：release/3.0.0 的一个 bug 让 8,192 环境下相机停在世界原点，渲染步看起来是 12.6 ms 而不是约 140 ms，该配置的 FPS 被高报〔摘要〕（[PR #8760][il-pr8760]）。均为〔一手〕除注明者 |
| 受影响框架 | Isaac Lab（PhysX、RTX、OVRTX）、MuJoCo Warp 及其下游（Newton MJWarp、mjlab、Playground）、Newton VBD（软接触缓冲溢出时"missing contacts can defeat VBD's collision protection"）、Genesis（批渲染崩溃与显存错误属显式失败，不在此列） |
| 当前缓解 | Isaac Lab 在检测到分区混叠条件时打警告，workaround 是 `gpu_max_num_partitions=1`；OVRTX 侧 2026-11 落地把相机拆到多个 render product 的规避，维护者称"no longer reproduces on OVRTX"，已弃用的 Isaac RTX 上仍可复现；官方建议把 PhysX 警告"Treat ... as hard failures"、训练前"inspect images from all cameras"；mjlab 在 termination manager 监控 NaN/Inf、保留最近状态的滚动缓冲供回放、并报告是哪个 term 产生了非法值（[mjlab 论文][mjlab-paper]） |
| 仍未解决 | 没有通用的运行时守卫：黑图检查是人工步骤，"there is no universal camera-count limit"；MuJoCo Warp"does not automatically reset unstable worlds"；mjlab 自己仍有传感器 NaN 逃过 nan guard 的 issue（#520）；溢出、NaN、黑图的自动检测与跨版本物理回归测试目前仍靠用户自己搭〔推断〕 |

#### P9 确定性与可复现性有限

| 维度 | 内容 |
| --- | --- |
| 现象 | 同 seed 的两次运行、同一次运行里的并行环境、不同 GPU 型号之间，结果可以不同；这是"按仿真器分型"的系统性现象而非偶发 bug |
| 根因 | GPU 原子操作与并行归约使浮点累加顺序不定；迭代求解器因微小扰动走不同路径（接触排序、约束激活、提前终止）〔一手〕（[GPUSimBench][gpusimbench]） |
| 证据与数字 | GPUSimBench 在固定 seed、关闭任务随机化的斜面碰撞任务上把仿真器分为四型：Isaac Lab 与 ManiSkill 并行环境间发散但跨运行稳定（并行方差 4.21 cm 与 4.76 cm，run-to-run 0.00）；Genesis 与 MJX 两者皆为 0；Madrona 与 MuJoCo Warp 两者皆有（MuJoCo Warp 并行 4.55±1.39 cm、run-to-run 2.15±0.82 cm）；Playground 并行 0 但 run-to-run 1.39±0.47 cm〔一手〕（[GPUSimBench][gpusimbench]）。Isaac Lab 官方：同硬件同版本下刚体与关节结果一致，但跨硬件"can vary"，"PhysX does not guarantee determinism for any scene with non-rigid bodies"〔一手〕（[reproducibility][il-repro]）。渲染侧：未开 Warp 全局确定性时 tiled camera 可在相同仿真状态下"render a few pixels differently"〔一手〕（[reproducibility][il-repro]）。构建选项也改数值：Newton 1.8.0 为 VBD 默认开启 CUDA fast-math〔一手〕（[Newton releases][newton-rel]） |
| 受影响框架 | 见上分型；MuJoCo Warp 默认 float32 而 CPU MuJoCo 默认 float64 |
| 当前缓解 | 引擎级确定性模式：`NewtonCfg.deterministic_mode` 可设 `gpu_to_gpu` 或 `run_to_run`，支持 MJWarp（须关传感器）、XPBD、Featherstone；PhysX 与 OvPhysX 为 best-effort 的 enhanced determinism；`--deterministic` 配置 Torch 与渲染〔一手〕（[reproducibility][il-repro]） |
| 仍未解决 | 确定性模式"can increase memory use and reduce simulation performance"，具体开销无文档数值，且代价是传感器不可用；跨 GPU 型号、驱动、仿真器版本的可复现性在文献中基本空白（GPUSimBench 明确未测）；没有单精度与双精度对 RL 结果影响的对照研究；在未保证确定性的后端上做策略回归，阈值必须按 run-to-run 方差标定，否则产生假回归〔推断〕 |

#### P10 吞吐数字不可比、独立基准稀缺

| 维度 | 内容 |
| --- | --- |
| 现象 | 公开吞吐数字绝大多数由厂商或框架作者自测，对比对象、渲染方式、版本、FPS 定义各不相同 |
| 根因 | FPS 是接触数、迭代预算、碰撞特性、动作内容的函数；是否含学习时间、是否含渲染、机器人是否在动、substep 数、自碰撞开关都没有统一口径 |
| 证据与数字 | Genesis 事件：宣称 43M FPS，独立复测修正后 0.29M；开相机后从"430,000x real time"降到约 10 倍实时〔一手〕（[Stone Tao][stonetao]）。MJWarp 对 MJX 的倍数：RTX PRO 6000 Blackwell 上 252 倍（行走）与 475 倍（操作），此前 RTX 4090 上为 152 倍与 313 倍；博文不给基线配置、任务定义、绝对吞吐〔自报〕（[Newton 1.0 博客][newton-blog]、[Newton Beta 博客][newton-beta-blog]）。这组倍数比的是 MJX-JAX，而后者在多接触场景本就退化，不能外推为对 PhysX 的优势〔推断〕。ManiSkill3 对 Isaac Lab 的显存对比（3.5 GB 对 14.1 GB）基于 Isaac Lab v1.2.0、一个 Cartpole 任务、光栅化对光追，已过时且非同条件〔一手，自报〕（[ManiSkill3 论文][ms3-paper]）。MJX-Warp 官方吞吐表未注明硬件：纯 Warp Humanoid 3.35M SPS，强制每步重捕获 graph 时掉到 0.80M〔一手〕（[MJX 文档][mjx-docs]）。第三方博客："Isaac Lab、MuJoCo、Genesis 三个仓库没有任何一个发布覆盖三者的测量"〔二手〕（[Particula][particula]） |
| 受影响框架 | 全部 GPU 并行框架 |
| 当前缓解 | GPUSimBench 是本轮找到的最接近独立同硬件基准的工作：单台 RTX 5070（12 GB）、关渲染、dt=0.01 s，Franka 场景最大并行环境数与吞吐为 Genesis 2^17、约 11.12M FPS，Isaac Lab 2^15、约 1.85M，ManiSkill 2^15、约 149k，MJX 2^19、约 1.91M，MuJoCo Warp 2^19、约 3.54M；自由落体场景排序完全不同（Isaac Lab 2^12、约 472k，MuJoCo Warp 2^11、约 166k，Genesis 2^11、约 22k，MJX 2^9、约 5.3k）〔一手；数字经抓取工具从表格换算，需对照原文〕（[GPUSimBench][gpusimbench]）。MuJoCo 维护持续基准 mjbench；灵巧操作综述建议论文报告后端与求解器、环境数、GPU、物理与控制步长、迭代预算 |
| 仍未解决 | GPUSimBench 只有一台 GPU、不含渲染，作者承认结果"may change across different GPUs, drivers, and simulator versions"；没有找到 MJWarp 对 PhysX、Newton 对 Genesis 1.x 在带渲染负载下的独立数字；同一仿真器在两类场景间的并行上限可差 2^8 倍以上（MJX 的 2^9 对 2^19），任何"X 万 FPS"都必须连同场景一起读 |

#### P11 GPU 批量范式的能力边界

| 维度 | 内容 |
| --- | --- |
| 现象 | 一批功能在 GPU 批量路径上缺失、退化或只能回落 CPU：大型单一机构、连续碰撞检测、部分参数随机化、表面吸盘、软体批量并行 |
| 根因 | GPU kernel"most effective for regular, dense, and statically shaped execution"，动态接触与约束处理"increase backend engineering pressure"〔一手〕（[UniLab 论文][unilab]）；保真度成本对接触丰富度超线性，迭代数、接触缓冲、确定性排序都随最大接触数增长 |
| 证据与数字 | MuJoCo Warp 对超过约 60 自由度的单连通机构性能仍是"active priority"；PhysX GPU 在超过 64 link 的 articulation 上有数据损坏 bug；PhysX CCD 不支持 GPU 动力学；MuJoCo 4.0 的 speculative contacts 只在 CPU；surface gripper 任务必须 `--device cpu`；ManiSkill3 软体环境不批量；Isaac Lab 齿轮装配文档称把位置迭代从 4 提到 196 需要"RTX PRO 6000 with 40GB+ VRAM"，默认训练只用 256 个环境。均为〔一手〕（[MJWarp 文档][mjwarp-docs]、[#8121][il-8121]、[solver differences][il-solverdiff]、[4.0 公告][mj4]、[Known Issues][il-known]、[ManiSkill3 论文][ms3-paper]、[gear assembly][il-gear]） |
| 受影响框架 | PhysX/Isaac Lab、MuJoCo Warp 及下游、ManiSkill3 |
| 当前缓解 | 面向接触丰富 RL 的专用求解器（Newton SolverSteel，实验性）；Skild 在 GPU 机柜装配上用 SDF 碰撞与 hydroelastic 接触并绕开 MJWarp 原生管线〔自报〕（[Newton 1.0 博客][newton-blog]）；CPU 仿真加 GPU 学习的异构架构（UniLab 自报端到端训练效率提升 3–10 倍，但同步 PPO 下与 GPU 常驻的 mjlab 相当，120.5 分钟对 111.4 分钟；作者含引擎相关方，需独立复现）〔一手，自报〕（[UniLab 论文][unilab]） |
| 仍未解决 | 没有一个框架同时满足"pip 可装、任意 GPU、写实批量渲染、刚柔耦合、可微、确定性"，每个框架至少在其中两项上明确放弃或处于实验状态〔推断〕；异构场景受"按最坏环境定容量"约束的开销没有来源测量 |

### 3.4 C 类：渲染与传感器

#### P12 写实批量渲染的吞吐与显存

| 维度 | 内容 |
| --- | --- |
| 现象 | 渲染已分化为两级：便宜的直接光照批渲染器（Newton Warp、MJWarp 渲染器、Madrona、SAPIEN 光栅化）在 64–128 像素、单相机下可到 10^5 env-steps/s；写实路径（路径追踪、高分辨率、多相机）慢 1–3 个量级且受显存约束 |
| 根因 | 路径追踪采样缓冲随"相机数乘分辨率乘 spp"增长并撞上 Vulkan 缓冲范围上限；按环境的 render product 不可扩展；瓦片后处理与 DLSS 去噪在低分辨率下产生拖影；像素 RL 的瓶颈正在从渲染器转向学习器（CNN 更新与图像回放存储） |
| 证据与数字 | Isaac Lab 3.0 厂商基准（2026-10-12，单张 RTX PRO 6000 Blackwell 95 GB，8,192 环境）：Cartpole-Camera 上 Newton 加 Newton Warp 为 152k 总 FPS、604k 采集 FPS、57 GB 显存，PhysX 加 Isaac RTX Minimal 为 66k、99k、64 GB；KukaAllegro 单路 64×64 相机为 116k、206k、13.6 GB 对 28k、31k、24.2 GB。这组对比用的是 RTX Minimal 模式，即已发布的相机基准不覆盖路径追踪写实模式；文件自注"dirty working tree reported"〔一手，自报〕（[基准 CSV][il-bench-csv]、[Renderers][il-renderers]）。Isaac Lab 论文：USD-Camera 在 96 GB 显卡上超过 48 路即 OOM〔一手，自报〕（[Isaac Lab 论文][il-paper]）。VIRAL：学生蒸馏用了 64 张 GPU、65,535 环境、108×192 RGB，"low-compute regimes often fail"〔一手，自报〕（[VIRAL][viral]）。RTX 文档：默认 DLSS 去噪"may result in renders of lower quality"，建议每瓦片至少 100×100；时域抗锯齿会"inject prior-frame information into the current image"〔一手〕（[配置渲染][il-render-cfg]、[Renderers][il-renderers]）。Playground：A100 上 Franka 像素任务 37,000 steps/s（64×64）；PPO 的时间里物理加渲染加推理只占约 9%（Cartpole）与 43%（Franka）〔一手，自报〕（[Playground 论文][pg-paper]）。独立观点："光追写实渲染在任何仿真器上都只有约 10–100 FPS"（2024-12）〔一手〕（[Stone Tao][stonetao]） |
| 受影响框架 | Isaac Lab（Isaac RTX、OVRTX）、ManiSkill3（并行渲染仅光栅化）、MuJoCo Warp（低保真且无路线图）、mjlab（写实渲染出范围）、Genesis（批渲染器阴影只来自第一个光源〔摘要〕） |
| 当前缓解 | 两级架构本身；无 Kit 的 OVRTX wheel；Newton Warp 渲染器不走 Vulkan、不受约 4 GiB 限制；Tiled-Camera；批量 3DGS 渲染器（GaussGym 在一张 RTX 4090 上 4,096 环境、640×480，但相机只有 10 Hz 更新；GS-Playground 2,048 环境 640×480 合计约 10^4 FPS）〔一手，自报〕（[GaussGym][gaussgym]、[GS-Playground][gsplayground]） |
| 仍未解决 | 没有找到瓦片模式下 RTX 实时路径追踪在 VLA 分辨率（224–640 像素、每环境 2–3 路）的公开 FPS，也没有按分辨率与相机数列出的每环境显存表；没有跨栈的独立同条件渲染基准；批渲染器里的运动模糊与卷帘快门没有任何文档；同一厂商表里渲染器切换同时换了物理后端，无法做渲染器单因素归因 |

#### P13 视觉 sim-to-real gap

| 维度 | 内容 |
| --- | --- |
| 现象 | 没有任何来源宣称视觉 sim-to-real 已解决。共识是"对刚体、范围明确的任务，靠大量随机化、标定与算力可行；对通用操作、可变形体与可信的仿真评测仍开放" |
| 根因 | 残余差距看起来是"与真实相机成像分布的匹配"（ISP、光照、背景统计），而不是光传输精度本身〔推断〕；RGB 仿真普遍省略镜头眩光、色差、飞点与卷帘快门，环境资产分辨率低、缺 HDRI 背景、材质通用〔一手〕（[Reality Gap 综述][reality-gap]） |
| 证据与数字 | VLA sim-to-real 实证研究（一万次以上真机试验，5 个任务，零样本）：干净仿真微调约 7% 真机成功率；只随机化单一因素时，桌面高度约 27%、相机位姿约 21%、背景约 15%、光照约 13%、干扰物约 8%，全部一起约 38%（逐因素均值由抓取工具从分任务表计算，引用前需核对）；原文结论"Spatial randomization is the primary driver"，写实度的提升"becomes marginal beyond the medium setting"；仿真内 RL 微调带来最大跃升，5.6% 到 33.4% 再到 42.8%〔一手〕（[VLA 实证研究][grounding-vla]）。Co-training：仿真相机视角未对齐使成功率 67% 降到 56%、95% 降到 70%；Vid2Vid 增强仿真渲染只带来 5%–10% 平均增益〔一手〕（[Sim-and-Real Co-Training][cotrain]）。VIRAL 消融：去掉全部视觉随机化，归一化成功率降到 0.649〔一手，自报〕（[VIRAL][viral]）。PolaRiS："visual mismatch is indeed the dominant source of error"，"lighting variations and missing inter-object shadows"是主要残差〔一手〕（[PolaRiS][polaris]）。反方向的作者自测：RoboRender 用视频模型重渲染仿真轨迹，真机平均 71%，对比仿真加视觉域随机化约 20%、原始仿真渲染约 10%〔仅摘要，自报〕（[RoboRender][roborender]）；GS-Playground 的 3DGS 渲染 18/20，对比方渲染各 0/20（对比方配置由作者搭建，样本小）〔一手，自报〕（[GS-Playground][gsplayground]） |
| 受影响框架 | 全部以 RGB 为观测的管线；低保真批渲染器在"几何加外观随机化"路线下仍可用（Playground 用 64×64 低保真渲染做到 12/12 真机抓方块，但动作空间受限于平面任务） |
| 当前缓解 | 三个阵营加一个务实立场：随机化加规模（VIRAL、Playground）；匹配现实（3DGS real2sim）；生成现实（Cosmos Transfer、RoboRender）；以及用少量真实数据 co-training 把问题绕开（仿真占比约 99% 时仍有效） |
| 仍未解决 | 纯仿真训练的通用或 VLA 策略零样本绝对成功率仍只有 35%–43%（两项 2026 年较大规模研究）〔一手与摘要〕（[VLA 实证研究][grounding-vla]、[纯仿真 WAM][sim-only-wam]）；没有研究单独隔离运动模糊、曝光、卷帘快门、镜头畸变的真机效应量；多数强结论来自每条件 10–30 次试验的作者自测，20 次试验下约 80% 成功率的 95% Wilson 区间约为正负 17 点（[Bifrost][bifrost]） |

#### P14 传感器物理模型缺位

| 维度 | 内容 |
| --- | --- |
| 现象 | 理想几何输出（深度、射线投射 LiDAR、接触力）便宜且可批量；真实传感器物理（主动立体匹配伪影、LiDAR 运动畸变与材质响应、雷达多普勒、事件相机时序、弹性体触觉成像）要么昂贵、要么不能批量、要么用临时噪声增强代替 |
| 根因 | "几何模型"与"物理模型"之间有成本悬崖，后者慢 1–3 个量级或没有瓦片形态；从业者用理想信号加手工破坏（dropout、边缘噪声、遮挡）训练并报告成功，于是没有动力去建忠实的传感器模型〔推断〕 |
| 证据与数字 | 综述：真实传感器噪声"complex, non-Gaussian, state-dependent, temporally correlated"，而"Many simulators use simple Gaussian noise models with fixed variance"〔一手〕（[Reality Gap 综述][reality-gap]）。RTX 传感器：Motion BVH 默认关闭，但 LiDAR 运动补偿需要它，雷达没有它"cannot be modeled correctly"，开启后"substantially raises rendering time and VRAM use for all sensors"〔一手〕（[RTX Sensors 文档][is-rtx-sensors]）。Isaac Lab 论文：RTX LiDAR 与雷达"tiled integration is not yet available"；批量替代是 Warp RayCaster，"all rays are computed at a single time instant"〔一手〕（[Isaac Lab 论文][il-paper]）。Isaac Lab 3.x 的 IMU、joint wrench、ray caster 概念页里没有噪声、偏置或漂移参数〔一手，本地检索〕（[Sensors][il-sensors]）。事件相机：EVIS 引用的证据称，用粗糙仿真事件训练的检测器只有忠实仿真事件训练者约 7% 的性能〔仅摘要〕（[EVIS][evis]）。其他框架：gz-sim 的 Ray、RFID、Sonar 尚不可用；2025 综述标 MuJoCo 为"Camera, no LiDAR"，Genesis 传感器 Limited |
| 受影响框架 | Isaac Sim 与 Isaac Lab（RTX 传感器需 RT 核心、不可瓦片化）、MuJoCo 系、Genesis、gz-sim |
| 当前缓解 | 观测级噪声项与手工破坏；Isaac Lab 的 PPISP 相机 ISP 模块（一个批次共用一份静态配置）；EVIS 等基于运动矢量与深度的事件仿真；把 ISP 感知的光度增强当一等因素（SimWeaver 称 5 个可变形任务零样本平均 91%〔仅摘要，自报〕（[SimWeaver][simweaver]）） |
| 仍未解决 | 没有批量 RTX LiDAR 与雷达的吞吐数字；没有 2025–2026 来源量化 IMU 或力/力矩的 sim-to-real 差距；感知栈（而非端到端策略）的评测缺少合适的仿真；时域重建（DLSS、TAA）与主动照明传感器、事件仿真相互干扰 |

#### P15 3DGS real2sim 与生成式重渲染的局限

| 维度 | 内容 |
| --- | --- |
| 现象 | 3DGS real2sim 是 2025–2026 年缩小外观差距的主流方法：几分钟采集、一小时内建场景、桌面任务零样本 58%–90%；但烘焙光照、只支持刚体、碰撞几何与物理参数另行获取、与主流仿真器的集成粗糙。生成式重渲染增益大但结果互相冲突 |
| 根因 | 表示割裂：高斯负责像素，网格负责碰撞，质量与摩擦手设或随机化，视觉真实与物理真实由不同步的管线产生；3DGS 的渲染模型不支持重光照，动态物体移动后丢失阴影与反射。视频模型的失败模式是多视角与几何不一致、动作标签失真 |
| 证据与数字 | 能力：SplatSim 零样本 86.25% 对真实数据训练的 97.5%〔摘要〕（[SplatSim][splatsim]）；PolaRiS 采集 2–5 分钟、RTX 4090 重建约 30 分钟、人工少于 20 分钟〔一手〕（[PolaRiS][polaris]）。局限：GS-Playground 自述质量、摩擦、惯量"not estimated from images"，透明与高反射物体仍困难〔一手〕（[GS-Playground][gsplayground]）。Isaac 集成：NuRec 数据集卡片承认快速运动时"white speckles"、RTX 高斯排序问题导致"dark or gray patches"〔一手〕（[NuRec 数据集卡片][nurec-card]）；Isaac Lab 多环境渲染高斯场景时"each environment holds its own copy of the scene ... environments are rendered one after another"〔一手〕（[配置渲染][il-render-cfg]）。重建配方影响评测效度：精细重建 r=0.90，默认配方 r=0.51，但差值置信区间含零且多因素同时改变〔一手〕（[Kaedim 预印本][kaedim]）。生成式：Cosmos-Transfer2.5 增强使 Diffusion Policy 从 1/30 升到 24/30〔一手，自报〕（[Cosmos 2.5][cosmos25]）；RoboVIP 在自己的多视角设置里报告相反结果，加 Cosmos-Transfer2.5 后降到 3/10〔摘要，列名未核〕（[RoboVIP][robovip]）；跨视角几何不一致使成功率降 3.30 个百分点，外观不一致影响很小〔仅摘要〕（[多视角增强研究][multiview-aug]） |
| 受影响框架 | Isaac Sim 与 Isaac Lab（NuRec 与 ParticleField 两条路径并存）、Newton（经自定义渲染 kernel 支持高斯）、MuJoCo 系（DISCOVERSE、GS-Playground 为独立栈） |
| 当前缓解 | "高斯出像素、网格出物理"的混合；图像增强或生成式重光照（DISCOVERSE 加增强后 62.7% 到 84.0%〔摘要，自报〕（[DISCOVERSE][discoverse-doc]））；以深度与机器人掩码为条件的生成，保住几何与动作标签；对重建场景做验证（YUBI-Real2Sim） |
| 仍未解决 | 可重光照的 3DGS；关节体与物理属性从视频辨识；生成式路线没有幻觉率、没有每条轨迹的推理成本、没有独立复现；综述指出相关论文"none were re-measured"计算成本〔一手，部分阅读〕（[生成式渲染综述][genrender-survey]） |

### 3.5 D 类：资产、场景、任务与数据

#### P16 sim-ready 资产稀缺与许可受限

| 维度 | 内容 |
| --- | --- |
| 现象 | 几何资产千万级，带物理或运动学标注的只有千到万级；铰接体与可变形体最缺；质量最好的库许可最紧 |
| 根因 | 大型语料"trade physical annotations for geometric diversity"；多数生成器优化视觉指标，"without awareness that outputs will undergo rigid-body simulation"；从观测推断物理属性"inherently ambiguous" |
| 证据与数字 | 综述 Table V：Objaverse-XL 10.2M+（无物理、无运动学）、Objaverse 800K+、PartNet-Mobility 2,346 物体 46 类（无物理、有运动学）、GAPartNet 1,166、AKB-48 2,037、PhysXNet 26K（物理加运动学）〔一手〕（[3D 生成综述][3dgen-survey]）。基准的资产来源：RoboTwin 2.0 的 731 个物体中 534 个自建、153 个来自 Objaverse、仅 44 个铰接体来自 PartNet-Mobility；RoboCasa365 的新物体"sourced from artists"，未披露工时与成本〔一手〕（[RoboTwin 2.0][robotwin2]、[RoboCasa365][robocasa365]）。许可：Lightwheel 开源 SimReady 仓库 259 个资产为 CC BY-NC 4.0；OmniGibson 用加密 USD 加载 BEHAVIOR-1K 资产并要求接受单独的数据许可〔一手〕（[Lightwheel 资产][lw-assets]、[OmniGibson 资产工具][og-assets]）；NVIDIA 资产受 Isaac Sim 附加许可约束（见 P22）。成本：厂商 ArtLabs 估算手工 sim-ready 资产约 4 工时、约 370 美元一个〔摘要，厂商，有商业利益〕（[ArtLabs][artlabs]） |
| 受影响框架 | 全部；USD 系（Isaac）与 MJCF 系（MuJoCo）各自一套资产栈，光轮的 SimReady 资产需同时提供两种格式 |
| 当前缓解 | 单图直出 URDF 或 XML 的生成方法（PhysX-Anything、PhysX-Omni，指标为作者自述）；程序化铰接体（Infinigen-Sim）；仿真闭环精修；经系统辨识标定的小型高质量库（ArtVIP，206 个铰接体〔摘要〕（[ArtVIP][artvip]））；Lightwheel 加入 Newton 定义 SimReady 标准 |
| 仍未解决 | 没有公认的"sim-ready 率"基准，论文与厂商的可用性主张无法横比；外观指标"correlate weakly with physical fidelity and stable grasping"；没有公开资产缺陷率（穿模、非 watertight、惯量错误）的独立统计；带材料标注的大规模可变形数据集缺失 |

#### P17 URDF、MJCF、USD 的转换损失

| 维度 | 内容 |
| --- | --- |
| 现象 | 三大格式语义不等价，转换必然有损；UsdPhysics 基础 schema 表达不了求解器特有属性，于是 PhysX schema、MjcPhysics、Newton schema 三套扩展并存 |
| 根因 | 损失集中在三类：求解器特有语义（接触 margin 与 gap、执行器模型、隐式阻尼）；组合与继承结构被烘焙，失去可编辑性；读取端实现不一致，同一份合法 USD 在不同版本读出不同结果。第三类最隐蔽〔推断〕 |
| 证据与数字 | 官方 mujoco-usd-converter 的 CHANGELOG 自述："a perfect round-trip of MJCF XML is not expected"；`contype` 与 `conaffinity` 碰撞过滤未实现；椭球、高度场、SDF 不支持；传感器、相机、灯光、flex 不转换；MjcPhysics 没有 `pid`、`dcmotor`、`so3` 增益类型的 token，这些执行器被跳过；"USD cannot express a massless body"；Newton 1.7 与 MuJoCo USD decoder 读铰链角的方式与更早的 Newton 版本不同；曾有"Rotations below about 0.03 degrees were authored as identity"的精度 bug；MuJoCo 多个版本的变化多次迫使转换器钉版本〔一手〕（[mujoco-usd-converter CHANGELOG][mjusd-changelog]）。URDF 表达力：不原生支持闭环，用户以 mimic joint 变通，论坛报告夹爪抖动、解体与导出失败〔一手〕（[论坛：mimic 关节][nv-forum-mimic]）。Newton issue：#980 由 Menagerie 转换的 Franka FR3 USD 无法加载（[Newton issues][newton-issues]） |
| 受影响框架 | Isaac Sim 与 Isaac Lab（USD）、Newton（schema resolver）、MuJoCo（MJCF 与 USD decoder）、所有跨格式迁移的下游 |
| 当前缓解 | "一份 USD、多求解器层"：Isaac Sim 的 URDF importer 一次写出 physics、PhysX、MuJoCo 三个独立层；Newton 的 schema resolver 把求解器属性重映射到内部表示〔摘要〕（[Newton USD 解析][newton-usd-parse]）；AOUSD Physics WG 在裁定语义细节并提议加入可变形体 schema；Open Robotics 的 REP 0158 草案定义机器人资产的 OpenUSD 约定 |
| 仍未解决 | 多求解器层把一致性责任从格式推给了每个资产作者与每个 importer 版本；厂商扩展 schema 是否进入正式标准化，本轮没有证据；REP 0158 自注物理与机器人规范仍在形式化 |

#### P18 场景、任务、奖励自动生成的验证缺口

| 维度 | 内容 |
| --- | --- |
| 现象 | 场景生成已从"布局合理"推进到"物理稳定可交互"，LLM 写奖励与任务代码能跑通单技能；但"一句话生成任务、奖励与技能"的全自动链路仍卡在验证上 |
| 根因 | "plausibility alone does not ensure embodied executability"；结构驱动方法的多样性"is ultimately bounded by asset coverage"；纠错质量取决于评估器可靠性，而 VLM 评估器并不可靠 |
| 证据与数字 | 场景：SceneSmith 物体间碰撞低于 2%、96% 物体物理稳定〔摘要，自报〕（[SceneSmith][scenesmith]）；综述指出 agentic 管线"incur substantial computational overhead"且"few works report generation cost or throughput"〔一手〕（[3D 生成综述][3dgen-survey]）。多样性回报不单调：RoboCasa365 预训练场景数 5、25、2,500 时零样本成功率 29.6、39.6、44.7（仿真内）；MolmoBot 用 94k 以上程序化环境，自述环境多样性对抓取任务无帮助〔一手〕（[RoboCasa365][robocasa365]、[MolmoBot][molmobot]）。任务与奖励：RoboTwin 2.0 的代码生成 agent 在 10 个任务上平均成功率 62.1% 到 71.3%，其 VLM 观察者准确率 43.1%、精确率 20.8%〔一手〕（[RoboTwin 2.0][robotwin2]）；Eureka 式奖励可达成任务成功却诱导错位行为〔摘要〕（[RDA][rda]）。长时程：BEHAVIOR Challenge 2025 冠军 Q-score 约 0.26；RoboCasa365 上 GR00T N1.5 在原子、已见组合、未见组合任务为 43.0、9.6、4.4〔摘要与一手〕（[BEHAVIOR 榜单][behavior-lb]、[RoboCasa365][robocasa365]）。基准构建综述："没有被广泛采用的框架来验证"生成的场景或演示〔一手〕（[基准构建综述][bench-survey]） |
| 受影响框架 | 全部生成式管线；Genesis 的"生成式框架"在 2024-12 至 2025 初的资料里未随引擎发布，2026 年状态未找到一手更新 |
| 当前缓解 | 仿真器内的程序化谓词（BDDL 式）兜底成功判定；分层生成（先粗布局，再只对任务关键区域精修）；用学习的 critic 代替每步全物理验证；有物理引擎兜底的闭环（生成 3D 世界加仿真内 RL，真机 21.7% 到 75%〔仅摘要，自报〕（[生成式 3D 世界 RL][gen3d-rl]）） |
| 仍未解决 | 没有独立第三方对场景生成器"可直接用于策略训练的比例"的横评；每场景成本与吞吐基本空白；数字表亲优于数字孪生（90% 对 25%）只有 2024 年单篇作者自报〔摘要〕（[ACDC][acdc]） |

#### P19 仿真内示教与运动数据的任务上限

| 维度 | 内容 |
| --- | --- |
| 现象 | 三条路线并行：仿真遥操作（数百小时级）、MimicGen 系 100 倍扩增、规划或脚本专家（吞吐最高）。吞吐排序与可覆盖的任务复杂度排序正好相反，共同上限是任务类型几乎都是准静态刚体抓放与开关 |
| 根因 | MimicGen 的结构性假设：每个子任务只相对一个参考物体、片段间线性插值、只在准静态任务验证〔摘要，较旧〕（[MimicGen][mimicgen]）；脚本专家依赖抓取采样与规划，排除接触丰富与可变形；XR 遥操作是单环境、低延迟、立体高分辨率负载，与批量训练相反；人体动捕重定向的伪影被留给 RL 跟踪策略"自行修正" |
| 证据与数字 | RoboCasa365：人类示教 612 小时、55k 条；MimicGen 每任务 100 条种子扩到 10k 条，合成示教"vary in quality"，全量加入并不优于仅用人类数据〔一手〕（[RoboCasa365][robocasa365]）。MolmoBot：1.8M 条脚本专家轨迹，约 1,024 episodes 每 GPU 小时，但排除插入、可变形与流体〔一手，自报〕（[MolmoBot][molmobot]）。GraspVLA：10 亿帧、160 张 RTX 4090 跑 10 天，作者估算约 5,000 美元〔一手，自报成本〕（[GraspVLA][graspvla]）。XR 遥操作门槛：Isaac Lab 文档要求 Threadripper 7960x 级 CPU 与 RTX PRO 6000 或 RTX 5090 级 GPU 才能在 120 Hz 物理下维持 45 FPS，即 90 Hz 头显的一半；Pink IK 与 CPU 侧物理受单线程限制〔一手〕（[CloudXR 遥操作][il-cloudxr]）。重定向：纯数据预处理的方法非穿透 100% 但非悬空仅 14.7%，另一方法相反（非悬空 96.4%、非穿透 14.9%）〔摘要，单论文单机型〕（[PHUMA][phuma]） |
| 受影响框架 | robosuite 与 RoboCasa（MuJoCo，CPU 物理约实时、只能异步并行）、Isaac Lab Mimic、所有人形运动跟踪管线 |
| 当前缓解 | 放松 MimicGen 假设的后继（DexMimicGen、SkillGen）；在重定向上游修伪影（GMR、PHUMA、OmniRetarget）；生成式数据源（视频世界模型的"神经轨迹"） |
| 仍未解决 | 没有端到端的遥操作延迟数字，也没有研究遥操作渲染帧率对示教质量的影响；没有统一的重定向质量基准；仿真遥操作对真机遥操作的单位成本没有同口径对比；Genesis 无演示生成工具〔二手〕 |

#### P20 仿真数据价值之争与成本不透明

| 维度 | 内容 |
| --- | --- |
| 现象 | 证据分三层：仿真加真实联合训练稳定带来约 18 到 38 个百分点的真机提升；纯仿真预训练在抓取、抓放、开门上可零样本迁移；但握有真机车队的一方认为仿真只能作辅助。头部实验室的数据配方里仿真已从主要数据源退为关键配角 |
| 根因 | 正面证据全部集中在"几何主导"任务，质疑方质疑的是接触丰富、可变形、长时程任务与"人为设计环境"的可扩展性，而这些恰是正面论文在局限中主动排除的范围；立场与商业位置高度相关〔推断〕 |
| 证据与数字 | Co-training：6 个真机任务平均成功率 Real 45.3，加数字表亲数据 81.1，再加任务无关的先验仿真数据 83.2，摘要所称"平均 38%"是百分点增益（37.9）而非相对提升；仿真占比 99% 最优，到 99.5% 以上下降〔一手〕（[Sim-and-Real Co-Training][cotrain]）。RoboCasa365：4 个真机任务 61.8 到 79.8〔一手，自报〕（[RoboCasa365][robocasa365]）。纯仿真：GraspVLA 真机零样本抓取 93.3%〔一手，自报〕（[GraspVLA][graspvla]）；MolmoBot 桌面抓放 79.2%，π0.5 零样本基线表格为 31.3%、摘要写 39.2%，两处不一致，见 10.1〔一手〕（[MolmoBot][molmobot]）。质疑方：Levine 称替代数据把解限制在替代域与真实域的狭窄"交集"里〔一手〕（[Sporks of AGI][levine-sporks]）；Generalist 称 GEN-0 在 27 万小时真机数据上训练〔摘要，厂商〕（[Generalist][gen0]）；Goldberg 称操作上仿真训练的机器人"often fail when deployed in the real world"〔摘要〕（[Goldberg][goldberg]）。数据配方：GR00T 2 的人类第一视角视频 402,730 小时对机器人遥操作 23,500 小时，仿真无小时数；同时加入仿真数据使 G1 分布外成功率从 6.7% 升到 63.3%〔自报〕（[GR00T 2][gr00t2]）。成本：真机遥操作约 118–340 美元每小时（美国厂商口径）或 500–1,000 元每小时（中国市场价），仿真合成约 20–50 元每小时〔摘要与二手〕（[SVRC][svrc]、[虎嗅][huxiu-data1]） |
| 受影响框架 | 与具体框架无关，影响的是"仿真平台应优先服务哪类负载"的判断 |
| 当前缓解 | 数据金字塔式混合（网络与人类视频在底层、合成数据在中层、真机数据在顶层）；把仿真集中用于全身控制、分布外补强、RL 后训练与评测筛选 |
| 仍未解决 | 没有任何一项研究在同等成本下对比仿真数据与真机数据对策略性能的边际贡献；各家"仿真占比"基本不公开，任何"X% 合成数据"的说法都缺少可核实来源；成本数字几乎全部来自厂商或二手媒体，且不含资产、场景、任务的一次性工程成本 |

### 3.6 E 类：工程系统与工作流

#### P21 安装负担与版本钉死

| 维度 | 内容 |
| --- | --- |
| 现象 | "安装重、依赖钉得死"仍是 Isaac Sim 路线的头号入门障碍；默认路径在 2026 年变轻，但版本窗口变窄 |
| 根因 | Kit 运行时加 RTX 加 GLIBC 的重依赖；GPU 栈对驱动、CUDA、Python 的精确绑定；多个可选 extra 之间的依赖冲突 |
| 证据与数字 | Isaac Lab 3.0：只支持 Python 3.12；默认 CUDA 13 栈；驱动 `595.58.03`（Linux x86_64）、`580.159`（aarch64）、`595.97`（Windows）；可选 Isaac Sim extra 的 wheel 需要 GLIBC 2.35 以上、16 GB VRAM 与受支持的 RTX GPU；`uv` 是唯一支持的安装方式；`teleop` extra 不能与 `mimic` 或 `all` 同装；Windows 需手动开启长路径；DGX Spark 上 SkillGen、XR 遥操作、livestream 等"not currently supported or validated"〔一手〕（[Installation][il-install]、[Migrating][il-migrating]）。论坛安装帖：Rocky Linux 9 上用用户态 glibc 2.35 仍无法启动 Isaac Sim 5.1.0；RTX 5090 加 580-open 驱动启动崩溃；DGX Spark 上 RTX 初始化崩溃〔摘要，未逐帖打开〕（[Rocky 9][nv-forum-rocky]、[RTX 5090][nv-forum-5090]、[DGX Spark][nv-forum-spark]）。Isaac Lab 最热 issue 集中在安装与驱动（见 2.2）。Gazebo Classic EOL 叠加 Ubuntu Focal 与 ROS 1 Noetic 的 EOL〔摘要〕（[Gazebo EOL][gz-eol2]） |
| 受影响框架 | Isaac Sim、Isaac Lab（Isaac Sim extra 路径）、ManiSkill（Vulkan 与无头配置）、Gazebo 迁移用户、Webots（arm64） |
| 当前缓解 | Isaac Lab 3.0 默认装 Newton、不装 Isaac Sim，"Headless Newton simulation does not require RTX hardware"；mjlab 以"no Omniverse overhead"、单命令运行为卖点；Isaac Automator v4 一键部署到 AWS、GCP、Azure、阿里云；面向中国大陆的区域资产服务（`ISAACSIM_ASSET_REGION_PROFILE=china`）；把安装与排障流程写成 agent skill |
| 仍未解决 | 痛点形状变了而没有消失：从"多 GB 的 Kit 加 RTX"变为"单一 Python、CUDA 13、特定驱动号、旧 Isaac Sim 一刀切不支持"；HPC 与企业旧发行版上驱动与 GLIBC 仍是硬障碍；Isaac Sim 6.x 安装体积、Kit 冷启动时间、mjlab"秒级启动"都没有公开测量值；macOS 不在 Isaac Lab 支持平台内 |

#### P22 硬件与许可锁定

| 维度 | 内容 |
| --- | --- |
| 现象 | 多数主流引擎已是 Apache-2.0、BSD 或 MIT，真正的锁定来自 NVIDIA GPU（CUDA 与 RT 核心）依赖和 Omniverse Kit 及资产的附加许可。"开源许可不等于可移植" |
| 根因 | 写实渲染绑定 RT 核心；开放栈（Newton、MJWarp、mjlab）建立在 Warp 到 CUDA 之上；Isaac Sim 是"源码 Apache、运行时与资产受限"的混合许可 |
| 证据与数字 | 硬件：Isaac Sim 不支持 A100、H100 等无 RT 核心的 GPU；RTX 传感器"require an NVIDIA RTX GPU with ray tracing support"；VIRAL 的规模化训练用的是 L40S 节点而非 H100〔一手〕（[Requirements][is-req]、[RTX Sensors 文档][is-rtx-sensors]、[VIRAL][viral]）。开放栈的 CUDA 绑定：MuJoCo Warp"optimized for NVIDIA hardware"；mjlab 训练需 NVIDIA GPU〔一手与摘要〕（[MJWarp 文档][mjwarp-docs]、[mjlab 仓库][mjlab-repo]）。许可：再分发、作为服务交付、turn-key 交付需 NVIDIA AI Enterprise；出售仿真产出或自写代码与 USD 资产不需要；运行 Isaac Sim 后端需显式接受 EULA，Newton 无 Kit 路径不需要〔一手〕（[License FAQ 6.2.0][is-faq620]、[Isaac Lab 仓库][il-repo]）。第三方把 Isaac Lab 的许可概括为"四层"（BSD-3、mimic 的 Apache 2.0、cuRobo 专有条款、Omniverse 条款）〔二手〕（[Particula][particula]） |
| 受影响框架 | Isaac Sim（硬件与许可）、Isaac Lab（PhysX 与 RTX 路径）、Newton、MuJoCo Warp、mjlab、ManiSkill（GPU 仿真仅 Linux 加 NVIDIA） |
| 当前缓解 | 三类可移植路线〔推断归纳〕：编译器层多后端（MJX-JAX 可跑 AMD GPU、Apple Silicon、TPU；Genesis 的 Quadrants 自述面向六个后端，各平台功能对等性未见矩阵）；硬件厂商维护的 Warp 分支（AMD 的 ROCm/HIP 版 MuJoCo Warp 运行于 Instinct MI325X、MI350X、MI355X，为独立分支；摩尔线程的 MUSA 后端）；CPU 回退。许可侧，走 Newton 无 Kit 路径可绕开 EULA 与 AI Enterprise 条款 |
| 仍未解决 | A100/H100 不被 Isaac Sim 支持，意味着训练集群 GPU 与仿真渲染 GPU 需分开采购〔推断〕；非 CUDA 分支不合入上游，下游用户需自行拼装（同目录[《国产芯片生态适配》](domestic-accelerator-adaptation.md)记录了 Warp 上游关闭 HIP 后端 PR 的细节）；MJWarp 与 Newton Warp 的渲染器能否在 ROCm 或 Metal 上运行未核实；出口管制对中国团队仿真算力的具体影响没有可引用的一手来源；NVIDIA 附加许可与 cuRobo 条款的原文本轮未读 |

#### P23 API 换代税与"版本即隐变量"

| 维度 | 内容 |
| --- | --- |
| 现象 | 平台换代同时发生在三大生态（Isaac Lab 3.0、Gazebo Classic EOL、MJX-JAX 到 MuJoCo Warp）；引擎小版本升级可以在不报错的情况下改变策略评测结果 |
| 根因 | 多后端重构把 API 表面扩大为"后端数乘预设数"；物理行为没有回归基线，碰撞或接触语义的修复会改变下游策略看到的动力学；数值语义变更（如四元数分量顺序）类型与形状不变，下游代码不报错只行为错误 |
| 证据与数字 | Isaac Lab 3.0：四元数由 WXYZ 改为 XYZW，单位四元数从 `(1,0,0,0)` 变为 `(0,0,0,1)`；数据属性改为 `ProxyArray`；写接口拆分 index 与 mask；包拆分为 `isaaclab_physx`、`isaaclab_newton`、`isaaclab_ov`；迁移指南的 2.x 到 3.0 部分约占源文件前 3,590 行〔一手〕（[Migrating][il-migrating]）。MuJoCo：3.4.0 单项碰撞修复使 LIBERO 某任务成功率 98% 到 12%；2025-12 到 2026-08 间共 10 个 release；3.9.0 改了 contact margin 与 gap 语义〔二手〕（[Particula][particula]）。Newton：三个连续版本改变数值输出（见 2.3）。OvPhysX 0.7 不再读取 `PhysxJointAPI`。下游钉版本：GRUtopia 2.0 要求 Isaac Sim 4.2.0，更名后的 InternUtopia 2.2 要求 4.5.0 且包名变更〔摘要〕（[InternUtopia 文档][internutopia]）；RLBench 锁定 CoppeliaSim 4.1.0〔摘要〕（[PyRep][pyrep]）；Meta-World 不同版本奖励函数不可跨版本比较〔摘要〕（[Meta-World+][metaworld-plus]） |
| 受影响框架 | Isaac Lab、MuJoCo 系、Newton、OvPhysX、Gazebo，以及所有建在其上的 benchmark |
| 当前缓解 | 官方迁移 skill 与四元数工具，把迁移成本部分外包给 AI agent；第三方建议"固定引擎版本、评测前断言、存 golden physics values"；Gazebo Jetty LTS（支持到 2031-05） |
| 仍未解决 | 没有下游项目迁移到 Isaac Lab 3.0 的工时或失败案例的一手 postmortem；没有"策略跨仿真器版本失效"的系统统计；2023–2024 年发表的大量研究代码在不钉旧环境的情况下无法运行〔推断〕；物理回归基线仍靠用户自己搭 |

#### P24 规模化、多 GPU 与云成本

| 维度 | 内容 |
| --- | --- |
| 现象 | 多 GPU 训练仍被官方标为 experimental，最常见的故障不是任务代码而是 NCCL 传输层在特定拓扑下挂死；带策略推理的评测吞吐比纯物理低约三个量级〔推断〕；云端大卡抢不到本身成为工程时间成本 |
| 根因 | 主流架构是"每卡一个仿真实例加 NCCL 同步"，瓶颈在通信栈与硬件拓扑；评测成本由模型推理与渲染主导 |
| 证据与数字 | Isaac Lab 多 GPU 文档："`train_multigpu` is experimental"；无 NVLink 的 PCIe 系统上 world size 2 挂起需 `NCCL_P2P_DISABLE=1`；官方提供独立的 `nccl_probe.py`；对应 skill 写明"World size 2 is the most common failure point on systems without NVLink"〔一手〕（[Multi-GPU][il-multigpu]）。一次真实移植的算力账（Sonic 到 AgiBot X2 Ultra）：成功的规范作业在 8 张 H200 上约 500 GPU 小时，此前一次约 300 GPU 小时的尝试"without a clean convergence story"，根因是 URDF 与 MJCF 足部碰撞体不一致；云端 8 卡规格"subject to regional scarcity"〔一手〕（[Sonic 移植报告][sonic-port]）。Isaac Lab-Arena 初步无相机测试：1,024 并行环境、单张 RTX 5880 Ada 上 2,390 env-steps/s〔摘要，未复核〕（[Arena 博客][arena-blog]）。Genesis："10K envs 仅用 7 GB，20K envs 即 CUDA 内存错误"（[Genesis issues][genesis-issues]） |
| 受影响框架 | Isaac Lab（多 GPU 仅 Linux）、所有带渲染或 VLA 推理的评测管线 |
| 当前缓解 | 官方 NCCL 排障表与 skill；NVIDIA OSMO（Kubernetes 原生的 physical AI 编排器，自陈不含实验看板与 artifact registry）〔摘要〕（[OSMO][osmo]）；Isaac Lab 文档内的 Ray、HPC、population-based training 页面；云原生仿真评测初创（Antioch） |
| 仍未解决 | 没有公开可核实的"每条轨迹或每千次评测的美元成本"；异构环境（每个环境不同机器人或物体数）在批量仿真中的限制没有第三方证据；Warp kernel 首次编译与场景克隆时间没有量化数据；带仿真的 CI 运行成本高到 Isaac Lab 需要专门的 `test-audit` skill 治理冗余覆盖 |

#### P25 调试、可观测性与契约类 bug

| 维度 | 内容 |
| --- | --- |
| 现象 | 最贵的 bug 不是物理 bug，而是观测布局、旋转通道、关节顺序这类"契约 bug"，它们看起来像物理调参问题，会吸走数周调参与数百 GPU 小时 |
| 根因 | 以张量列为接口的管线只存位置不存名字；基于容差的比较器对通道置换不敏感；闭源或参数过多的引擎难以内省 |
| 证据与数字 | Sonic 到 X2 的移植被三个独立 bug 阻塞，它们"masqueraded as physics-tuning problems"；其中 6D 旋转通道顺序错误"survived months of passing parity checks"，因为"aggregate norms are blind to positional differences"；仅修复旋转一项，"sub-four-second collapse becomes a full-clip walk — without any retraining"。报告提出四类失败分类（bug、物理发散、交接失败、调参），并警告"Tighter tuning can mask the other three"〔一手〕（[Sonic 移植报告][sonic-port]）。PhysX"was closed-source until recently, making low-level debugging and introspection difficult"〔一手〕（[mjlab 论文][mjlab-paper]）。Newton 有数百个参数、工具"不太可靠"〔二手〕（[The Robot Report][rr-goldberg]） |
| 受影响框架 | 全部批量 GPU 仿真框架；跨后端与跨运行时迁移时最突出 |
| 当前缓解 | mjlab 的 NaN 守卫、滚动状态缓冲与 Viser 远程查看器；Isaac Lab 的 Nsight Systems 剖析、可插拔 visualizer（Newton GL、Kit、Rerun、Viser）、逐求解器调参指南；Newton 1.7 的可组合求解器诊断（刚体加速度、关节力旋量、接触力）；对冻结参考 dump 做逐元素位置断言 |
| 仍未解决 | 没有关于批量仿真调试工具缺失的调查或量化数据；大规模环境的可视化与采样回放工具没有系统比较；agent skills 降低的是"执行已知流程"的门槛，而契约 bug 与失败分类需要诊断判断力，目前没有证据表明 agent 在后者上可靠〔推断〕 |

#### P26 碎片化与跨仿真器不可移植

| 维度 | 内容 |
| --- | --- |
| 现象 | "在一个仿真器里训练、在另一个里验证后再上真机"已是写进官方文档的标准实践，但多后端并没有消除迁移成本，只是把它从"换框架"变成"换求解器后重新调参与验证" |
| 根因 | 上层抽象能屏蔽 API 差异，屏蔽不了动力学语义差异；共用引擎统一了数据约定，但"capabilities differ between solvers"；框架与特定学习库的耦合"greatly reduces the reproducibility of robot learning methods"（[综述][survey-tud]） |
| 证据与数字 | Isaac Lab 官方 sim-to-sim 流程："A checkpoint stores column positions, not names, so a cross-backend replay with mismatched axis order feeds each joint's observation to a different joint's action"；官方完整验证过的任务只有三个（Lift-Franka、Velocity-Rough-G1、Velocity-Rough-AnymalD）；后端语义差异的例子是 Franka 夹爪 mimic 关节在 MJWarp 与 PhysX 下驱动方式不同〔一手〕（[迁移指南][il-transfer]）。跨仿真器差异量级：人形动作在 IsaacGym 与 IsaacSim 或 Genesis 间开环回放 1 s 的全局 MPJPE 约 80 mm〔一手〕（[ASAP][asap]）；UniLab 的 shuttle-run 策略本后端成功率 0.97 与 1.00，跨后端 0.92 与 0.91〔一手，自报〕（[UniLab 论文][unilab]）。统一层收窄：RoboVerse 1.0 只背书 MuJoCo 与 Isaac Sim 6（[RoboVerse][roboverse-repo]） |
| 受影响框架 | 全部；Isaac Lab 多后端、Newton 多求解器、RoboVerse/MetaSim |
| 当前缓解 | 显式的 `joint_ordering` 与 `body_ordering` 配置；PP、PN、NN、NP 全矩阵验证；"prepare asset for Newton"指南；跨多个仿真器训练（PolySim）；支持多引擎的基准（RoboFinals，聚合站信息） |
| 仍未解决 | 公开的跨引擎一致性数据缺失；"多后端"离"任意任务可互换"还很远；各实验室绑定单一仿真器的定量分布没有统计 |

#### P27 部署工程与系统级仿真脱节

| 维度 | 内容 |
| --- | --- |
| 现象 | 部署端的主要风险是导出与适配层契约不一致、时序与延迟不匹配，而不是策略本身；ROS 2 原生工作流与 GPU 并行学习栈脱节；批量 RL 仿真与系统级软件在环是两种几乎相反的负载 |
| 根因 | 训练图与上机二进制不是同一个对象；人形厂商控制器 API 封闭，第三方策略接管与交还控制权没有标准协议；延迟因平台而异 |
| 证据与数字 | Sonic 到 X2：两个 bug 位于"deploy-side observation and ONNX adapter stack"；厂商运动控制器只暴露粗粒度 start/stop，朴素并行发布导致约 1.6 s 的双发布者争抢；报告明言闭环锚点"do not, and cannot, validate foot contact, floor friction, actuator saturation ... sensor latency or noise"〔一手〕（[Sonic 移植报告][sonic-port]）。延迟实测：Booster 机器人指令到关节反馈往返 9–12 ms，另一篇 Unitree G1 部署论文为 18–30 ms〔摘要〕（[Booster Gym][booster]、[G1 部署][g1-delay]）。ROS 2：Isaac Lab 3.0 中 ROS bridge 仍需完整 Isaac Sim 路径（[Isaac Lab release][il-rel]）；Gazebo 在学习框架互操作上为否（[综述][survey-tud]）；多机器人 Nav2 教程 CPU 占用高到影响碰撞与定位（[Known Issues][is-known]）。系统级：NVIDIA Mega 蓝图把机器人大脑当容器、以与真机相同的接口接入数字孪生，当前为 preview，公开材料几乎全是厂商叙述〔摘要〕（[Mega 蓝图][mega]） |
| 受影响框架 | Isaac Sim 与 Isaac Lab、Gazebo、所有 sim-to-real 管线 |
| 当前缓解 | 在仿真里复跑导出产物：Isaac Lab 3.0 的 `LeappDeploymentEnv`"checks the exported policy and its input/output processing together, without the training runner"〔一手〕（[policy deployment 文档][il-leapp]）；硬件 preflight 包络与 parity 门禁；训练中随机化实测延迟；与真机相同 DDS 协议的仿真（宇树工具链） |
| 仍未解决 | 硬件在环在学习策略部署中的公开实践、ROS 2 桥在高频回路中的时序抖动、系统级仿真的同步误差都没有量化证据；机器人公司内部如何把仿真接入 CI 几乎没有一手披露，这是工程主题里最大的证据空白 |

#### P28 学习曲线与人才

| 维度 | 内容 |
| --- | --- |
| 现象 | 选型与入门难到学术界把它当作需要综述解决的问题；官方开始把安装、迁移、调试等"部落知识"写成 agent skills |
| 根因 | 工具爆发造成"fragmented landscape"，术语含混；USD、Kit、多后端的概念负担；引擎参数数量多 |
| 证据与数字 | 综述摘要："forcing them to constantly re-implement baselines"，目标是"lower the entry barrier for newcomers"〔一手〕（[综述][survey-tud]）。Isaac Lab 仓库 `skills/` 含 17 个 user skill 与 7 个 developer skill，本轮读到的四个均标 `status: experimental`，自述为指向官方文档的路由而非重复文档〔一手〕（[Agent Skills][il-skills]）。mjlab 用于 UC Berkeley 研究生课程，"Several recent contributions were implemented end-to-end by AI agents"〔一手，自报〕（[mjlab 论文][mjlab-paper]）。Sonic 移植报告的第一作者署名为"Claude Opus"〔一手〕（[Sonic 移植报告][sonic-port]） |
| 受影响框架 | Isaac Sim 与 Isaac Lab 最重；Newton（参数多）；跨框架选型 |
| 当前缓解 | agent skills 与 MCP 文档服务器；直播 office hours；mjlab 式的单栈极简；RoboSimStudio 用滑块与可视化替代数百个参数 |
| 仍未解决 | 没有任何独立研究或用户数据量化 agent skills 对上手时间或迁移成功率的影响；skills 的主题分布（安装、迁移、多 GPU、资产转 Newton、sim-to-sim、issue 分诊）本身就是一份官方承认的痛点清单〔推断〕 |

## 四、平台与 benchmark 层：现状与评测可信度

### 4.1 平台与 benchmark 全景

平台层在 2025–2026 年两极化：上一代导航与家居平台基本停止演进，操作类基准向"大规模、强随机化、绑定
VLA 评测"集中。引擎版图分成三簇：MuJoCo 簇（robosuite、LIBERO、RoboCasa、Meta-World、HumanoidBench、
BiGym、VLABench、DISCOVERSE）、SAPIEN 簇（ManiSkill、SIMPLER、RoboTwin）、Isaac Sim 簇（OmniGibson、
ARNOLD、REALM、PolaRiS、Isaac Lab-Arena、X2Real、Genie Sim、InternUtopia）。2026
年新出现的带真机相关性验证的评测基准几乎都落在 Isaac Sim 簇〔推断〕。

| 平台或基准 | 引擎 | 规模与定位 | 状态与已记录痛点 | 等级与来源 |
| --- | --- | --- | --- | --- |
| Habitat 1/2/3 | Habitat-Sim，2.0 用 Bullet 物理 | 扫描场景导航、重排、社交任务 | README："Beyond v0.3.4 this project is no longer receiving official active development or maintenance by Meta internal teams" | 〔一手〕（[habitat-lab][habitat]） |
| AI2-THOR / ProcTHOR | Unity | 200+ 场景、2,600+ 物体 | 275 个 open issue；README 点名的最新大版本为 3.0.0（2021-04），维护活跃度未能确认 | 〔一手〕（[ai2thor][ai2thor]） |
| iGibson / TDW / VirtualHome | PyBullet / Unity 加 PhysX 与 Flex / Unity | 上一代家居平台 | 2026 年维护状态未逐一核实 | 〔回忆〕 |
| OmniGibson / BEHAVIOR-1K | Isaac Sim | 1,000 项活动、50 个场景、9,000+ 物体 | 2025 挑战赛冠军 Q-score 约 26%；评测页为降成本提供低分辨率 RGB 包装与局部场景加载；综述诊断"infeasible states and activity coverage gaps"；资产加密 | 〔一手〕加〔摘要〕（[BEHAVIOR-1K][b1k-paper]、[2025 榜单][behavior-lb]、[基准构建综述][bench-survey]） |
| robosuite / RoboCasa365 | MuJoCo | 365 个任务、2,500 个预训练厨房、人类示教 600+ 小时 | 物理在 CPU、约实时、只能异步并行；最佳基线平均 20.0%；仅限厨房；MimicGen 数据质量参差 | 〔一手〕（[RoboCasa365][robocasa365]） |
| LIBERO | robosuite/MuJoCo | 130 个任务、5 个套件 | 已饱和、可被捷径解出、对扰动极脆弱（见 P29） | 〔一手〕（[基准审计][what-bench]） |
| CALVIN | PyBullet | 语言条件长程操作 | ABC→D 与 ABCD→D 划分不可比；训练范围内重新随机化即掉点 | 〔一手〕（[vla-eval][vla-eval]、[基准审计][what-bench]） |
| Meta-World | MuJoCo | MT50 | 版本不一致、奖励函数不可跨版本比较 | 〔摘要〕（[Meta-World+][metaworld-plus]） |
| RLBench | CoppeliaSim 4.1.0 加 PyRep | 100 个任务 | 仅 Linux、锁死旧版 CoppeliaSim、支持新版的 issue 被标 stale 关闭 | 〔摘要〕（[PyRep][pyrep]） |
| ManiSkill3 | SAPIEN | 12 个任务域、GPU 并行 | "30,000+ FPS"为作者自报，无独立复测 | 〔一手，自报〕（[ManiSkill3 论文][ms3-paper]） |
| RoboTwin 2.0 | SAPIEN | 50 个双臂任务、731 个物体、五轴域随机化 | Docker 镜像 28.6 GB；clean 到 randomized 仍大幅掉点（π0 46.4 到 16.3） | 〔一手〕（[RoboTwin 2.0][robotwin2]、[vla-eval][vla-eval]） |
| SIMPLER / SimplerEnv | SAPIEN | Google Robot 与 WidowX 的 real-to-sim 评测 | 仅刚体；绿幕贴图仅限固定相机；不支持腕部相机；对近期通用策略相关性下滑 | 〔一手〕（[SIMPLER][simpler]、[PolaRiS][polaris]） |
| HumanoidBench / BiGym | MuJoCo | 人形全身与移动双臂 | 基线"在大多数任务上低于成功阈值"；BiGym 发布的演示并非全部成功 | 〔摘要〕（[HumanoidBench][humanoidbench]、[BiGym 2.0][bigym2]） |
| Isaac Lab-Arena | Isaac Lab | 任务编排与大规模并行评测 API，接入 LeRobot EnvHub | 早期公告称 pre-alpha；文档版本号口径不一；独立第三方评价未找到 | 〔一手〕加〔摘要〕，NVIDIA 自述（[Arena 文档][arena-docs]、[Arena 页面][arena-nv]） |
| X2Real | Isaac Lab-Arena | 44 个分层长程任务、近 300 小时仿真轨迹 | 仿真-真机线性相关 0.84 为作者自测 | 〔一手，自报〕（[X2Real][x2real]） |
| REALM / PolaRiS | Isaac Sim | DROID 平台的 real-to-sim 评测 | PolaRiS 仅刚体、仅关节位置动作、需少量仿真共训练 | 〔摘要〕与〔一手〕（[REALM][realm]、[PolaRiS][polaris]） |
| RoboVerse / vla-eval / LeRobot | 多后端 | 统一接口与评测调用层 | vla-eval 支持 14 个基准，只有 3 个完成跨代码库复现验证 | 〔一手〕（[RoboVerse][roboverse-repo]、[vla-eval][vla-eval]） |
| CARLA / AirSim / Waymax | Unreal / Unreal / JAX | 驾驶与无人机（仅取共性教训） | AirSim 归档；CARLA 分数绑定自身分布；nuPlan 研究发现开环与闭环得分负相关 | 〔摘要〕与〔回忆〕（[AirSim][airsim]、[nuPlan 研究][nuplan]） |
| RoboArena（真机） | 无 | 众包双盲成对真机评测，612 次成对比较 | 仅 DROID 单一本体；Goodhart 风险 | 〔一手〕（[RoboArena][roboarena]） |

综述层面的总括是："多数现有系统只在单一载体家族内运作：驾驶仿真器很少与操作平台共享资产"，
跨本体数据获取"仍处早期"〔一手〕（[基准构建综述][bench-survey]）。

### 4.2 F 类痛点逐条论证

#### P29 基准饱和、捷径与协议缺陷

| 维度 | 内容 |
| --- | --- |
| 现象 | 易基准已饱和、难基准未饱和并存。LIBERO、SimplerEnv、CALVIN 三者占含仿真评测 VLA 论文的 70% 以上，近期模型在 LIBERO 上集中于 98% 以上〔摘要，原文被反爬拦截未打开〕（[VLA 评测综述][preprints-vla]）；同时 BEHAVIOR 冠军 Q-score 约 0.26、RoboCasa365 最佳基线平均 20% |
| 根因 | 问题不在"仿真不真"，而在协议设计：训练与测试同分布、测试集小、可记忆。LIBERO-PRO 批评其"评测任务与训练任务相同，只有初始状态的细微差别" |
| 证据与数字 | 捷径可解：一个约 0.09B 参数、基于 DINOv2、无语言编码器、无机器人预训练的探针在 LIBERO 得 Spatial 99.0、Object 100.0、Goal 98.8、Long 92.4；在官方测试网格附近用每任务 120 条脚本演示训练的小策略在 SimplerEnv 上达 94.8%，对比 X-VLA 报告的 95.8%〔一手〕（[基准审计][what-bench]）。扰动脆弱：LIBERO-Plus 上 OpenVLA 从 76.5 掉到相机扰动 1.1、初始状态扰动 4.1；π0 从 94.2 掉到 15.8 与 6.6；OpenVLA-OFT 从 97.1 掉到 59.7 与 37.2；模型"倾向于完全忽略语言指令"〔一手〕（[LIBERO-Plus][libero-plus]）。LIBERO-PRO：标准 LIBERO 上 90% 以上的模型在泛化设置下"崩溃到 0.0%"，目标物被换成无关物体时仍执行抓取〔一手〕（[LIBERO-PRO][libero-pro]）。PolaRiS：被测策略在 LIBERO 上几乎都得 90%–95%，而它们的真机表现覆盖从差到好的全范围〔一手〕（[PolaRiS][polaris]） |
| 受影响平台 | LIBERO、CALVIN、SimplerEnv 各自未通过多项诊断；RoboCasa 与 RoboTwin 2.0 未通过的较少 |
| 当前缓解 | 加扰动的鲁棒性套件（LIBERO-Plus 的 7 维扰动 10,030 个任务、LIBERO-PRO 的四轴、RoboTwin 2.0 域随机化）；严格分离训练与评测流水线（X2Real）；四项诊断及参考实现（捷径可解性、统计显著性、渐进过拟合、数据源依赖） |
| 仍未解决 | 鲁棒性套件的实际采用率没有统计；分数本身无法区分"泛化"与"训练数据贴近测试集"；指标几乎只报成功率，效率、安全与轨迹一致性少有报告 |

#### P30 仿真-真机相关性只在窄条件下成立

| 维度 | 内容 |
| --- | --- |
| 现象 | 经过视觉对齐、系统辨识和少量仿真数据共训练的 real-to-sim 评测，在作者自测中可达 r 约 0.8–0.9 以上；换到新策略或新平台后相关性大幅下滑。近期仿真基准"尚未被广泛信任为真机评测的代理" |
| 根因 | 高相关性依赖窄条件：同一本体（多为 DROID 或 Google Robot、WidowX）、刚体拾放、视觉经 3DGS 或绿幕对齐、策略先在仿真数据上小剂量校准；单一标量相关系数掩盖了分维度的巨大差异 |
| 证据与数字 | 见 4.3 的相关性对照表。独立横评的要点：五个策略、三套仿真，跨扰动维度平均 Pearson 为 REALM 0.785、VLA-Arena 0.725、SIMPLER 0.402；VLA-Arena 语言维度 r=0.987 而视觉维度 r=0.241；"没有任何一个仿真器在所有维度上始终忠实"；仿真微调作为校准可把 REALM 的 Pearson 从 0.785 提到 0.878，但非单调，Tune-10 最好、Tune-20 反而变差〔一手〕（[相关性配方研究][recipe]）。PolaRiS 同样发现过量微调损害相关性〔一手〕（[PolaRiS][polaris]） |
| 受影响平台 | 全部用仿真分数代理真机表现的基准；SIMPLER 最直接 |
| 当前缓解 | 带相关性验证的评测基准（REALM、PolaRiS、X2Real、Genie Sim 3.0）；按"能力维度乘扰动类型"报告并检验失败模式是否与真机一致；MMRV 等排序指标补充 Pearson |
| 仍未解决 | "先在仿真里微调才能评测"让评测协议多出一个可调参的自由度，被评测的已是略被改动的策略；没有跨多本体、含可变形体或接触丰富任务的独立相关性研究，现有证据几乎全部是单臂桌面刚体；仿真评测目前对"筛掉明显坏的 checkpoint"比对"预测真机成功率"更可靠〔推断〕 |

#### P31 评测不可复现与碎片化

| 维度 | 内容 |
| --- | --- |
| 现象 | 同一模型在不同代码库里评测，一个未文档化的参数就能让成功率摆动几十个百分点；每个基准自带引擎、Python 版本、资产格式、动作空间与机器人 |
| 根因 | 可复现性问题的很大一部分并非仿真器本身，而是"模型侧约定"（状态来源、四元数约定、图像裁剪、归一化统计）未随基准固化；厂商内部分支制造不可复现的"官方数字" |
| 证据与数字 | X-VLA 在 LIBERO 上用错本体感受状态来源，97.8% 到 42%；OpenVLA-OFT 四元数符号约定不一致使 LIBERO-Long 95% 到 56%；论文概括为"单个未文档化参数可使成功率变动高达 55 pp"。GR00T 在 SimplerEnv 上需要的末端位姿输入只存在于内部仿真器分支，缺失时得分从 30%–55% 掉到 0%，重实现后仍比报告值低 8.0 pp。依赖冲突：LIBERO 需 Python 3.8、ManiSkill2 需 3.10；动作空间 LIBERO 7 维、Meta-World 4 维、RoboTwin 2.0 14 维、RoboCasa365 12 维〔一手〕（[vla-eval][vla-eval]） |
| 受影响平台 | 全部；平台与模型由同一公司提供时风险最高 |
| 当前缓解 | 容器化隔离加协议解耦（vla-eval 的 WebSocket 加 msgpack、每基准一个 Docker 容器）；LeRobot 的 `lerobot-eval` 与 EnvHub；Isaac Lab-Arena 的模块化 |
| 仍未解决 | 这些手段在评测调用层面统一，而不是在引擎、资产、动作语义层面统一，不解决跨基准分数语义不可比；基准需要把"参考适配器"当一等产物发布〔推断〕；没有基准代码库存活率的量化统计 |

#### P32 统计功效、治理与长期维护缺位

| 维度 | 内容 |
| --- | --- |
| 现象 | 约 80% 的 SOTA 声明在统计上无法证明显著；基准没有溯源记录、不支持回滚或跨版本分数比较；上游停更使可比数字持续减少 |
| 根因 | 测试集小、每任务试验次数少、论文省略种子与 episode 数；自动化并非降低基准成本，而是把成本"转移到验证、可审计性、版本控制与长期治理" |
| 证据与数字 | 可证明统计显著的 SOTA 声明比例：LIBERO 19.8%、SimplerEnv 19.7%、RoboCasa 53.3%、RoboTwin 2.0 73.7%〔一手〕（[基准审计][what-bench]）。治理："没有任何现有基准提供完整的溯源记录"，多数基准论文不报告可比的美元预算、人时或 GPU 时〔一手〕（[基准构建综述][bench-survey]）。评测噪声底：在跨运行发散的仿真器上回归评测自带方差（见 P9）。停更：Habitat、AirSim |
| 受影响平台 | 全部 |
| 当前缓解 | 基准声明"多大分差算显著"、要求提交逐实例结果以便配对检验；最低报告协议与证据层级提案；RoboVerse 的 replay gate 与退役任务清单；中国的行业标准 YD/T 6770—2026（技术细节未公开检索到） |
| 仍未解决 | 没有被跨机构公认的 VLA 仿真评测标准；没有找到类似"MLPerf for robotics"的跨厂商中立评测联盟的可靠信息；LLM 与 VLM 进入评测闭环后"评测者本身的可靠性"成为新问题 |

### 4.3 仿真-真机相关性证据对照

下表把笔记中出现的相关性数字放在一起。读表时注意三点：策略数普遍只有 4–16 个；多数为作者或厂商自测；
不同行的被测策略、平台、任务不同，不能直接比大小。

| 来源 | 评测器类型 | 范围 | 相关性 | 等级与注意 |
| --- | --- | --- | --- | --- |
| SIMPLER 原论文（2024） | SAPIEN 加绿幕 | Google Robot，6 个检查点 | Visual Matching r=0.924、MMRV 0.056；Variant Aggregation r=0.778 | 〔一手，自报〕（[SIMPLER][simpler]） |
| 独立横评（2026-06） | 三套物理仿真 | DROID 真机，5 个策略，带扰动 | REALM 0.785、VLA-Arena 0.725、SIMPLER 0.402（Pearson 平均） | 〔一手〕独立；与 SIMPLER 原论文条件不同，非严格复现（[相关性配方研究][recipe]） |
| PolaRiS | Isaac Sim 物理加 2DGS | 6 个配对环境，DROID | 平均 r=0.9，最差 0.81；与 RoboArena 分数 r=0.98 | 〔一手，自报〕；须少量仿真共训练（[PolaRiS][polaris]） |
| REALM | Isaac Sim | 近 800 对 rollout | "强相关"，摘要未取到系数 | 〔摘要〕（[REALM][realm]） |
| X2Real | Isaac Lab-Arena | 44 个任务 | 线性相关 0.84 | 〔一手，自报〕（[X2Real][x2real]） |
| Genie Sim 3.0 | Isaac Sim | 16 个模型配置 | R²=0.94，斜率约 1.025 | 〔一手，厂商〕；自认接触动力学不完美（[Genie Sim 3.0][geniesim3]） |
| Genie Sim Benchmark（2026-11） | 同上 | 22 个机器人-任务对 | Pearson 0.9686 | 〔摘要，自报〕；与上一行不是同一篇论文（[Genie Sim Benchmark][geniesim-bench]） |
| GR00T 2 的 real-to-sim | 智能体式重建的数字孪生 | 25 个任务、14 个策略 | 成功率 Pearson 0.92、Spearman 0.89、MMRV 0.055 | 〔自报〕（[GR00T 2][gr00t2]） |
| Genesis World 1.0 | Genesis | 一处报道称 14 个任务 | 约 89%（Pearson 0.8996） | 〔自报〕经媒体转述，方法未披露（[36Kr][kr36-genesis]） |
| 精细重建对默认配方 | 3DGS 重建 | 一个双臂工位、10 个单元 | r=0.90 对 0.51 | 〔一手〕；差值置信区间含零，多因素混杂（[Kaedim 预印本][kaedim]） |
| 软体数字孪生加高斯泼溅 | 软体仿真 | 3 个任务 | 0.944、0.901、0.915；Isaac Lab 基线 0.237 与 0.649 | 〔二手转述〕（[Bifrost][bifrost]） |
| Colosseum（2024） | RLBench 扰动 | 20 个任务 | R² 约 0.614 | 〔回忆〕未重新核实（[Colosseum][colosseum]） |
| Veo 世界模型评测 | 视频世界模型 | ALOHA 2，1,600+ 次真机试验，8 个检查点 | 分布外四轴 Pearson 0.86、MMRV 0.06；预测成功率系统性偏低 | 〔一手〕；另有摘要给 0.88 与 0.03，见 10.1（[Veo 评测][veo-eval]） |
| Runway GWM-1 | 视频世界模型 | 8 个 VLA 策略 | Pearson 0.95 | 〔摘要，厂商〕（[Runway][runway-eval]） |
| SC3-Eval | 视频世界模型 | 7 个 VLA 检查点 | Pearson 0.929、MMRV 0.119 | 〔摘要〕（[SC3-Eval][sc3]） |
| Ctrl-World（PolaRiS 的对比基线） | 视频世界模型 | 同 PolaRiS | MMRV 0.22，劣于物理仿真方案 | 〔一手〕（[PolaRiS][polaris]） |

### 4.4 标准化的四条路线

| 路线 | 代表 | 进展 | 未解决 |
| --- | --- | --- | --- |
| 鲁棒性与泛化套件 | LIBERO-Plus、LIBERO-PRO、VLA-Arena、RoboTwin 2.0 域随机化 | 已被后续论文当作对比基准使用；LIBERO-Plus 作者用 2 万多条泛化轨迹微调把 OpenVLA-OFT 总分从 67.9 提到 79.5 | 采用率无统计 |
| 带相关性验证的评测 | SIMPLER、REALM、PolaRiS、X2Real、Genie Sim 3.0 | 作者自测相关性 0.84–0.9 以上；PolaRiS 建一个场景总墙钟少于 1 小时 | 相关性缺独立复核；仅刚体与单臂 |
| 统一评测调用层 | Isaac Lab-Arena、vla-eval、LeRobot EnvHub、RoboVerse 1.0 | Arena 记录每 episode 采样值并计算联合后验做鲁棒性分析；NVIDIA 称可把评测时间"从数天降到一小时以内"〔自报〕 | 只统一调用，不统一语义；向单一厂商生态收敛 |
| 真机众包与世界模型评测器 | RoboArena、RobotArena ∞、WorldGym、GWM-1 | RoboArena 称同等 episode 数下分布式评测排名质量更高〔摘要〕 | 单一本体；世界模型引入不可审计的"生成幻觉"误差 |

来源：（[LIBERO-Plus][libero-plus]、[PolaRiS][polaris]、[Arena 文档][arena-docs]、
[Arena 页面][arena-nv]、[vla-eval][vla-eval]、[RoboArena][roboarena]）。
评测正在从"固定任务集上的成功率"转向"变体分布上的鲁棒性画像加与真机的校准证据"〔推断〕。

## 五、国内生态

### 5.1 三层结构

国内具身仿真生态分三层：构建在 Isaac Sim 或 MuJoCo 上的应用层平台；以"自主可控、
信创"为定位的国产引擎；国家层面的训练场与标准。前两层几乎不相交：前者有用户与数据但不自主，
后者自主但缺用户、缺第三方验证、缺基准迁移〔推断〕。

| 层 | 代表 | 底座 | 关键事实 | 等级与来源 |
| --- | --- | --- | --- | --- |
| 应用层 | InternUtopia（原 GRUtopia，上海 AI Lab） | Isaac Sim | GRScenes 10 万交互场景；GRUtopia 2.0 要求 Isaac Sim 4.2.0，更名后的 2.2 要求 4.5.0，包名与任务配置 API 有破坏性变更 | 〔摘要〕（[GRUtopia][grutopia]、[InternUtopia 文档][internutopia]） |
| 应用层 | Genie Sim 3.0（智元） | Isaac Sim | 5,140 个 sim-ready 物体、200 个任务、10,000+ 小时合成数据、100,000+ 评测场景；LLM 生成评测配置、VLM 判定成功；新闻稿称全部开源而论文图注写"计划开源"，口径不一 | 〔一手，厂商〕（[Genie Sim 3.0][geniesim3]） |
| 应用层 | DISCOVERSE（清华 AIR） | 3DGS 加 MuJoCo 加 ROS 2 | 5 相机 640×480 RGB-D 渲染 650 FPS；零样本 ACT 62.7%，对比 MuJoCo 19.3%、SplatSim 50.0%（数字来自二手文档站，需对照论文） | 〔摘要，自报〕（[DISCOVERSE][discoverse]、[文档站][discoverse-doc]） |
| 应用层 | 银河通用 GraspVLA | 抓取合成加 cuRobo 规划加 MuJoCo 验证加 Isaac Sim 光追渲染 | SynGrasp-1B 十亿帧；预训练"完全基于合成大数据"；厂商口径称合成数据约占预训练数据的 99% | 〔一手，自报〕与〔摘要，厂商〕（[GraspVLA][graspvla]、[北京商报转载][galbot-99]） |
| 应用层 | 宇树仿真工具链 | Isaac Lab、MuJoCo | `unitree_rl_lab`、`unitree_sim_isaaclab`（与真机相同的 DDS 协议）、`unitree_mujoco`；第三方教程称锁定 Isaac Lab 2.3.0 加 Isaac Sim 5.1.0 | 〔摘要〕（[unitree_sim_isaaclab][unitree-sim]） |
| 应用层 | 光轮智能 | Isaac Sim、Isaac Lab | SimReady 资产同时提供 USD 与 MJCF；与 NVIDIA 共同开发 Isaac Lab-Arena，开发工业评测平台 RoboFinals；宣称 100:1 的仿真与真机数据比 | 〔一手，厂商〕（[NVIDIA 案例页][lw-case]） |
| 国产引擎 | 谋先飞 MotrixSim | 自研，核心用 Rust，兼容 MJCF | 自测 G1 训练端到端 10.2 分钟，对比参考方案 130.8 分钟；报道称完成鲲鹏、天数智芯、摩尔线程等信创认证；与华为联合发布仿真基座方案 | 〔摘要，厂商口径，无第三方评测〕（[凤凰科技][ifeng-motrix]） |
| 国产引擎 | 松应科技 ORCA | 自研，称支持国产 GPU | 定位"全栈对标英伟达 Omniverse"；ORCA Lab 1.0 称可在普通笔记本运行；称已服务数十家央企国企 | 〔摘要，厂商口径〕（[科技日报][orca]） |
| 国产引擎 | 跨维智能 DexVerse | 自研 | 以 Sim2Real 为核心的引擎与合成数据生成；注意 arXiv 上另有同名基准，非同一项目 | 〔摘要，厂商口径〕（[IT之家][dexverse]） |
| 国产引擎 | 摩尔线程 MT Lambda | MuJoCo-Warp-MUSA、Newton-MUSA、自研 AlphaCore，渲染 MT Photon | 厂商自报"整体仿真吞吐效率约 30 倍提升"，未披露测试条件、仓库地址或许可证；报道自身结语称各项"都需要持续验证" | 〔一手〕报道，数字为〔自报〕（[量子位][qbitai-mt]） |
| 平台与云 | 群核 SpatialVerse、腾讯 Tairos | — | 室内场景数据与空间智能平台；腾讯明确不做本体 | 〔摘要，厂商口径〕（[36氪][spatialverse]、[Tairos][tairos]） |
| 国家层面 | 训练场 | 真机为主 | 全国已建成启用超 70 家具身智能训练场，另有 40 多家在建或规划 | 〔一手，官方媒体转述〕（[澎湃][caict]） |
| 国家层面 | 标准 | — | 《YD/T 6770—2026 具身智能基准测试方法》2026-06-01 实施，覆盖仿真与真实环境；数据集质量要求及评价方法 2026-11-01 实施；标准体系（2026 版）2026-02 底发布 | 〔摘要，官方媒体〕（[新华网 06-01][yd6770]、[新华网 08-05][dataset-std]、[新华网 03-02][std-system]） |

### 5.2 对 NVIDIA 的依赖与政策不确定性

- 应用层平台直接继承 Isaac Sim 的版本锁定、RTX 硬件要求与 USD 资产栈；光轮智能甚至是 Isaac
  Lab-Arena 的共同开发者。
- WSJ 报道（经二手转述）称中国机器人公司已成为 NVIDIA 物理 AI 栈的最大客户群之一〔二手〕
  （[AI Weekly][aiweekly-wsj]）。
- GPU 供应受中美双向政策反复影响：2025-09 有报道称中国监管部门要求企业停止订购为中国定制的 RTX Pro
  6000D；2026 年围绕 H200 进口先后出现禁止与批准的报道，媒体口径不一〔摘要〕
  （[The Register][register]、[PC Gamer][pcgamer]）。
- 行业文章称国产化要求"已从技术选型延伸到能否通过第三方合规审查、能否进入央国企采购目录"，
  同文承认国产芯片在具身场景下的适配清单与性能损耗数据"仍待核实"〔摘要，CSDN，可信度低〕
  （[CSDN][csdn-compliance]）。

出口管制对仿真的影响路径是间接的：Isaac Sim 软件本身可得，瓶颈在 RTX 类 GPU 的可得性与合规性，依赖
NVIDIA 栈的团队面对的是"不确定性成本"而非硬性断供〔推断〕。本轮没有找到国产 GPU 运行 Isaac Sim 或
Omniverse 光追渲染的适配进展或性能损耗数据。

### 5.3 数据路线之争与标准先行

- 政策重心在"真"：训练场、实景实训专项行动、数据集质量标准里的"真实性"维度，
  都优先押注真机数据与实景采集；信通院报告称训练高质量具身大模型"通常需要千万乃至上亿小时数据"
  〔一手，官方媒体转述〕（[澎湃][caict]）。
- 商业叙事在"合成"：银河通用主张合成数据先行，光轮宣称 100:1 的仿真与真机配比；
  评论文章批评前者"始终无法填平虚实鸿沟"〔摘要，媒体评论〕（[虎嗅][huxiu-galbot]）。
- 智元的自测支持中间立场：1,500 条合成 episode 胜过 500 条真机，但同为 500
  条时真机更好〔一手，厂商〕（[Genie Sim 3.0][geniesim3]）。
- 中文媒体口径：国内合规真实物理交互数据约 50 万小时，缺口超过 99%；仿真合成数据约 20–50 元每小时，
  真机遥操作约 500–1,000 元每小时〔二手〕（[虎嗅][huxiu-data1]）。
- 标准动作快于国际同行：YD/T 6770—2026 以行业标准固化"仿真加真实双轨"框架并在 ITU SG21
  推进国际立项，但全文与对仿真平台的具体条款未能获取，与 LIBERO、RoboTwin、BEHAVIOR
  等国际基准的映射关系不明。

### 5.4 国内生态的痛点小结

| 痛点 | 说明 | 证据状态 |
| --- | --- | --- |
| 平台不自主 | 主要开源平台构建在 Isaac Sim 上，继承其版本、硬件与许可约束 | 多个来源一致 |
| 引擎缺独立验证 | MotrixSim、ORCA、DexVerse、MT Lambda 的性能与替代声明全部为厂商自报 | 未找到任何第三方对比评测 |
| 国产硬件适配缺基准 | 国产 GPU 上的仿真由厂商发布会与媒体稿驱动 | 无独立基准；细节见同目录[《国产芯片生态适配》](domestic-accelerator-adaptation.md) |
| 资产双标准 | USD 与 MJCF 并行，新平台普遍"至少兼容其一" | 光轮、DISCOVERSE、MotrixSim 为旁证 |
| 标准条款不透明 | 行业标准全文与仿真相关条款未公开检索到 | 仅官方媒体报道 |
| 信息源质量 | 多条产业信息来自转载或疑似 AI 生成的行业文章 | 已逐条标注 |

国产引擎的现实切入点不是"性能超越"，而是信创合规与央国企采购、国产 GPU 与 CPU 异构适配、兼容 MJCF
以承接 MuJoCo 生态资产、低硬件门槛〔推断〕。

## 六、前沿科研方向

每个方向标注它要解决的痛点编号、代表工作与证据等级、成熟度判断与开放问题。

### 6.1 科研方向总览

| 编号 | 方向 | 对应痛点 | 成熟度 |
| --- | --- | --- | --- |
| R1 | GPU 上的无穿透与连续压力接触 | P1、P3、P4、P11 | 有速度声明与引擎集成，缺 sim-to-real 证据 |
| R2 | 残差动力学与"先辨识后随机化" | P2、P5 | 证据与声明之比最好 |
| R3 | 可微仿真与神经物理 | P6 | 只在光滑或简化动力学上有真机结果 |
| R4 | 可变形与多物理的参数辨识 | P3 | 早期，多为定性 |
| R5 | 触觉仿真 | P4 | 2026 年量化进展最多的新兴方向 |
| R6 | Real2Sim 重建与数字孪生评测 | P13、P15、P30 | 已产品化，需人工或智能体校验 |
| R7 | 生成式重渲染 | P13、P15 | 增益大、结果冲突、成本不透明 |
| R8 | 世界模型作评测器、数据引擎与策略骨干 | P20、P30 | 排序可信、绝对值不可信 |
| R9 | 生成式仿真：资产、场景、任务、奖励 | P16、P18 | 单层可用，端到端仍卡验证 |
| R10 | 仿真内 RL 后训练 VLA 与全身控制基础模型 | P19、P20 | 单实验室、少任务，官方标实验性 |
| R11 | 评测科学 | P29–P32 | 诊断工具已出现，标准未收敛 |
| R12 | 物理保真度量与跨引擎一致性基准 | P7、P10、P26 | 基本空白，只有提案 |

### 6.2 逐方向说明

#### R1 GPU 上的无穿透与连续压力接触

IPC 与 Affine Body Dynamics 是通往无穿透、能处理薄壁与非凸几何的最可信路线：libuipc 把 IPC 统一到刚体、软体、
布料与线，StiffGIPC 称比此前的 GPU IPC 快至 10 倍，2026 年有加入关节的更新与耦合 Isaac Sim/Lab 的
IsaacIPC 预印本，但都没有 sim-to-real 数字〔摘要〕（[libuipc][libuipc]、[IsaacIPC][isaacipc]）。
Newton 1.0 走另一条路：直接用 CAD 导出网格的 SDF 碰撞面向紧公差插接与手内操作，借鉴 Drake 的
hydroelastic 接触给出接触面上的连续压力分布，Toyota Research Institute
在求解器开发与接触建模上合作〔自报〕（[Newton 1.0 博客][newton-blog]）。MuJoCo 4.0 新增 IPC
无穿透布料、speculative contacts 与取代 libccd 的 `nativeccd`（[4.0 公告][mj4]）。面向接触丰富 RL
的专用求解器开始出现：Newton 1.8.0 的实验性 SolverSteel 与 Skild AI 共同开发〔一手〕
（[Newton releases][newton-rel]）。开放问题：与现有求解器在同一真实数据上的精度对比；带摩擦时 IPC
的收敛保证与交互速度。

#### R2 残差动力学与"先辨识后随机化"

"物理先验加从真实数据学到的小修正"是 2025–2026 年证据最扎实的模式。ASAP 的 delta-action
模型把跨仿真器回放误差降了一半左右；Contact-UAN 把所需真实数据从动捕加数百段片段降到 6.5
分钟本体感知数据，并强调回放必须从接触一致的状态开始，否则模型学到的是 reset 伪影；
闭链腿的仿真器侧归一化把行走 gap 从 17.3% 降到 9.9%〔一手〕（[ASAP][asap]、
[Contact-UAN][contact-uan]、[S3N][s3n]）。灵巧手上，有工作认为手内操作的 sim-to-real
误差"high-dimensional and state-dependent"，低维参数修正不够〔摘要〕
（[Contact-Aware Neural Dynamics][cand]）。开放问题：操作任务上真实数据昂贵或有破坏性；
热效应与磨损漂移；在固定真实数据预算下与域随机化的大规模对比。

#### R3 可微仿真与神经物理

2026 年的研究对象是接触模型与梯度估计器，而不是原始自动微分：只在反向传播加入隔空接触力的 DiffMJX、
为长程梯度设计的接触模型、带误差界的接触动力学平滑〔摘要〕（[DiffMJX][diffmjx]）。神经物理方面，
NeRD 与 FlashNeRD 用机器人专用的学习模型替代求解器，价值在速度、可微与真实数据微调接口，
摘要没有真机结果〔一手，自报〕（[FlashNeRD][flashnerd]）。判断：可微仿真的论据在系统辨识、
高维策略与视觉在环训练上强于"取代 PPO"；"物理基础模型"作为接触丰富操作的通用替代尚无已验证实例
〔推断〕。

#### R4 可变形与多物理的参数辨识

限制因素已从"能否在 GPU 上算"转为"能否信任并辨识"。代表工作：PhysTwin
从稀疏交互视频用弹簧质点物理加生成式形状先验重建可变形体〔仅摘要〕（[PhysTwin][phystwin]）；
布料上的 PINN 参数估计在准静态任务最好、动态受限（[布料评测][fabric-r2s]）；
软体数字孪生评测是少数正面验证之一。世界模型在绳索、堆积物这类难建模对象上给出了可用结果，
是其最有吸引力的切入点〔一手〕（[Interactive World Simulator][iws]）。开放问题：动态工况的本构辨识；
耦合误差；公共真实数据集。

#### R5 触觉仿真

HydroShear 证明只改接触物理模型就能把零样本真机成功率从 34% 提到 93%（平面弹性体、
刚性物体的限定下）；Taccel 与 Tac2Real 把 IPC 类 GPU 触觉仿真用于并行 RL；Tacmap
用穿透深度图作为仿真与真实的统一表示〔一手与摘要〕（[HydroShear][hydroshear]、[Taccel][taccel]、
[Tac2Real][tac2real]）。触觉是"物理引擎仍明显领先于世界模型"的方向：需要接触面上的力与压力分布，
而独立基准发现世界模型在持续力控上最弱〔一手〕（[WorldArena 2.0][worldarena]）。开放问题：曲面指尖、
可变形物体、非光学传感器；高分辨率全手触觉的实时性。

#### R6 Real2Sim 重建与数字孪生评测

"手机扫一段视频，3DGS 加网格，在物理仿真里评测通用策略"已有高相关性报告并被产品化。PolaRiS
建一个场景总墙钟少于 1 小时；GR00T 2 用智能体式 real-to-sim 工作流重建任务，重建经"重放示范、
稳定性测试、专家反馈"校验〔自报〕（[PolaRiS][polaris]、[GR00T 2][gr00t2]）；Real-is-Sim
让数字孪生以 60 Hz 与真实世界同步〔仅摘要〕（[Real-is-Sim][real-is-sim]）；Antioch
等初创把标定后的仿真做成云评测服务〔二手〕（[SiliconANGLE][antioch]）。开放问题：
重建配方质量对评测效度的影响尚未量化；用车队或部署数据持续标定仿真器没有公开量化案例；全自动、
带物理参数辨识的管线未见量化报告。

#### R7 生成式重渲染

领域正收敛到"仿真器提供几何、运动与动作标签，视频模型提供外观"：Cosmos Transfer 以仿真器的边缘、
深度、分割为控制，RoboRender 以仿真深度视频与机器人掩码为条件〔一手与仅摘要〕
（[Cosmos 2.5][cosmos25]、[RoboRender][roborender]）。工业导航上的 Cosmos 增强数字孪生训练，
摘要报告真机成功率 65.3% 到 91.7%（另有搜索摘要给出 54.8% 到 83.3%，见 10.1）〔仅摘要，厂商合著〕
（[Cosmos 导航][cosmos-nav]）。收益依赖设置：单视角、外观偏移主导的测试受益，
多视角或精密放置任务在生成视角几何不一致时可能受损〔推断〕。开放问题：幻觉率、每条轨迹的推理成本、
独立复现三项全缺。

#### R8 世界模型作评测器、数据引擎与策略骨干

评测器：Veo 世界模型在 1,600 多次真机试验上能正确排序 8 个检查点，但预测成功率系统性偏低、rollout
只有 8 秒、打分靠人工，作者自列"simulating contact-rich interactions, particularly with small
objects, remains a challenge"〔一手〕（[Veo 评测][veo-eval]）；GigaWorld-1 以 32.4 万多条配对
rollout 得出"评测器质量主要取决于长时程、动作忠实的 rollout 一致性，
而不是短期视觉真实感"〔一手，摘要页〕（[GigaWorld-1][gigaworld1]）。数据引擎：Ctrl-World
用合成成功轨迹把 π0.5-droid 的新指令成功率从 38.7% 提到 83.4%〔一手〕（[Ctrl-World][ctrl-world]）；
Interactive World Simulator 生成的数据训练 Diffusion Policy 得 87.9%，对比真机数据 90.3%，
但每个任务都需要约 6 小时真机 play 数据来训练世界模型〔一手〕
（[Interactive World Simulator][iws]）。策略骨干：DreamZero 在未见任务上进度 39.5% 对 16.3%，
代价是两块 GB200 上约 7 Hz，且"多数失败来自视频生成错误"〔一手，自报〕（[DreamZero][dreamzero]）；
1X 的世界模型每次推理约 11 秒，倒麦片与画笑脸为 0%〔自报〕（[1X][onex-wm]）。
通用交互式世界模型（Genie 3、Genie 4）没有任何机器人训练或评测的量化结果，官方仍承认"visual details
and object permanence can still shift or drift over time"〔公告〕（[Genie 4][genie4]）。

独立基准与立场论文泼了冷水：WorldArena 2.0 的结论是视觉保真"is an insufficient proxy for dynamics
modeling"，世界模型内训练的策略没有超过仿真器内训练的策略，
没有任何世界模型生成的数据能追平真机示范〔一手〕（[WorldArena 2.0][worldarena]）；
南京大学的立场论文提出 L0 到 L7 的评测阶梯，指出"一个模型可以生成合理的视频却把策略排错序"，
建议先声明决策契约并报告可利用性差距〔一手〕（[世界模型评测立场][wm-eval-position]）；
另一篇立场论文的判断是"Learned world models sharpen rather than solve the grounding problem"，推荐
3D 表征、物体中心结构、物理约束与学习残差的混合设计〔一手〕
（[Robots Need More][robots-need-more]）。产业侧 Jim Fan 主张以视频世界模型为底座的 World Action
Model〔二手转述〕（[演讲摘要][jimfan]），而同一家公司同时把 Newton 做到 1.8，
说明业内并不认为世界模型短期能替代物理引擎的真值状态、可复位、可并行、可判定成败属性〔推断〕。

#### R9 生成式仿真：资产、场景、任务、奖励

综述判断领域"is shifting from visual realism toward interaction readiness"，
实际部署的主要瓶颈是"the integration gap"〔一手〕（[3D 生成综述][3dgen-survey]）。
有效的部分集中在单层（关节与 URDF 推断、几何加物理属性、过程化或智能体式场景）
和有物理引擎兜底的闭环；炒作成分最大的是"一句话生成任务、奖励与技能"的全自动链路，RoboGen 在 2023
年承认的"large-scale verification of learned skills is still a challenge"到 2026 年仍以"correction
quality depends on evaluator reliability"的形式存在〔推断〕（[RoboGen][robogen]、
[3D 生成综述][3dgen-survey]）。开放问题：生成成本与吞吐；可变形与动态资产；评测标准化。

#### R10 仿真内 RL 后训练 VLA 与全身控制基础模型

"RL 后训练 VLA"是 2026 年仿真最清晰的新增用例：RL-Co 在 4 个真机桌面任务上使 OpenVLA 提升 24%、π0.5
约 20%〔摘要〕（[RL-Co][rlco]）；VLA sim-to-real 实证研究里仿真内 RL
微调带来最大跃升（[VLA 实证研究][grounding-vla]）；Isaac Lab 3.0 GA 把它列为实验性功能〔公告〕
（[Isaac Lab 3.0 公告][il-forum-ga]）。同期 GR00T 2 的真机 RL 也能把三个接触丰富插接任务从 40%–76%
提到 88%–96%，仿真 RL 与真机 RL 是并行竞争的后训练路径〔自报〕（[GR00T 2][gr00t2]）。全身控制方面，
SONIC 以运动跟踪为训练任务，沿网络（1.2M 到 42M 参数）、数据（700 小时动捕）、算力（9k GPU 小时）
三轴放大〔一手，自报〕（[SONIC][sonic]）。这对仿真器的需求从"量大"变为"接触准、可标定、
可与真机相关"〔推断〕。

#### R11 评测科学

方向包括：四项基准诊断及参考实现（[基准审计][what-bench]）；按扰动维度报告相关性与敏感度层级，
主张好仿真器要让策略"像在真实世界那样失败"（[相关性配方研究][recipe]）；用质量多样性环境生成对 VLA
做红队〔摘要〕（[QD 红队][qd-redteam]）；世界模型评测的决策契约与评测卡
（[世界模型评测立场][wm-eval-position]）。WAIC 2026 上有"收敛可能先发生在评测而非架构"的判断，
目前还只是倡议〔二手〕（[WAIC 2026 记录][waic]）。

#### R12 物理保真度量与跨引擎一致性基准

这是需求明确而供给基本空白的方向。已有的只是提案与零散实践：灵巧操作综述的报告协议与逐手一致性套件、
GPUSimBench 的确定性分型、组件级硬件对照。针对物理仿真器本身（求解器精度、接触保真度、跨引擎一致性）
的公开基准本轮没有找到；3D 生成综述也建议做跨仿真器一致性测试，
因为单仿真器评测会掩盖求解器相关的伪影（[3D 生成综述][3dgen-survey]）。

## 七、前沿工程方向

### 7.1 工程方向总览

| 编号 | 方向 | 对应痛点 | 代表做法 | 成熟度与余留问题 |
| --- | --- | --- | --- | --- |
| E1 | 去 Omniverse 的 kit-less 栈 | P21、P22 | Isaac Lab 3.0 默认装 Newton、`uv` 安装、OVRTX 以独立 wheel 提供、OvPhysX 不依赖 Kit；mjlab 单栈 | 已落地；版本窗口变窄；ROS bridge、XR、livestream 仍需 Isaac Sim |
| E2 | 多求解器统一接口与开放治理 | P3、P23、P26 | Newton 进 Linux Foundation；Isaac Lab 的后端预设与"add physics backend"开发文档 | 接口统一而非能力对等：只有 MJWarp 被官方称为经过验证的主路径，OvPhysX 在 beta2 时点被标"高度实验性" |
| E3 | 静默失败显式化与物理回归基线 | P8、P23、P25 | NaN 守卫与滚动状态缓冲；警告当硬失败；检测到混叠条件时打警告；golden physics values | 零散；没有通用守卫，回归基线靠用户自建 |
| E4 | 引擎级确定性模式 | P9、P32 | Newton 的 `run_to_run` 与 `gpu_to_gpu` | 可用但有代价（传感器不可用、开销无数值）；PhysX 侧 best-effort |
| E5 | 两级渲染、批量 3DGS 与相机 ISP | P12–P15 | Newton Warp 加 OVRTX；高斯渲染 kernel；PPISP；NuRec | 两级已成事实架构；高斯多环境渲染仍逐环境顺序执行 |
| E6 | 非 NVIDIA 硬件与异构算力 | P22 | AMD ROCm 版 Warp 与 MuJoCo Warp；摩尔线程 MUSA；Quadrants；MJX-JAX；CPU 仿真加 GPU 学习 | 多为厂商分支或自述，上游主线仍"为 NVIDIA 优化" |
| E7 | sim-to-sim 门禁、契约化接口与导出产物回放 | P25、P26、P27 | 显式关节与刚体顺序；全矩阵验证；`LeappDeploymentEnv`；parity 阶梯与 preflight | 方法论清晰；官方只完整验证 3 个任务 |
| E8 | 统一评测调用层与云原生编排 | P24、P31、P32 | Isaac Lab-Arena、vla-eval、LeRobot EnvHub、OSMO、Isaac Automator | 调用层统一；成本数据缺失；企业内部 CI 实践无披露 |
| E9 | 资产标准化与多求解器 USD 层 | P16、P17 | URDF importer 写三层；Newton schema resolver；REP 0158 草案；SimReady | 草案阶段；厂商 schema 的标准化状态不明 |
| E10 | 数据引擎工程 | P19、P20 | 脚本专家、MimicGen 与 SkillGen、XR 遥操作、神经轨迹 | 抓放类成熟；接触丰富与可变形未覆盖 |
| E11 | agent skills 与智能体驱动的仿真工作流 | P21、P23、P28 | 仓库内 skills 与 AGENTS.md；MCP 文档服务器；RoboSimStudio | 证据层级低，最强的是轶事 |
| E12 | 系统级软件在环与数字孪生 | P27 | Mega 蓝图：容器化机器人大脑、与真机同接口、调度器建模延迟 | preview；缺独立保真与同步评估 |

### 7.2 值得展开的几条

**E1 与 E2 是同一趋势的两面。** NVIDIA 在 3.0 把 Isaac Sim 降为可选依赖，等于间接承认 Omniverse
运行时本身是采用障碍，mjlab 的卖点正是打在这一点上〔推断〕。Isaac Lab 2026 年的发布节奏是
beta（03-17）、beta2（06-17）、EA（09-16）、GA（GitHub 标注 10-20）〔一手〕
（[IsaacLab releases][il-releases]）；GA 把 LEAPP 策略导出、PhysX 与 Newton 互迁指南与实验性 RL
后训练一并带入。对想把仿真做成产品或云服务的公司，许可边界现在落在 Kit SDK 与 RTX
渲染上而不是物理上，这给了"去 Omniverse"除安装体积之外的第二个商业动机〔推断〕。

**E3 是需求最迫切而供给最零散的方向。** mjlab 的"NaN
守卫加滚动状态缓冲加回放"是目前最直接的框架级回应；Particula 建议的"固定引擎版本、评测前断言、存
golden physics values"说明这些仍靠用户自己搭。最缺的不是新引擎，而是验证基础设施：溢出、NaN、
黑图的自动检测，跨版本物理回归测试，跨求解器一致性测试〔推断〕。

**E6 的现状是"分支的分支"。** AMD 的 ROCm 文档给出 MuJoCo Warp 在 Instinct MI325X、MI350X、MI355X
上的独立分支，标准 PyPI wheel 仍只面向 CUDA〔摘要〕（[AMD ROCm 文档][amd-rocm-mjw]）；摩尔线程的
MuJoCo-Warp-MUSA 开源状态在本轮笔记里口径不一（计划 2026 年 Q1 开源，二手报道称已开源，
未核实仓库），同目录[《国产芯片生态适配》](domestic-accelerator-adaptation.md)对此有更细的一手记录。
Genesis 的 Quadrants 自述面向六个后端，Isaac Lab 3.0 预发布里有 WebAssembly 的 Newton 浏览器演示。
可移植性只是从"硬件锁定"弱化为"分支维护负担"〔推断〕。

**E7 是 2026 年最清晰的方法论进展。** 测试对象必须是将要上机的那份二进制与那条观测管线：Isaac Lab
的 `LeappDeploymentEnv` 与 Sonic 报告的 parity 阶梯是同一思想的两种实现。sim-to-sim
正在从经验性的健全性检查变成带契约的门禁：相同 MDP、显式关节与刚体顺序、PP、PN、NN、NP 全矩阵评估、
逐元素 parity〔推断〕。

**E11 的证据层级很低。** 最强的证据是"一个前沿模型拿到 RoboSimStudio 和一段视频，
约一小时内产出与视频高度吻合的 Newton 仿真"这样的轶事，报道没有给出 GaP 或 VABAR
基准的任何分数〔二手〕（[The Robot Report][rr-goldberg]）；NVIDIA 的 Microduck 案例没有耗时、
成本或真机成功率数字〔公告〕（[Microduck 博客][microduck]）。智能体工作流反过来给仿真器提了新需求：
无头快速启动、稳定 CLI、结构化诊断、参数可解释、失败可观测〔推断〕。

### 7.3 产业与资本信号

| 事件 | 数字 | 等级与来源 |
| --- | --- | --- |
| AMD 收购 World Labs（2026-09-28 宣布） | 约 82 亿美元，全股票；完成状态各来源冲突 | 〔二手〕（[SiliconANGLE][amd-worldlabs]） |
| Genesis AI A 轮（2026-11-17） | 5 亿美元，估值 35 亿美元 | 〔二手〕（[Pipeline Road][genesis-a]） |
| AMI Labs 种子轮（2026-01 报道） | 约 10.3 亿美元 | 〔二手〕（[TechCrunch][ami]） |
| 光轮智能 | 2026-03 合计 10 亿元；其后又报道一轮约 10 亿元，是否同一轮与领投方说法未能对齐 | 〔摘要，公司口径与财经媒体〕（[EqualOcean][lw-funding]） |
| Skild AI | 累计近 17 亿美元（2026-08） | 〔二手〕（[The Robot Report][skild-s1]） |
| Antioch A 轮（2026-09） | 3,200 万美元，云上并行跑标定后的仿真评测 | 〔二手〕（[SiliconANGLE][antioch]） |

资本对"世界模型"的定价远高于对"物理仿真工具"的定价，而真正产生订单的仿真业务是资产、数据与评测服务；
通用仿真器的独立产品空间被挤向开源基础层与云评测服务两端〔推断〕。芯片厂商把仿真当作生态入口：
NVIDIA 用开放治理（Newton 进 Linux Foundation）、开放权重（Cosmos 3）与联盟，AMD 用收购、
移植与参投〔推断〕。

## 八、对照矩阵

### 8.1 痛点 × 框架

本表严格按笔记里的证据填写，不是对各框架的全面评分。符号含义：

- ● 表示有直接一手证据显示该框架受此痛点影响。
- ◐ 表示只有摘要、二手或间接证据。
- ○ 表示有证据显示相对不受影响，或已有针对性缓解。
- — 表示本轮笔记没有证据，不等于没有问题。
- "不适用"指该框架不走这条技术路线。

| 痛点 | Isaac Sim/Lab（PhysX、RTX） | Newton 与 MuJoCo Warp | MuJoCo CPU | MJX-JAX | mjlab 与 Playground | Genesis | SAPIEN/ManiSkill | Drake | Gazebo、Webots、CoppeliaSim |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P1 接触伪影 | ● | ● | ● | ● | ● | ◐ | ◐ | ● | — |
| P3 可变形不成熟或不批量 | ● | ● | ● | ● | ◐ | ◐ | ● | ◐ | — |
| P4 触觉仿真 | ● | ● | — | — | — | — | — | — | — |
| P6 可微缺位 | — | ● | — | ◐ | ◐ | — | — | — | — |
| P8 静默失败 | ● | ● | — | — | ● | — | — | 不适用 | 不适用 |
| P9 非确定性 | ● | ● | ○ | ○ | ● | ○ | ● | — | — |
| P10 吞吐数字自报或有争议 | ● | ● | — | ◐ | ◐ | ● | ● | — | — |
| P11 GPU 批量能力边界 | ● | ● | 不适用 | ● | ● | ◐ | ● | 不适用 | 不适用 |
| P12 写实批量渲染 | ● | ● | ◐ | ◐ | ● | ◐ | ● | — | ● |
| P14 传感器模型 | ● | ◐ | ● | ● | ◐ | ● | — | — | ● |
| P17 格式转换损失 | ● | ● | ● | — | — | — | — | — | — |
| P21 安装与版本钉死 | ● | ◐ | — | ◐ | ○ | ● | ● | ● | ● |
| P22 NVIDIA 硬件或许可锁定 | ● | ● | ○ | ○ | ◐ | ○ | ◐ | — | ◐ |
| P23 破坏性变更 | ● | ● | ● | ● | ◐ | ◐ | — | — | ● |
| P25、P26 调试与跨仿真器 | ● | ● | ◐ | — | ● | ● | — | — | — |
| P27 ROS 2 与部署脱节 | ● | ◐ | — | — | — | ◐ | — | — | ● |

几处单元格的依据：Genesis 与 MJX 在 P9 记 ○，是因为 GPUSimBench
在其任务上测得两者并行与跨运行方差在报告精度内均为 0；MuJoCo CPU 在 P9 记 ○ 依据的是 NVIDIA
综述称其有"a deterministic pipeline"；mjlab 在 P21 记 ○ 依据的是其单命令安装的自述（摘要级）；
Genesis 在 P22 记 ○ 依据的是 Quadrants 多后端的厂商自述；CoppeliaSim 在 P22 的 ◐ 指商业许可而非
NVIDIA 锁定；Gazebo 一列的 P12、P14、P27 依据 2025 综述的能力表与官方对比页。

### 8.2 痛点 × 方向

| 痛点 | 科研方向 | 工程方向 | 最大的余留缺口 |
| --- | --- | --- | --- |
| P1 接触伪影 | R1、R12 | E2 | 同一真实数据上的跨引擎对比 |
| P2 执行器与传动 | R2 | E7 | 热效应；操作任务上的数据成本 |
| P3 可变形与多物理 | R1、R4、R8 | E2 | 参数辨识与真实验证 |
| P4 触觉 | R1、R5 | E5 | 曲面与可变形；横向基准 |
| P5 域随机化上限 | R2 | E10 | 固定真实数据预算下的大规模对比 |
| P6 可微与学习型物理 | R3 | — | 接触丰富操作的真机结果 |
| P7 保真度量缺位 | R12 | E3 | 带力真值的公共数据集 |
| P8 静默失败 | — | E3 | 通用运行时守卫 |
| P9 确定性 | R12 | E4 | 跨 GPU 与跨版本可复现 |
| P10 吞吐不可比 | R12 | E8 | 带渲染负载的独立基准 |
| P11 GPU 批量边界 | R1 | E2、E6 | 刚柔耦合加大规模并行 |
| P12 写实批量渲染 | R6、R7 | E5 | VLA 分辨率下的路径追踪吞吐 |
| P13 视觉 gap | R6、R7、R10 | E5 | 相机成像管线各因素的效应量 |
| P14 传感器模型 | R5 | E5 | 可批量的物理传感器模型 |
| P15 3DGS 与生成式重渲染 | R6、R7 | E5 | 重光照；成本与幻觉率 |
| P16 sim-ready 资产 | R9 | E9 | sim-ready 率基准；许可 |
| P17 格式转换 | — | E9 | 厂商 schema 的标准化 |
| P18 生成内容验证 | R9、R11 | E11 | 可靠的自动评估器 |
| P19 示教与运动数据 | R8、R10 | E10 | 接触丰富与可变形任务的示教 |
| P20 仿真数据价值 | R8、R10 | E10 | 同等成本下的边际贡献对比 |
| P21 安装 | — | E1、E11 | 版本窗口；旧发行版 |
| P22 硬件与许可锁定 | — | E1、E6 | 上游接纳非 CUDA 后端；写实渲染的替代 |
| P23 换代税与版本隐变量 | R12 | E3、E11 | 物理回归基线 |
| P24 规模与云成本 | — | E8 | 公开的单位成本数据 |
| P25 调试与契约 bug | — | E3、E7 | 带名字或 schema 的张量接口 |
| P26 跨仿真器不可移植 | R12 | E2、E7 | 跨引擎一致性数据 |
| P27 部署与系统级脱节 | — | E7、E12 | 控制权交接协议；CI 实践披露 |
| P28 学习曲线 | — | E11 | agent 效果的独立测量 |
| P29 基准饱和与捷径 | R11 | E8 | 防过拟合协议的采用 |
| P30 相关性窄条件 | R6、R8、R11 | E8 | 多本体与非刚体的独立复核 |
| P31 评测不可复现 | R11 | E8 | 参考适配器与约定固化 |
| P32 统计与治理 | R11 | E4、E8 | 中立的长期治理主体 |

P6、P8、P17、P21、P22、P24、P25、P27、P28 没有对应的科研方向或只有工程方向，
这本身说明具身仿真的相当一部分痛点是工程与治理问题而非科学问题〔推断〕。

## 九、对基于 Isaac Lab 3.0 做具身仿真平台的含义与优先级建议

本节全部内容是基于前文证据的推断与建议，不是事实陈述；其中涉及本仓库的判断没有经过实测，
采用前应先做小规模验证。

### 9.1 含义

- **平台的差异化不在引擎，而在"可信"。** 物理引擎层已由 Newton、MuJoCo Warp、PhysX
  三家覆盖并快速迭代，第三方论文也认为云平台"the core challenge is not to redevelop a physics
  engine"（[arXiv 2606.27962][jd-cloud]）。用户侧最痛的是静默失败、版本漂移与评测不可复现，
  这三件事上游都只给了 workaround。
- **多后端是资产也是负债。** Isaac Lab 3.0 的三套物理后端与三套渲染器让本仓库可以按"是否依赖
  Omniverse"分层，但官方只完整验证了 3 个任务的跨后端迁移，参数不可翻译。每增加一个要支持的后端，
  验证矩阵就要相应扩大。
- **上游数值行为不稳定是常态。** Isaac Lab v3.0.0 发布时的目标栈是 Newton 1.6.1 与 Warp 1.17；
  本仓库基线 `944900a93` 已把 Newton 钉到未发版的开发提交（`uv.lock` 记为 1.9.0.dev0），Warp 仍是
  1.17.0，MuJoCo 与 MuJoCo Warp 是 3.17，而上游已到 Warp 1.20.0 与 MuJoCo 4.1.0。Newton 1.6 到 1.8
  之间有改默认接触模型、改应力归一化、默认开 fast-math 这类影响数值的变更。
  跟进上游的每一步都需要物理回归而不只是接口回归。
- **仿真的不可替代区间在收缩并变得更挑剔。** 头部数据配方里仿真集中在全身控制、分布外补强、RL
  后训练与评测筛选，需求从"量大"变成"接触准、可标定、可与真机相关"。平台的优先负载应据此选择。
- **评测层正在向 NVIDIA 生态收敛。** Arena、LeRobot、RoboTwin、光轮、X2Real 都落在 Isaac Lab 上，
  这对基于 Isaac Lab 的平台是可比性红利，同时意味着评测结果对单一厂商的引擎版本与 RTX 硬件形成依赖。

### 9.2 优先级建议

| 优先级 | 建议 | 针对痛点 | 依据要点 |
| --- | --- | --- | --- |
| 高 | 把已知的静默失败条件做成运行时守卫与硬失败：分区混叠条件、PhysX 缓冲警告、接触与约束缓冲使用率、NaN/Inf、相机黑帧与跨环境串图 | P8 | 四类机制均有一手记录，上游缓解停在"打警告"与"人工检查图像" |
| 高 | 建立物理回归基线：对每个受支持的求解器保存固定状态下的滑移、穿透、接触数与任务成功率，升级 Newton、Warp、PhysX、MuJoCo 时强制比对 | P7、P23 | MuJoCo 单项修复即可让评测结果大幅变化；Newton 连续三个版本改数值输出 |
| 高 | 把 sim-to-sim 做成带契约的门禁：显式关节与刚体顺序、全矩阵评估、逐元素而非容差的 parity、导出产物回放 | P25、P26、P27 | 契约 bug 可以"存活数月"并吞掉数百 GPU 小时；checkpoint 只存列位置 |
| 高 | 评测与回归默认开启确定性模式，并按后端实测 run-to-run 方差设定阈值；固定种子、episode 数与适配器并随结果发布 | P9、P31、P32 | GPUSimBench 的分型结果；单个未文档化参数可使成功率摆动 55 个百分点 |
| 中 | 以无 Kit 的 Newton 加 Newton Warp 渲染为默认路径，同时列出仍只在 PhysX 或 Isaac Sim 路径上的功能清单（表面吸盘、视触觉传感器、ROS bridge、XR 等）并逐项决定去留 | P21、P22 | 与同目录三份调研的方向一致；功能缺口见 2.2 与 P4、P27 |
| 中 | 为团队实际使用的相机配置建立自己的吞吐与显存基线，并在配置层校验相机数、分辨率与 spp 的上限 | P12 | 公开基准不覆盖 VLA 分辨率的路径追踪；约 4 GiB 上限在显存充足时也会触发 |
| 中 | 视觉迁移优先投入相机内外参对齐、空间随机化与 ISP 建模，其次才是渲染保真度；3DGS 与生成式重渲染先作为可选外观层评估 | P13、P15 | 现有证据的因素排序；生成式路线缺独立复现与成本数据 |
| 中 | 资产走"一份 USD、多求解器层"并钉死转换器版本，对关键资产做往返与跨读取端一致性检查；自有与可再分发资产单独管理 | P16、P17 | 官方转换器明言不保证往返；质量最好的资产库许可最紧 |
| 低 | 接触丰富与可变形方向以跟踪为主：SolverSteel、SDF 加 hydroelastic、GPU IPC 的 sim-to-real 证据出现后再投入 | P1、P3、P11 | 这些路线目前只有速度声明与集成 |
| 低 | 世界模型作评测器或数据引擎先只做旁路对照，保留物理引擎的真值状态与可判定成败 | P30 | 独立基准结论偏负面；相关性证据多为小规模自评 |
| 低 | 非 NVIDIA 硬件按同目录[《国产芯片生态适配》](domestic-accelerator-adaptation.md)的路线推进，本文不新增结论 | P22 | 非 CUDA 后端仍是厂商分支 |

三条"不要做"：不要用任何厂商或作者自报的 FPS 与加速倍数做选型依据；不要把 LIBERO
类饱和基准的分数当作平台验收标准；不要假设材料系数、迭代数等参数可以在后端之间直接复制。

## 十、证据空白与待验证事项

### 10.1 数字冲突与口径不一

| 事项 | 口径一 | 口径二 | 本文处理 |
| --- | --- | --- | --- |
| ASAP 的最大改进幅度 | 论文结论写"up to 52.7%" | 已读表格中真机踢腿 61.2 到 50.2 mm、分布外动作 159 到 112 mm（约 18% 与 30%），找不到 52.7% 对应项 | 只引用表格数值 |
| Veo 世界模型评测的相关性 | 正文抓取：分布外四轴 Pearson 0.86、MMRV 0.06 | 另一处搜索摘要：8 个策略 Pearson 0.88、MMRV 0.03 | 引用 0.86 与 0.06，0.88 待核 |
| MolmoBot 的 π0.5 零样本基线 | 表格 31.3% | 摘要 39.2% | 两者并列，待核 |
| Cosmos 增强导航的真机成功率 | 摘要 65.3% 到 91.7%（已核实） | 搜索摘要称正文为 54.8% 到 83.3% | 引用摘要数值，正文待核 |
| Isaac Lab 3.0 GA 日期 | GitHub release 标注 2026-10-20 | 第三方称伴随 2026-10-21 的 GTC Berlin（未获官方证实）；论坛公告日期 2026-10-29 | 采用 10-20 |
| Isaac Lab 3.0 GA 默认物理后端 | beta 说明为 PhysX 默认 | GA 安装页称默认装 Newton，快速上手显式用 `physics=newton_mjwarp` | 按"默认安装 Newton"表述，默认预设未明示 |
| MJWarp 对 MJX 的加速倍数 | RTX PRO 6000 Blackwell：252 倍与 475 倍 | RTX 4090：152 倍与 313 倍 | 均为厂商自报，无基线配置 |
| Genesis Franka 吞吐 | 官方 43M FPS | 独立复测 0.29M；复测者后注开自碰撞可达 43M+；GPUSimBench 在 RTX 5070 上约 11.12M | 设置不同，不可互证 |
| Genesis 仿真-真机相关性 | 36Kr：Pearson 0.8996、14 个任务 | 另一报道称未说明测量方法；另有"以 FID 衡量的 reality gap 小 45%"口径 | 标为厂商自报 |
| SIMPLER 相关性 | 原论文 r=0.924 | 独立横评平均 r=0.402 | 被测策略、平台、任务不同，非严格复现 |
| Genie Sim 相关性 | Genie Sim 3.0 论文：R²=0.94 | Genie Sim Benchmark 论文：Pearson 0.9686 | 两篇不同论文，分别引用 |
| Genie Sim 3.0 开源状态 | 新闻稿：资产、数据集、评测代码全部开源 | 论文图注："计划开源" | 口径不一，待核 |
| Isaac Lab-Arena 版本 | 文档版本选择器列出 0.1.0–0.4.0，并有 v0.4 到 v0.5 迁移指南 | 另一处称文档现为 0.3.x；早期公告称 pre-alpha | 是否 GA 未确认 |
| RoboVerse 发布状态 | GitHub API：唯一 release 为 v1.0.0-alpha（2025-08-31） | README：1.0 版日期标为 2026-11-28 | 两者并列 |
| XR 遥操作的 CPU 要求 | 本地文档：Threadripper 7960x | 搜索摘要：Threadripper Pro 5955WX | 采用本地文档 |
| Gazebo Classic EOL 日期 | 2025-01-29 | 2025-01-31 | 写"2025-01" |
| Isaac Sim License FAQ | 6.0.0 版与 6.0.1 版在"内部研发是否仍需 AI Enterprise"上措辞不一致 | 6.2.0 版：内部研发免费 | 以现行版本为准 |
| RoboCasa365 人类示教小时数 | 预训练部分 404 小时 | 同文 4.2 节写 411 小时 | 引用总数 612 小时 |
| RoboTwin 2.0 代码生成增益 | 摘要"10.9% gain" | Table 1 为 62.1 到 71.3（9.2 点） | 引用表格 |
| GR00T-Mimic 合成轨迹数 | 博客 780K | 发布稿"over 750K" | 厂商自报 |
| WorldArena 2.0 被测模型数 | 正文称 12 个 | 表格列了 14 个名字 | 口径不一 |
| AMD 收购 World Labs 完成状态 | 多数来源：待监管批准 | Techzine 标题：已完成 | 写"已宣布" |
| 光轮智能融资 | 2026-03 合计 10 亿元 | 2026-05/06 又报道约 10 亿元；领投方说法冲突；另有 1.45 亿美元口径 | 是否同一轮未确认 |
| 摩尔线程 MuJoCo-Warp-MUSA 开源 | MDC 2025 称计划 2026 年 Q1 开源 | 二手英文报道称已开源；本轮未找到仓库 | 与同目录[《国产芯片生态适配》](domestic-accelerator-adaptation.md)的记录对照后再引用 |
| BEHAVIOR 2025 排名指标 | 规则最初以成功率为主指标 | 榜单实际按 Q-score 排名，且标注 Provisional | 引用 Q-score |

### 10.2 仅厂商或作者自报、未见独立复现的关键结论

| 结论 | 来源性质 | 使用建议 |
| --- | --- | --- |
| Isaac Lab 3.0 渲染器吞吐（Newton Warp 最高、OVRTX 优于 Isaac RTX） | 厂商基准，文件自注工作树不干净 | 只看相对趋势 |
| ManiSkill3"30,000+ FPS"与显存优势 | 作者自测，对比对象为旧版 Isaac Lab | 已过时 |
| MotrixSim、ORCA、DexVerse、MT Lambda 的性能与替代声明 | 厂商口径 | 不作选型依据 |
| UniLab 的 3–10 倍端到端训练效率 | 作者含引擎相关方 | 需独立复现 |
| PolaRiS、X2Real、Genie Sim、GR00T 2 的相关性 0.84–0.97 | 作者或厂商自测 | 视为窄条件下的上界 |
| HydroShear 的 93%、GS-Playground 的 18/20 对 0/20、RoboRender 的 71% | 作者自测，基线由作者搭建 | 等待独立复现 |
| GraspVLA 约 5,000 美元的数据成本、MolmoBot 的吞吐 | 作者自估 | 不含一次性工程成本 |
| GR00T 2 的数据配方与分布外提升 | 厂商白皮书 | 部分任务经挑选 |
| 光轮"100:1"与"价值放大 100–1000 倍" | 厂商 | 营销口径 |
| 世界模型评测器的 0.93–0.99 相关性 | 作者或厂商自评，7–8 个策略 | 排序参考，绝对值不可用 |
| Cosmos 3 在多个基准"开放模型第一" | 新闻稿，不给分数 | 无法核对 |

### 10.3 证据空白

物理与保真：

- 同任务、同真实数据上 MuJoCo、PhysX TGS、Drake、XPBD、IPC 的对比基准。
- 流体、食物、颗粒操作的定量 sim-to-real 结果；Genesis 可变形与 MPM 求解器的独立精度基准。
- 单精度与双精度对 RL 结果的对照研究；迭代数与 sim-to-real 成功率的关系曲线。
- Newton 各求解器的可微状态与梯度质量；PhysX GPU 源码开放的确切日期与范围。

渲染、传感器与数据：

- 瓦片路径追踪在 VLA 分辨率下的 FPS 与每环境显存；RTX 类 GPU 与非 RT 数据中心 GPU 的云价格对比。
- Unity、Unreal 系机器人仿真器与 Genesis 批渲染器的 2025–2026 定量数据。
- 生成式重渲染的幻觉率与单条轨迹推理成本；CloudXR 遥操作的端到端延迟。
- 公开资产缺陷率；每资产、每场景的独立成本；同等成本下仿真数据与真机数据的边际贡献。

工程与产业：

- 机器人公司内部如何用仿真做策略回归与 CI 的一手披露。
- 下游项目迁移到 Isaac Lab 3.0 的工时与失败案例；Isaac Sim 安装体积与 Kit 冷启动时间的测量值。
- 出口管制对中国团队仿真算力选型的具体影响。
- agent skills 对上手时间与迁移成功率的量化影响。
- Drake 的 GPU 路线、Webots 与 CoppeliaSim 的 RL 痛点、O3DE 与 Jolt 的机器人仿真现状、
  社区论坛一手吐槽。

评测与标准：

- 跨多本体、含可变形体或接触丰富任务的独立仿真-真机相关性研究。
- YD/T 6770—2026 全文及其对仿真平台的条款；MjcPhysics 与 Newton schema 的标准化状态。
- 基准代码库的存活率统计；LIBERO-Plus 与 LIBERO-PRO 的采用率。
- 2026 BEHAVIOR Challenge 结果（只见到一篇论文标题）。

### 10.4 待核对清单

对照原文可快速核对：

- [ ] ASAP 论文中"52.7%"的出处。
- [ ] Veo 世界模型评测论文中 0.88 与 0.03 是否存在及其对应的设置。
- [ ] MolmoBot 的 π0.5 基线是 31.3% 还是 39.2%。
- [ ] Cosmos 增强导航论文正文的成功率数字。
- [ ] GPUSimBench 表格中的吞吐与显存数字（本文数值经抓取工具换算）。
- [ ] VLA sim-to-real 实证研究的逐因素成功率（本文数值为抓取工具计算的均值）。
- [ ] DISCOVERSE 论文中的零样本成功率（本文数值来自二手文档站）。
- [ ] RoboVIP 表格的列名与 Cosmos-Transfer2.5 对比设置。

需要在本仓库实测：

- [ ] 确定性模式在代表性任务上的吞吐与显存代价。
- [ ] 团队相机配置下 Newton Warp 与 OVRTX 的吞吐、显存与黑帧阈值。
- [ ] 分区混叠条件在当前锁定的 PhysX 版本上是否仍可复现。
- [ ] PhysX 与 Newton 互迁在团队关心的任务上的成功率落差。
- [ ] Newton 从 1.6.1 升到 1.8.0 对现有任务数值行为的影响。

需要外部核对：

- [ ] Isaac Lab 3.0 GA 的默认物理预设与 GTC Berlin 发布说法。
- [ ] Isaac Lab-Arena 的当前稳定版本、是否 GA、所需 Isaac Sim 版本。
- [ ] NVIDIA 附加许可与 cuRobo 条款原文，尤其资产能否随数据集再分发。
- [ ] 摩尔线程 MuJoCo-Warp-MUSA 的仓库、许可与测试条件。
- [ ] Genesis 生成式框架在 2026 年的发布状态与"89%"相关性的测量方法。
- [ ] ManiSkill 维护重心是否转向商业实体。

## 十一、参考来源

以下按主题列出正文引用过的来源。所有链接均取自本轮研究笔记；同一来源的证据等级见正文对应位置的标记。

Isaac Lab（官方文档、仓库与论文）：

- isaac-sim/IsaacLab： https://github.com/isaac-sim/IsaacLab
- Isaac Lab v3.0.0 release： https://github.com/isaac-sim/IsaacLab/releases/tag/v3.0.0
- Isaac Lab releases： https://github.com/isaac-sim/IsaacLab/releases
- Isaac Lab issues： https://github.com/isaac-sim/IsaacLab/issues
- Isaac Lab issue #8121（GPU articulation 分区混叠）： https://github.com/isaac-sim/IsaacLab/issues/8121
- Isaac Lab issue #8412（RTX 相机黑图）： https://github.com/isaac-sim/IsaacLab/issues/8412
- Isaac Lab PR #8760： https://github.com/isaac-sim/IsaacLab/pull/8760
- Isaac Lab Known Issues： https://isaac-sim.github.io/IsaacLab/main/source/refs/issues.html
- Isaac Lab 迁移指南 migrating.rst： https://github.com/isaac-sim/IsaacLab/blob/main/docs/source/isaaclab/migrating.rst
- Isaac Lab installation.rst： https://github.com/isaac-sim/IsaacLab/blob/main/docs/source/isaaclab/installation.rst
- Isaac Lab reproducibility.rst： https://github.com/isaac-sim/IsaacLab/blob/main/docs/source/how-to/reproducibility.rst
- Isaac Lab solver_differences.rst： https://github.com/isaac-sim/IsaacLab/blob/main/docs/source/concepts/solver_differences.rst
- Isaac Lab ovphysx.rst： https://github.com/isaac-sim/IsaacLab/blob/main/docs/source/concepts/physics-backends/ovphysx.rst
- Isaac Lab Renderers： https://isaac-sim.github.io/IsaacLab/main/source/concepts/renderers.html
- Isaac Lab 环境性能基准 CSV： https://github.com/isaac-sim/IsaacLab/blob/main/docs/source/_static/benchmarks/environment-performance-develop.csv
- Isaac Lab Configure rendering： https://isaac-sim.github.io/IsaacLab/main/source/how-to/configure_rendering.html
- Isaac Lab gear assembly sim-to-real 教程： https://isaac-sim.github.io/IsaacLab/main/source/policy_deployment/02_gear_assembly/gear_assembly_policy.html
- Isaac Lab PhysX 与 Newton 策略互迁指南： https://isaac-sim.github.io/IsaacLab/main/source/how-to/transfer_policies_between_physx_and_newton.html
- Isaac Lab Coupled solvers： https://isaac-sim.github.io/IsaacLab/main/source/concepts/coupled_solvers.html
- Isaac Lab MPM 调参： https://isaac-sim.github.io/IsaacLab/main/source/how-to/solver_tuning_mpm.html
- Isaac Lab PhysX 调参： https://isaac-sim.github.io/IsaacLab/main/source/how-to/solver_tuning_physx.html
- Isaac Lab 视触觉传感器： https://isaac-sim.github.io/IsaacLab/main/source/experimental-features/visuo_tactile_sensor.html
- Isaac Lab Sensors： https://isaac-sim.github.io/IsaacLab/main/source/concepts/sensors/index.html
- Isaac Lab CloudXR 遥操作： https://isaac-sim.github.io/IsaacLab/main/source/how-to/cloudxr_teleoperation.html
- Isaac Lab Multi-GPU 训练： https://isaac-sim.github.io/IsaacLab/main/source/features/multi_gpu.html
- Isaac Lab Agent Skills： https://isaac-sim.github.io/IsaacLab/main/source/developer-tools/agent_skills.html
- Isaac Lab policy_deployment 文档目录： https://github.com/isaac-sim/IsaacLab/tree/main/docs/source/policy_deployment
- NVIDIA 论坛：Isaac Lab 3.0 now available： https://forums.developer.nvidia.com/t/nvidia-isaac-lab-3-0-now-available/387354
- Isaac Lab 论文（arXiv 2511.04831）： https://arxiv.org/html/2511.04831

Isaac Sim、PhysX 与 NVIDIA 生态：

- isaac-sim/IsaacSim： https://github.com/isaac-sim/IsaacSim
- Isaac Sim issues： https://github.com/isaac-sim/IsaacSim/issues
- Isaac Sim Requirements： https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html
- Isaac Sim Known Issues： https://docs.isaacsim.omniverse.nvidia.com/latest/overview/known_issues.html
- Isaac Sim License FAQ 6.2.0： https://docs.isaacsim.omniverse.nvidia.com/6.2.0/common/license-faq.html
- Isaac Sim License FAQ 6.0.1： https://docs.isaacsim.omniverse.nvidia.com/6.0.1/common/license-faq.html
- Isaac Sim 6.0 RTX Sensors 文档： https://docs.isaacsim.omniverse.nvidia.com/6.0.0/sensors/isaacsim_sensors_rtx.html
- NVIDIA 论坛：IsaacSim is not a Robotics Simulator： https://forums.developer.nvidia.com/t/isaacsim-is-not-a-robotics-simulator/335529
- NVIDIA 论坛：URDF importer mimic joint 问题： https://forums.developer.nvidia.com/t/mimic-joint-tag-issues-in-urdf-importer-for-robotiq-2f85-gripper/278937
- NVIDIA 论坛：Rocky Linux 9 与 glibc 2.35： https://forums.developer.nvidia.com/t/isaac-sim-5-1-0-standalone-on-rocky-linux-9-with-user-space-glibc-2-35-no-sudo/352105
- NVIDIA 论坛：RTX 5090 启动崩溃： https://forums.developer.nvidia.com/t/isaac-sim-5-1-0-rc-19-crashes-on-startup-with-rtx-5090-and-nvidia-580-open-driver/374184
- NVIDIA 论坛：DGX Spark 上 GPU 崩溃： https://forums.developer.nvidia.com/t/isaac-sim-6-0-1-gpu-crash-on-dgx-spark-gb10-arm64-driver-595-71-05/376418
- CSDN 对比文章（体积数字，未经官方核实）： https://damodev.csdn.net/6a436145662f9a54cb868053.html
- NVIDIA-Omniverse/PhysX： https://github.com/NVIDIA-Omniverse/PhysX
- Omni Physics known limitations： https://docs.omniverse.nvidia.com/kit/docs/omni_physics/109.0/dev_guide/guides/current_limitations.html
- Isaac Gym - Now Deprecated： https://developer.nvidia.com/isaac-gym
- IsaacGymEnvs： https://github.com/isaac-sim/IsaacGymEnvs
- legged_gym： https://github.com/leggedrobotics/legged_gym
- NVIDIA 论坛：Isaac Gym Preview 4 与 RTX 5080： https://forums.developer.nvidia.com/t/isaac-gym-preview-4-incompatible-with-rtx-5080-blackwell-sm-120-libphysxgpu-64-so-missing-sm-120-kernels/367941/2
- NVIDIA：State of Simulation for Physical AI（Hugging Face 博客）： https://huggingface.co/blog/nvidia/state-of-simulation-for-physical-ai
- arXiv 2606.27962（云原生具身仿真平台）： https://arxiv.org/html/2606.27962
- NVIDIA PhysicalAI-Robotics-NuRec 数据集卡片： https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-NuRec
- NVIDIA OSMO： https://developer.nvidia.com/osmo
- NVIDIA Mega Omniverse Blueprint： https://blogs.nvidia.com/blog/mega-omniverse-blueprint/
- NVIDIA 案例页：Lightwheel： https://www.nvidia.com/en-us/case-studies/lightwheel/

Newton、Warp 与 MuJoCo 系：

- newton-physics/newton： https://github.com/newton-physics/newton
- Newton releases： https://github.com/newton-physics/newton/releases
- Newton issues： https://github.com/newton-physics/newton/issues
- NVIDIA 博客：Newton 1.0（2026-03-16）： https://developer.nvidia.com/blog/newton-adds-contact-rich-manipulation-and-locomotion-capabilities-for-industrial-robotics
- NVIDIA 博客：Newton Beta： https://developer.nvidia.com/blog/train-a-quadruped-locomotion-policy-and-simulate-cloth-manipulation-with-nvidia-isaac-lab-and-newton
- Newton USD Parsing and Schema Resolver： https://newton-physics.github.io/newton/concepts/usd_parsing.html
- mujoco-usd-converter CHANGELOG： https://raw.githubusercontent.com/newton-physics/mujoco-usd-converter/main/CHANGELOG.md
- NVIDIA/warp： https://github.com/NVIDIA/warp
- AMD ROCm：MuJoCo Warp 文档（26.10）： https://rocm.docs.amd.com/projects/mujoco-warp/en/docs-26.10/
- google-deepmind/mujoco： https://github.com/google-deepmind/mujoco
- MuJoCo 4.0 公告： https://github.com/google-deepmind/mujoco/discussions/3773
- MuJoCo releases： https://github.com/google-deepmind/mujoco/releases
- MuJoCo 文档：Computation： https://mujoco.readthedocs.io/en/latest/computation/index.html
- MuJoCo 文档：MJX： https://mujoco.readthedocs.io/en/stable/mjx.html
- MuJoCo 文档：MJWarp： https://mujoco.readthedocs.io/en/latest/mjwarp/
- google-deepmind/mujoco_warp： https://github.com/google-deepmind/mujoco_warp
- mujoco_warp issue #500（可微）： https://github.com/google-deepmind/mujoco_warp/issues/500
- mujoco_warp issue #1510： https://github.com/google-deepmind/mujoco_warp/issues/1510
- mujoco_warp issue #926： https://github.com/google-deepmind/mujoco_warp/issues/926
- mujoco_warp discussion #1337（渲染器）： https://github.com/google-deepmind/mujoco_warp/discussions/1337
- google-deepmind/mujoco_playground： https://github.com/google-deepmind/mujoco_playground
- MuJoCo Playground 论文（arXiv 2502.08844）： https://arxiv.org/html/2502.08844v1
- mujoco_playground issue #224： https://github.com/google-deepmind/mujoco_playground/issues/224
- mujoco_playground issues： https://github.com/google-deepmind/mujoco_playground/issues
- mujocolab/mjlab： https://github.com/mujocolab/mjlab
- mjlab 论文（arXiv 2601.22074）： https://arxiv.org/html/2601.22074
- mjlab issues： https://github.com/mujocolab/mjlab/issues
- unitree_rl_mjlab： https://github.com/unitreerobotics/unitree_rl_mjlab
- The Robot Report：Berkeley 的智能体式机器人编程与 RoboSimStudio： https://www.therobotreport.com/can-ai-agents-program-industrial-robots-without-training-data-berkeley-says-yes/

Genesis、SAPIEN/ManiSkill 与其他引擎：

- Genesis-Embodied-AI/genesis-world： https://github.com/Genesis-Embodied-AI/genesis-world
- genesis-world issues： https://github.com/Genesis-Embodied-AI/genesis-world/issues
- genesis-world issue #2225： https://github.com/Genesis-Embodied-AI/genesis-world/issues/2225
- Stone Tao：How fast is the new hyped Genesis simulator?： https://stoneztao.substack.com/p/the-new-hyped-genesis-simulator-is
- 36Kr：Genesis World 1.0 报道： https://www.36kr.com/p/3828813719130761
- Robotics & Automation News：Genesis World 1.0： https://roboticsandautomationnews.com/2026/06/04/genesis-ai-launches-simulation-platform-to-accelerate-robotics-development/102243/
- Dealroom：Genesis AI open-sources World 1.0： https://app.dealroom.co/news/note/genesis-ai-open-sources-world-1-0-simulation-platform-for-robotics
- mani-skill/ManiSkill： https://github.com/mani-skill/ManiSkill
- ManiSkill issues： https://github.com/mani-skill/ManiSkill/issues
- ManiSkill 安装文档： https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/installation.html
- ManiSkill3 论文（arXiv 2410.00425）： https://arxiv.org/abs/2410.00425
- haosulab/SAPIEN： https://github.com/haosulab/SAPIEN
- SAPIEN issues： https://github.com/haosulab/SAPIEN/issues
- bulletphysics/bullet3： https://github.com/bulletphysics/bullet3
- PyPI pybullet： https://pypi.python.org/pypi/pybullet
- Snyk Advisor：pybullet： https://snyk.io/advisor/python/pybullet
- RobotLocomotion/drake： https://github.com/RobotLocomotion/drake
- Drake hydroelastic user guide： https://drake.mit.edu/doxygen_cxx/group__hydroelastic__user__guide.html
- gazebosim/gz-sim： https://github.com/gazebosim/gz-sim
- gazebosim/gazebo-classic： https://github.com/gazebosim/gazebo-classic
- Gazebo feature comparison： https://gazebosim.org/docs/latest/comparison
- Open Robotics Discourse：Gazebo Classic 11 EOL： https://discourse.openrobotics.org/t/gazebo-classic-11-has-reached-end-of-life/48458
- Open Robotics Discourse：Gazebo Classic End-of-Life： https://discourse.openrobotics.org/t/gazebo-classic-end-of-life/48748
- Open Robotics Discourse：Gazebo Classic 与 ROS 2 Jazzy： https://discourse.openrobotics.org/t/gazebo-classic-end-of-life-ros-2-jazzy/36239
- Open Robotics Discourse：Gazebo 迁移指南与 office hours： https://discourse.openrobotics.org/t/gazebo-migration-guide-office-hours/48770
- cyberbotics/webots： https://github.com/cyberbotics/webots
- Webots issues： https://github.com/cyberbotics/webots/issues
- CoppeliaSim 官网： https://www.coppeliarobotics.com/
- raisimTech/raisimLib： https://github.com/raisimTech/raisimLib
- raisimTech/raisim2Lib： https://github.com/raisimTech/raisim2Lib
- google/brax： https://github.com/google/brax
- dojo-sim/Dojo.jl： https://github.com/dojo-sim/Dojo.jl
- Unity-Robotics-Hub： https://github.com/Unity-Technologies/Unity-Robotics-Hub
- Unity ml-agents： https://github.com/Unity-Technologies/ml-agents
- o3de/o3de： https://github.com/o3de/o3de
- jrouwe/JoltPhysics： https://github.com/jrouwe/JoltPhysics
- MotrixSim 文档： https://motrixsim.readthedocs.io/en/latest/index.html
- Motphys/MotrixLab： https://github.com/Motphys/MotrixLab
- UniLab 论文（arXiv 2605.30313）： https://arxiv.org/html/2605.30313v2
- RoboVerseOrg/RoboVerse： https://github.com/RoboVerseOrg/RoboVerse
- PolySim（arXiv 2510.01708）： https://arxiv.org/pdf/2510.01708
- AirSim 归档公告： https://microsoft.github.io/AirSim/index.html
- arXiv 2608.20111（指出 CARLA 分数绑定自身分布的综述）： https://arxiv.org/pdf/2608.20111
- A Review of Nine Physics Engines for RL Research（arXiv 2407.08590）： https://arxiv.org/abs/2407.08590
- Particula Tech：Isaac Lab vs MuJoCo vs Genesis： https://particula.tech/blog/isaac-lab-vs-mujoco-vs-genesis-robot-training-data
- GPUSimBench（arXiv 2607.13059）： https://huggingface.co/papers/2607.13059

综述与立场论文：

- Survey on Physics Engines, Simulation Frameworks, and Benchmarks for Robot Learning： https://www.ias.informatik.tu-darmstadt.de/uploads/Team/NicoBohlinger/Survey_on_Simulators_for_RobtoLearning.pdf
- The Reality Gap in Robotics（arXiv 2510.20808）： https://arxiv.org/html/2510.20808
- 灵巧操作 113 篇论文综述（arXiv 2610.33486）： https://arxiv.org/html/2610.33486
- 3D Generation for Embodied AI and Robotic Simulation: A Survey（arXiv 2604.26509）： https://arxiv.org/html/2604.26509v1
- 具身基准构建综述（arXiv 2606.12207）： https://arxiv.org/html/2606.12207v1
- Contact Models in Robotics: a Comparative Analysis（arXiv 2304.06372）： https://arxiv.org/html/2304.06372v3
- 可变形操作仿真展望（arXiv 2602.22998）： https://arxiv.org/html/2602.22998v1
- Video Models as Generative Renderers（arXiv 2612.02428）： https://arxiv.org/html/2612.02428
- How Should World Models Be Evaluated?（arXiv 2606.15032）： https://arxiv.org/html/2606.15032v1
- Robots Need More Than VLAs & World Models（arXiv 2606.06556）： https://arxiv.org/html/2606.06556v1
- VLA 评测综述（Preprints 202606.0425，未同行评审）： https://www.preprints.org/manuscript/202606.0425

物理保真、执行器、可变形与触觉：

- IndustReal（arXiv 2305.17110）： https://arxiv.org/abs/2305.17110
- NVIDIA 博客：AutoMate： https://developer.nvidia.com/blog/training-sim-to-real-transferable-robotic-assembly-skills-over-diverse-geometries
- FORGE（arXiv 2408.04587）： https://arxiv.org/html/2408.04587v2
- Acosta 等：对照真实撞击数据验证接触仿真（arXiv 2110.00541）： https://arxiv.org/abs/2110.00541
- ASAP（arXiv 2502.01143）： https://arxiv.org/html/2502.01143v3
- Contact-UAN（arXiv 2610.18991）： https://arxiv.org/abs/2610.18991
- 闭链腿仿真器侧归一化 S3N（arXiv 2608.01697）： https://arxiv.org/abs/2608.01697
- BeyondMimic（arXiv 2508.08241）： https://arxiv.org/html/2508.08241v4
- 字节 Seed 灵巧手论文（arXiv 2601.02778）： https://arxiv.org/html/2601.02778
- 腱绳力 transformer 模型（arXiv 2603.04351）： https://arxiv.org/abs/2603.04351
- Contact-Aware Neural Dynamics（arXiv 2601.12796）： https://arxiv.org/html/2601.12796v1
- 布料 real-to-sim 评测（arXiv 2503.16310）： https://arxiv.org/abs/2503.16310
- PhysTwin（arXiv 2503.17973）： https://arxiv.org/abs/2503.17973
- 软体数字孪生加高斯泼溅评测（arXiv 2511.04665）： https://arxiv.org/pdf/2511.04665
- Bifrost 博客：sim-to-real correlation（二手综述）： https://www.bifrost.ai/blog/sim-to-real-correlation-robot-policy-evaluation/
- HydroShear（arXiv 2603.00446）： https://arxiv.org/html/2603.00446
- Taccel（arXiv 2504.12908）： https://arxiv.org/abs/2504.12908v2
- Tac2Real（arXiv 2603.28475）： https://arxiv.org/abs/2603.28475
- 测量与随机化的预算研究（arXiv 2606.22062）： https://arxiv.org/abs/2606.22062
- Learning Deployable Locomotion Control via Differentiable Simulation（arXiv 2404.02887）： https://arxiv.org/html/2404.02887v2
- DiffMJX（arXiv 2506.14186）： https://www.arxiv.org/pdf/2506.14186
- FlashNeRD（arXiv 2610.09130）： https://arxiv.org/abs/2610.09130
- libuipc： https://spirimirror.github.io/libuipc-web/
- IsaacIPC 预印本（arXiv 2603.08079）： https://arxiv.org/abs/2603.08079

渲染、传感器、Real2Sim 与生成式重渲染：

- VIRAL（arXiv 2511.15200）： https://arxiv.org/html/2511.15200v1
- GaussGym（arXiv 2510.15352）： https://arxiv.org/html/2510.15352v1
- GS-Playground（arXiv 2604.25459）： https://arxiv.org/html/2604.25459v2
- Grounding Sim-to-Real Generalization（arXiv 2603.22876）： https://arxiv.org/abs/2603.22876
- Sim-and-Real Co-Training（arXiv 2503.24361）： https://arxiv.org/abs/2503.24361
- PolaRiS（arXiv 2512.16881）： https://arxiv.org/abs/2512.16881
- RoboRender（arXiv 2610.09254）： https://arxiv.org/abs/2610.09254
- 纯仿真训练的世界-动作模型（arXiv 2606.31101）： https://arxiv.org/abs/2606.31101
- EVIS 事件相机仿真（arXiv 2607.08098）： https://arxiv.org/abs/2607.08098
- SimWeaver（arXiv 2606.15338）： https://arxiv.org/abs/2606.15338
- SplatSim（arXiv 2409.10161）： https://arxiv.org/abs/2409.10161
- Kaedim 重建配方对照预印本（arXiv 2610.00731）： https://arxiv.org/html/2610.00731v1
- Real-is-Sim（arXiv 2504.03597）： https://arxiv.org/abs/2504.03597
- Cosmos 2.5 论文（arXiv 2511.00062）： https://arxiv.org/html/2511.00062
- RoboVIP（arXiv 2601.05241）： https://arxiv.org/pdf/2601.05241
- Cosmos 增强数字孪生导航训练（arXiv 2610.28432）： https://arxiv.org/abs/2610.28432v1
- 多视角外观增强对照研究（arXiv 2611.17751）： https://arxiv.org/abs/2611.17751
- DISCOVERSE（arXiv 2507.21981）： https://arxiv.org/abs/2507.21981
- DISCOVERSE 文档站： https://voyager-xi.github.io/DISCOVERSE-doc

资产、场景、任务与数据：

- RoboTwin 2.0（arXiv 2506.18088）： https://arxiv.org/abs/2506.18088
- RoboCasa365（arXiv 2603.04356）： https://arxiv.org/html/2603.04356v1
- LightwheelAI/Lightwheel-simready-asset： https://github.com/LightwheelAI/Lightwheel-simready-asset
- OmniGibson asset_utils 文档： https://behavior.stanford.edu/reference/utils/asset_utils.html
- ArtLabs：SimReady 自动化（厂商）： https://simready.artlabs.ai/resources/how-to-create-simready-assets-without-manual-modeling
- ArtVIP（arXiv 2506.04941）： https://arxiv.org/html/2506.04941v2
- SceneSmith（arXiv 2602.09153）： https://arxiv.org/html/2602.09153v1
- MolmoBot（arXiv 2603.16861）： https://arxiv.org/html/2603.16861v1
- RDA: Reward Design Agent（arXiv 2606.01672）： https://arxiv.org/html/2606.01672v1
- RoboGen（arXiv 2311.01455）： https://arxiv.org/pdf/2311.01455
- Scaling Sim-to-Real VLA RL with Generative 3D Worlds（arXiv 2603.18532）： https://arxiv.org/abs/2603.18532
- ACDC 数字表亲（arXiv 2410.07408）： https://arxiv.org/html/2410.07408v2
- MimicGen（arXiv 2310.17596）： https://arxiv.org/pdf/2310.17596
- GraspVLA（arXiv 2505.03233）： https://arxiv.org/html/2505.03233v3
- PHUMA（arXiv 2510.26236）： https://arxiv.org/pdf/2510.26236
- Sergey Levine：Sporks of AGI： https://sergeylevine.substack.com/p/sporks-of-agi
- Generalist AI：GEN-0 博客： https://generalistai.com/blog/nov-04-2025-GEN-0
- Ken Goldberg：Science Robotics 2025-08： https://autolab.berkeley.edu/assets/publications/media/GOFE-Can-Close-the-100000-Year-Robot-Data-Gap-Science-Robotics-Aug-2025-scirobotics.aea7390.pdf
- SVRC：Robot Data Collection Cost in 2026（厂商）： https://roboticscenter.ai/en/blog/robot-data-collection-cost
- 虎嗅（2026-10-25）：数据工厂与仿真数据： https://www.huxiu.com/article/4900321.html

平台、benchmark 与评测：

- facebookresearch/habitat-lab： https://github.com/facebookresearch/habitat-lab
- allenai/ai2thor： https://github.com/allenai/ai2thor
- BEHAVIOR-1K（arXiv 2403.09227）： https://arxiv.org/abs/2403.09227
- BEHAVIOR Challenge 2025 榜单存档： https://behavior.stanford.edu/challenge/archive/2025/leaderboard.html
- What Are We Actually Benchmarking in Robot Manipulation?（arXiv 2606.04233）： https://arxiv.org/html/2606.04233
- vla-eval（arXiv 2603.13966）： https://arxiv.org/html/2603.13966
- Meta-World+（arXiv 2505.11289）： https://arxiv.org/html/2505.11289v2
- stepjam/PyRep： https://github.com/stepjam/PyRep
- SIMPLER（arXiv 2405.05941）： https://arxiv.org/abs/2405.05941
- HumanoidBench（arXiv 2403.10506）： https://arxiv.org/pdf/2403.10506
- BiGym 2.0（arXiv 2610.07594）： https://arxiv.org/pdf/2610.07594
- Isaac Lab-Arena 文档： https://isaac-sim.github.io/IsaacLab-Arena/main/pages/motivation/motivation.html
- NVIDIA Isaac Lab-Arena 页面： https://developer.nvidia.com/isaac/lab-arena
- NVIDIA 博客：Isaac Lab-Arena： https://developer.nvidia.com/blog/simplify-generalist-robot-policy-evaluation-in-simulation-with-nvidia-isaac-lab-arena
- X2Real（arXiv 2609.27449）： https://arxiv.org/abs/2609.27449
- REALM（arXiv 2512.19562）： https://arxiv.org/abs/2512.19562v1
- nuPlan 开环与闭环研究（arXiv 2306.07962）： https://arxiv.org/html/2306.07962v1
- RoboArena（arXiv 2506.18123）： https://arxiv.org/html/2506.18123v2
- LIBERO-Plus（arXiv 2510.13626）： https://arxiv.org/html/2510.13626v3
- LIBERO-PRO（arXiv 2510.03827）： https://arxiv.org/html/2510.03827v2
- A Practical Recipe Towards Improving Sim-and-Real Correlation for VLA Evaluation（arXiv 2606.10366）： https://arxiv.org/abs/2606.10366
- Genie Sim 3.0（arXiv 2601.02078）： https://arxiv.org/html/2601.02078v2
- Genie Sim Benchmark（arXiv 2611.15020）： https://arxiv.org/pdf/2611.15020
- Colosseum（arXiv 2402.08191）： https://arxiv.org/abs/2402.08191
- Runway：Accelerating robot policy evaluation： https://runwayml.com/research/accelerating-robot-policy-evaluation
- SC3-Eval（arXiv 2606.18610）： https://arxiv.org/html/2606.18610
- 用质量多样性环境生成对 VLA 红队（arXiv 2610.14415）： https://arxiv.org/pdf/2610.14415

世界模型与前沿：

- Evaluating Gemini Robotics Policies in a Veo World Simulator（arXiv 2512.10675）： https://arxiv.org/html/2512.10675v2
- WorldArena 2.0（arXiv 2605.17912）： https://arxiv.org/html/2605.17912v1
- GigaWorld-1（arXiv 2607.02642）： https://arxiv.org/abs/2607.02642
- Ctrl-World（arXiv 2510.10125）： https://arxiv.org/html/2510.10125v3
- Interactive World Simulator（arXiv 2603.08546）： https://arxiv.org/html/2603.08546
- DreamZero（arXiv 2602.15922）： https://arxiv.org/html/2602.15922
- 1X：World Model self-learning： https://www.1x.tech/discover/world-model-self-learning
- DeepMind：Genie 4： https://deepmind.google/blog/genie-4-a-new-generation-of-world-simulation/
- Jim Fan 演讲摘要（二手）： https://dev.to/yks/vlas-are-dead-long-live-world-action-models-a-summary-of-jim-fans-robotics-end-game-talk-28pb
- WAIC 2026 世界模型论坛记录（二手）： https://dev.to/yuan_leon_c6eefdcc3877be0/waic-2026-world-model-debate-six-embodied-ai-teams-on-physics-benchmarks-and-deployment-dpf
- NVIDIA GEAR：GR00T 2： https://research.nvidia.com/labs/gear/gr00t-2
- SONIC（arXiv 2511.07820）： https://arxiv.org/html/2511.07820v2
- RL-Co（arXiv 2602.12628）： https://arxiv.org/abs/2602.12628

工程实践、部署与产业：

- Porting NVIDIA Sonic to the AgiBot X2 Ultra（PDF）： https://sonic-agibot-x2.github.io/static/pdfs/sonic-agibot-x2-port.pdf
- Booster Gym（arXiv 2506.15132）： https://arxiv.org/pdf/2506.15132
- Unitree G1 部署论文（arXiv 2510.14952）： https://arxiv.org/pdf/2510.14952
- SiliconANGLE：Antioch A 轮： https://siliconangle.com/2026/09/08/antioch-raises-32m-to-move-robot-testing-into-simulation/
- NVIDIA 博客：用 AI 智能体教 Microduck 行走： https://developer.nvidia.com/blog/using-ai-agents-to-teach-robots-like-microduck-to-walk-in-simulation/
- SiliconANGLE：AMD 收购 World Labs： https://siliconangle.com/2026/09/28/amd-acquires-world-model-developer-world-labs-for-8-2B/
- Pipeline Road：Genesis AI A 轮： https://pipelineroad.com/news/20261117-genesis-ai-raises-500m-series-a-at-3-5b-valuation-for-factor
- TechCrunch：AMI Labs： https://www.techcrunch.com/2026/01/23/whos-behind-ami-labs-yann-lecuns-world-model-startup/
- The Robot Report：Skild AI S1： https://www.therobotreport.com/skild-ai-unveils-s1-flagship-robot-foundation-model/
- EqualOcean：光轮智能融资： https://equalocean.com/news/2026031121786

国内生态与政策：

- GRUtopia（arXiv 2407.10943）： https://arxiv.org/abs/2407.10943
- InternUtopia 安装文档： https://internrobotics.github.io/user_guide/internutopia
- 北京商报转载：银河通用合成数据占比： https://www.ncsti.gov.cn/kjdt/xwjj/202505/t20250528_206113.html
- unitree_sim_isaaclab： https://github.com/unitreerobotics/unitree_sim_isaaclab
- 凤凰科技：MotrixSim 1.0 发布： https://tech.ifeng.com/c/8y6EFmtBiuy
- 科技日报：松应科技 ORCA： https://www.stdaily.com/web/gdxw/2026-04/02/content_497070.html
- IT之家：跨维智能 DexVerse： https://www.ithome.com/0/826/024.htm
- 量子位：摩尔线程 MT Lambda： https://www.qbitai.com/2026/05/420084.html
- 36氪：群核 SpatialVerse： https://www.36kr.com/p/3045483903601545
- 腾讯 Tairos 官网： https://tairos.tencent.com/en-US
- 澎湃：信通院训练场报告与实景实训专项行动： https://m.thepaper.cn/newsDetail_forward_33815394
- 新华网（2026-06-01）：YD/T 6770—2026 实施： https://www.news.cn/fortune/20260601/cdda1c7f6c3046699fe32b04683e27b4/c.html
- 新华网（2026-08-05）：具身智能数据集质量标准： https://www.news.cn/tech/20260805/5ffc17774ad348e7830e32e90c747374/c.html
- 新华网（2026-03-02）：标准体系（2026 版）： https://www.news.cn/tech/20260302/3d0ff411d1d94995b4f0277d29e58e19/c.html
- AI Weekly 转述 WSJ：中国机器人公司与 NVIDIA： https://aiweekly.co/alerts/wsj-chinese-robot-makers-now-run-on-nvidia-silicon-as-physical-ai-hits-10b
- The Register（2025-09-18）： https://www.theregister.com/2025/09/18/nvidia_china_ai_ban/
- PC Gamer：H200 进口报道： https://www.pcgamer.com/hardware/graphics-cards/china-reportedly-approves-imports-of-nvidias-h200-gpu-but-the-us-government-may-cap-exports-to-individual-chinese-companies
- CSDN 行业文章（可信度低）： https://damodev.csdn.net/6aaa0e6ccf836948fcd25a8e.html
- 虎嗅：银河通用合成数据路线评论： https://www.huxiu.com/article/4892302.html

[is-repo]: https://github.com/isaac-sim/IsaacSim
[il-rel]: https://github.com/isaac-sim/IsaacLab/releases/tag/v3.0.0
[physx-repo]: https://github.com/NVIDIA-Omniverse/PhysX
[newton-repo]: https://github.com/newton-physics/newton
[warp-repo]: https://github.com/NVIDIA/warp
[mujoco-repo]: https://github.com/google-deepmind/mujoco
[mjwarp-repo]: https://github.com/google-deepmind/mujoco_warp
[pg-repo]: https://github.com/google-deepmind/mujoco_playground
[mjlab-repo]: https://github.com/mujocolab/mjlab
[genesis-repo]: https://github.com/Genesis-Embodied-AI/genesis-world
[ms-repo]: https://github.com/mani-skill/ManiSkill
[sapien-repo]: https://github.com/haosulab/SAPIEN
[bullet]: https://github.com/bulletphysics/bullet3
[drake-repo]: https://github.com/RobotLocomotion/drake
[gz-sim]: https://github.com/gazebosim/gz-sim
[gz-classic]: https://github.com/gazebosim/gazebo-classic
[webots]: https://github.com/cyberbotics/webots
[coppelia]: https://www.coppeliarobotics.com/
[raisim1]: https://github.com/raisimTech/raisimLib
[raisim2]: https://github.com/raisimTech/raisim2Lib
[brax]: https://github.com/google/brax
[dojo]: https://github.com/dojo-sim/Dojo.jl
[unity-hub]: https://github.com/Unity-Technologies/Unity-Robotics-Hub
[mlagents]: https://github.com/Unity-Technologies/ml-agents
[o3de]: https://github.com/o3de/o3de
[jolt]: https://github.com/jrouwe/JoltPhysics
[motrixlab]: https://github.com/Motphys/MotrixLab
[roboverse-repo]: https://github.com/RoboVerseOrg/RoboVerse
[is-req]: https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html
[is-known]: https://docs.isaacsim.omniverse.nvidia.com/latest/overview/known_issues.html
[is-issues]: https://github.com/isaac-sim/IsaacSim/issues
[is-faq620]: https://docs.isaacsim.omniverse.nvidia.com/6.2.0/common/license-faq.html
[is-faq601]: https://docs.isaacsim.omniverse.nvidia.com/6.0.1/common/license-faq.html
[jd-cloud]: https://arxiv.org/html/2606.27962
[nv-forum-notsim]: https://forums.developer.nvidia.com/t/isaacsim-is-not-a-robotics-simulator/335529
[csdn-size]: https://damodev.csdn.net/6a436145662f9a54cb868053.html
[il-migrating]: https://github.com/isaac-sim/IsaacLab/blob/main/docs/source/isaaclab/migrating.rst
[il-8121]: https://github.com/isaac-sim/IsaacLab/issues/8121
[il-known]: https://isaac-sim.github.io/IsaacLab/main/source/refs/issues.html
[il-8412]: https://github.com/isaac-sim/IsaacLab/issues/8412
[il-repro]: https://github.com/isaac-sim/IsaacLab/blob/main/docs/source/how-to/reproducibility.rst
[il-paper]: https://arxiv.org/html/2511.04831
[il-issues-gh]: https://github.com/isaac-sim/IsaacLab/issues
[il-install]: https://github.com/isaac-sim/IsaacLab/blob/main/docs/source/isaaclab/installation.rst
[il-ovphysx]: https://github.com/isaac-sim/IsaacLab/blob/main/docs/source/concepts/physics-backends/ovphysx.rst
[il-solverdiff]: https://github.com/isaac-sim/IsaacLab/blob/main/docs/source/concepts/solver_differences.rst
[physx-limits]: https://docs.omniverse.nvidia.com/kit/docs/omni_physics/109.0/dev_guide/guides/current_limitations.html
[mjlab-paper]: https://arxiv.org/html/2601.22074
[survey-tud]: https://www.ias.informatik.tu-darmstadt.de/uploads/Team/NicoBohlinger/Survey_on_Simulators_for_RobtoLearning.pdf
[isaacgym]: https://developer.nvidia.com/isaac-gym
[isaacgymenvs]: https://github.com/isaac-sim/IsaacGymEnvs
[legged-gym]: https://github.com/leggedrobotics/legged_gym
[isaacgym-5080]: https://forums.developer.nvidia.com/t/isaac-gym-preview-4-incompatible-with-rtx-5080-blackwell-sm-120-libphysxgpu-64-so-missing-sm-120-kernels/367941/2
[newton-blog]: https://developer.nvidia.com/blog/newton-adds-contact-rich-manipulation-and-locomotion-capabilities-for-industrial-robotics
[newton-rel]: https://github.com/newton-physics/newton/releases
[newton-issues]: https://github.com/newton-physics/newton/issues
[rr-goldberg]: https://www.therobotreport.com/can-ai-agents-program-industrial-robots-without-training-data-berkeley-says-yes/
[amd-rocm-mjw]: https://rocm.docs.amd.com/projects/mujoco-warp/en/docs-26.10/
[particula]: https://particula.tech/blog/isaac-lab-vs-mujoco-vs-genesis-robot-training-data
[mj4]: https://github.com/google-deepmind/mujoco/discussions/3773
[mj-rel]: https://github.com/google-deepmind/mujoco/releases
[mj-comp]: https://mujoco.readthedocs.io/en/latest/computation/index.html
[pg-paper]: https://arxiv.org/html/2502.08844v1
[mjx-docs]: https://mujoco.readthedocs.io/en/stable/mjx.html
[mjwarp-docs]: https://mujoco.readthedocs.io/en/latest/mjwarp/
[mjw-500]: https://github.com/google-deepmind/mujoco_warp/issues/500
[mjw-1510]: https://github.com/google-deepmind/mujoco_warp/issues/1510
[mjw-926]: https://github.com/google-deepmind/mujoco_warp/issues/926
[mjw-1337]: https://github.com/google-deepmind/mujoco_warp/discussions/1337
[pg-224]: https://github.com/google-deepmind/mujoco_playground/issues/224
[pg-issues]: https://github.com/google-deepmind/mujoco_playground/issues
[mjlab-issues]: https://github.com/mujocolab/mjlab/issues
[stonetao]: https://stoneztao.substack.com/p/the-new-hyped-genesis-simulator-is
[kr36-genesis]: https://www.36kr.com/p/3828813719130761
[genesis-ran]: https://roboticsandautomationnews.com/2026/06/04/genesis-ai-launches-simulation-platform-to-accelerate-robotics-development/102243/
[dealroom]: https://app.dealroom.co/news/note/genesis-ai-open-sources-world-1-0-simulation-platform-for-robotics
[genesis-issues]: https://github.com/Genesis-Embodied-AI/genesis-world/issues
[genesis-2225]: https://github.com/Genesis-Embodied-AI/genesis-world/issues/2225
[gpusimbench]: https://huggingface.co/papers/2607.13059
[ms-install]: https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/installation.html
[ms3-paper]: https://arxiv.org/abs/2410.00425
[ms-issues]: https://github.com/mani-skill/ManiSkill/issues
[sapien-issues]: https://github.com/haosulab/SAPIEN/issues
[pybullet-pypi]: https://pypi.python.org/pypi/pybullet
[snyk]: https://snyk.io/advisor/python/pybullet
[hf-state]: https://huggingface.co/blog/nvidia/state-of-simulation-for-physical-ai
[drake-hydro]: https://drake.mit.edu/doxygen_cxx/group__hydroelastic__user__guide.html
[gz-eol]: https://discourse.openrobotics.org/t/gazebo-classic-11-has-reached-end-of-life/48458
[gz-jazzy]: https://discourse.openrobotics.org/t/gazebo-classic-end-of-life-ros-2-jazzy/36239
[gz-office]: https://discourse.openrobotics.org/t/gazebo-migration-guide-office-hours/48770
[gz-compare]: https://gazebosim.org/docs/latest/comparison
[webots-issues]: https://github.com/cyberbotics/webots/issues
[nine-engines]: https://arxiv.org/abs/2407.08590
[airsim]: https://microsoft.github.io/AirSim/index.html
[carla-survey]: https://arxiv.org/pdf/2608.20111
[motrix-docs]: https://motrixsim.readthedocs.io/en/latest/index.html
[unilab]: https://arxiv.org/html/2605.30313v2
[polysim]: https://arxiv.org/pdf/2510.01708
[unitree-mjlab]: https://github.com/unitreerobotics/unitree_rl_mjlab
[lelidec]: https://arxiv.org/html/2304.06372v3
[industreal]: https://arxiv.org/abs/2305.17110
[automate]: https://developer.nvidia.com/blog/training-sim-to-real-transferable-robotic-assembly-skills-over-diverse-geometries
[forge]: https://arxiv.org/html/2408.04587v2
[il-gear]: https://isaac-sim.github.io/IsaacLab/main/source/policy_deployment/02_gear_assembly/gear_assembly_policy.html
[reality-gap]: https://arxiv.org/html/2510.20808
[asap]: https://arxiv.org/html/2502.01143v3
[contact-uan]: https://arxiv.org/abs/2610.18991
[s3n]: https://arxiv.org/abs/2608.01697
[seed-hand]: https://arxiv.org/html/2601.02778
[il-transfer]: https://isaac-sim.github.io/IsaacLab/main/source/how-to/transfer_policies_between_physx_and_newton.html
[beyondmimic]: https://arxiv.org/html/2508.08241v4
[tendon]: https://arxiv.org/abs/2603.04351
[deform-persp]: https://arxiv.org/html/2602.22998v1
[il-coupled]: https://isaac-sim.github.io/IsaacLab/main/source/concepts/coupled_solvers.html
[il-mpm]: https://isaac-sim.github.io/IsaacLab/main/source/how-to/solver_tuning_mpm.html
[fabric-r2s]: https://arxiv.org/abs/2503.16310
[soft-gs-eval]: https://arxiv.org/pdf/2511.04665
[bifrost]: https://www.bifrost.ai/blog/sim-to-real-correlation-robot-policy-evaluation/
[hydroshear]: https://arxiv.org/html/2603.00446
[taccel]: https://arxiv.org/abs/2504.12908v2
[dex-survey]: https://arxiv.org/html/2610.33486
[il-tactile]: https://isaac-sim.github.io/IsaacLab/main/source/experimental-features/visuo_tactile_sensor.html
[budget]: https://arxiv.org/abs/2606.22062
[diffsim-loco]: https://arxiv.org/html/2404.02887v2
[flashnerd]: https://arxiv.org/abs/2610.09130
[diffmjx]: https://www.arxiv.org/pdf/2506.14186
[acosta]: https://arxiv.org/abs/2110.00541
[il-renderers]: https://isaac-sim.github.io/IsaacLab/main/source/concepts/renderers.html
[il-physx-tune]: https://isaac-sim.github.io/IsaacLab/main/source/how-to/solver_tuning_physx.html
[il-pr8760]: https://github.com/isaac-sim/IsaacLab/pull/8760
[newton-beta-blog]: https://developer.nvidia.com/blog/train-a-quadruped-locomotion-policy-and-simulate-cloth-manipulation-with-nvidia-isaac-lab-and-newton
[il-bench-csv]: https://github.com/isaac-sim/IsaacLab/blob/main/docs/source/_static/benchmarks/environment-performance-develop.csv
[viral]: https://arxiv.org/html/2511.15200v1
[il-render-cfg]: https://isaac-sim.github.io/IsaacLab/main/source/how-to/configure_rendering.html
[gaussgym]: https://arxiv.org/html/2510.15352v1
[gsplayground]: https://arxiv.org/html/2604.25459v2
[grounding-vla]: https://arxiv.org/abs/2603.22876
[cotrain]: https://arxiv.org/abs/2503.24361
[polaris]: https://arxiv.org/abs/2512.16881
[roborender]: https://arxiv.org/abs/2610.09254
[sim-only-wam]: https://arxiv.org/abs/2606.31101
[is-rtx-sensors]: https://docs.isaacsim.omniverse.nvidia.com/6.0.0/sensors/isaacsim_sensors_rtx.html
[il-sensors]: https://isaac-sim.github.io/IsaacLab/main/source/concepts/sensors/index.html
[evis]: https://arxiv.org/abs/2607.08098
[simweaver]: https://arxiv.org/abs/2606.15338
[splatsim]: https://arxiv.org/abs/2409.10161
[nurec-card]: https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-NuRec
[kaedim]: https://arxiv.org/html/2610.00731v1
[cosmos25]: https://arxiv.org/html/2511.00062
[robovip]: https://arxiv.org/pdf/2601.05241
[multiview-aug]: https://arxiv.org/abs/2611.17751
[discoverse-doc]: https://voyager-xi.github.io/DISCOVERSE-doc
[genrender-survey]: https://arxiv.org/html/2612.02428
[3dgen-survey]: https://arxiv.org/html/2604.26509v1
[robotwin2]: https://arxiv.org/abs/2506.18088
[robocasa365]: https://arxiv.org/html/2603.04356v1
[lw-assets]: https://github.com/LightwheelAI/Lightwheel-simready-asset
[og-assets]: https://behavior.stanford.edu/reference/utils/asset_utils.html
[artlabs]: https://simready.artlabs.ai/resources/how-to-create-simready-assets-without-manual-modeling
[artvip]: https://arxiv.org/html/2506.04941v2
[mjusd-changelog]: https://raw.githubusercontent.com/newton-physics/mujoco-usd-converter/main/CHANGELOG.md
[nv-forum-mimic]: https://forums.developer.nvidia.com/t/mimic-joint-tag-issues-in-urdf-importer-for-robotiq-2f85-gripper/278937
[newton-usd-parse]: https://newton-physics.github.io/newton/concepts/usd_parsing.html
[scenesmith]: https://arxiv.org/html/2602.09153v1
[molmobot]: https://arxiv.org/html/2603.16861v1
[rda]: https://arxiv.org/html/2606.01672v1
[behavior-lb]: https://behavior.stanford.edu/challenge/archive/2025/leaderboard.html
[bench-survey]: https://arxiv.org/html/2606.12207v1
[gen3d-rl]: https://arxiv.org/abs/2603.18532
[acdc]: https://arxiv.org/html/2410.07408v2
[mimicgen]: https://arxiv.org/pdf/2310.17596
[graspvla]: https://arxiv.org/html/2505.03233v3
[il-cloudxr]: https://isaac-sim.github.io/IsaacLab/main/source/how-to/cloudxr_teleoperation.html
[phuma]: https://arxiv.org/pdf/2510.26236
[levine-sporks]: https://sergeylevine.substack.com/p/sporks-of-agi
[gen0]: https://generalistai.com/blog/nov-04-2025-GEN-0
[goldberg]: https://autolab.berkeley.edu/assets/publications/media/GOFE-Can-Close-the-100000-Year-Robot-Data-Gap-Science-Robotics-Aug-2025-scirobotics.aea7390.pdf
[gr00t2]: https://research.nvidia.com/labs/gear/gr00t-2
[svrc]: https://roboticscenter.ai/en/blog/robot-data-collection-cost
[huxiu-data1]: https://www.huxiu.com/article/4900321.html
[nv-forum-rocky]: https://forums.developer.nvidia.com/t/isaac-sim-5-1-0-standalone-on-rocky-linux-9-with-user-space-glibc-2-35-no-sudo/352105
[nv-forum-5090]: https://forums.developer.nvidia.com/t/isaac-sim-5-1-0-rc-19-crashes-on-startup-with-rtx-5090-and-nvidia-580-open-driver/374184
[nv-forum-spark]: https://forums.developer.nvidia.com/t/isaac-sim-6-0-1-gpu-crash-on-dgx-spark-gb10-arm64-driver-595-71-05/376418
[gz-eol2]: https://discourse.openrobotics.org/t/gazebo-classic-end-of-life/48748
[il-repo]: https://github.com/isaac-sim/IsaacLab
[internutopia]: https://internrobotics.github.io/user_guide/internutopia
[pyrep]: https://github.com/stepjam/PyRep
[metaworld-plus]: https://arxiv.org/html/2505.11289v2
[il-multigpu]: https://isaac-sim.github.io/IsaacLab/main/source/features/multi_gpu.html
[sonic-port]: https://sonic-agibot-x2.github.io/static/pdfs/sonic-agibot-x2-port.pdf
[arena-blog]: https://developer.nvidia.com/blog/simplify-generalist-robot-policy-evaluation-in-simulation-with-nvidia-isaac-lab-arena
[osmo]: https://developer.nvidia.com/osmo
[booster]: https://arxiv.org/pdf/2506.15132
[g1-delay]: https://arxiv.org/pdf/2510.14952
[mega]: https://blogs.nvidia.com/blog/mega-omniverse-blueprint/
[il-leapp]: https://github.com/isaac-sim/IsaacLab/tree/main/docs/source/policy_deployment
[il-skills]: https://isaac-sim.github.io/IsaacLab/main/source/developer-tools/agent_skills.html
[habitat]: https://github.com/facebookresearch/habitat-lab
[ai2thor]: https://github.com/allenai/ai2thor
[b1k-paper]: https://arxiv.org/abs/2403.09227
[what-bench]: https://arxiv.org/html/2606.04233
[vla-eval]: https://arxiv.org/html/2603.13966
[simpler]: https://arxiv.org/abs/2405.05941
[humanoidbench]: https://arxiv.org/pdf/2403.10506
[bigym2]: https://arxiv.org/pdf/2610.07594
[arena-docs]: https://isaac-sim.github.io/IsaacLab-Arena/main/pages/motivation/motivation.html
[arena-nv]: https://developer.nvidia.com/isaac/lab-arena
[x2real]: https://arxiv.org/abs/2609.27449
[realm]: https://arxiv.org/abs/2512.19562v1
[nuplan]: https://arxiv.org/html/2306.07962v1
[roboarena]: https://arxiv.org/html/2506.18123v2
[preprints-vla]: https://www.preprints.org/manuscript/202606.0425
[libero-plus]: https://arxiv.org/html/2510.13626v3
[libero-pro]: https://arxiv.org/html/2510.03827v2
[recipe]: https://arxiv.org/abs/2606.10366
[geniesim3]: https://arxiv.org/html/2601.02078v2
[geniesim-bench]: https://arxiv.org/pdf/2611.15020
[colosseum]: https://arxiv.org/abs/2402.08191
[veo-eval]: https://arxiv.org/html/2512.10675v2
[runway-eval]: https://runwayml.com/research/accelerating-robot-policy-evaluation
[sc3]: https://arxiv.org/html/2606.18610
[grutopia]: https://arxiv.org/abs/2407.10943
[discoverse]: https://arxiv.org/abs/2507.21981
[galbot-99]: https://www.ncsti.gov.cn/kjdt/xwjj/202505/t20250528_206113.html
[unitree-sim]: https://github.com/unitreerobotics/unitree_sim_isaaclab
[lw-case]: https://www.nvidia.com/en-us/case-studies/lightwheel/
[ifeng-motrix]: https://tech.ifeng.com/c/8y6EFmtBiuy
[orca]: https://www.stdaily.com/web/gdxw/2026-04/02/content_497070.html
[dexverse]: https://www.ithome.com/0/826/024.htm
[qbitai-mt]: https://www.qbitai.com/2026/05/420084.html
[spatialverse]: https://www.36kr.com/p/3045483903601545
[tairos]: https://tairos.tencent.com/en-US
[caict]: https://m.thepaper.cn/newsDetail_forward_33815394
[yd6770]: https://www.news.cn/fortune/20260601/cdda1c7f6c3046699fe32b04683e27b4/c.html
[dataset-std]: https://www.news.cn/tech/20260805/5ffc17774ad348e7830e32e90c747374/c.html
[std-system]: https://www.news.cn/tech/20260302/3d0ff411d1d94995b4f0277d29e58e19/c.html
[aiweekly-wsj]: https://aiweekly.co/alerts/wsj-chinese-robot-makers-now-run-on-nvidia-silicon-as-physical-ai-hits-10b
[register]: https://www.theregister.com/2025/09/18/nvidia_china_ai_ban/
[pcgamer]: https://www.pcgamer.com/hardware/graphics-cards/china-reportedly-approves-imports-of-nvidias-h200-gpu-but-the-us-government-may-cap-exports-to-individual-chinese-companies
[csdn-compliance]: https://damodev.csdn.net/6aaa0e6ccf836948fcd25a8e.html
[huxiu-galbot]: https://www.huxiu.com/article/4892302.html
[libuipc]: https://spirimirror.github.io/libuipc-web/
[isaacipc]: https://arxiv.org/abs/2603.08079
[cand]: https://arxiv.org/html/2601.12796v1
[phystwin]: https://arxiv.org/abs/2503.17973
[iws]: https://arxiv.org/html/2603.08546
[tac2real]: https://arxiv.org/abs/2603.28475
[worldarena]: https://arxiv.org/html/2605.17912v1
[real-is-sim]: https://arxiv.org/abs/2504.03597
[antioch]: https://siliconangle.com/2026/09/08/antioch-raises-32m-to-move-robot-testing-into-simulation/
[cosmos-nav]: https://arxiv.org/abs/2610.28432v1
[gigaworld1]: https://arxiv.org/abs/2607.02642
[ctrl-world]: https://arxiv.org/html/2510.10125v3
[dreamzero]: https://arxiv.org/html/2602.15922
[onex-wm]: https://www.1x.tech/discover/world-model-self-learning
[genie4]: https://deepmind.google/blog/genie-4-a-new-generation-of-world-simulation/
[wm-eval-position]: https://arxiv.org/html/2606.15032v1
[robots-need-more]: https://arxiv.org/html/2606.06556v1
[jimfan]: https://dev.to/yks/vlas-are-dead-long-live-world-action-models-a-summary-of-jim-fans-robotics-end-game-talk-28pb
[robogen]: https://arxiv.org/pdf/2311.01455
[rlco]: https://arxiv.org/abs/2602.12628
[il-forum-ga]: https://forums.developer.nvidia.com/t/nvidia-isaac-lab-3-0-now-available/387354
[sonic]: https://arxiv.org/html/2511.07820v2
[qd-redteam]: https://arxiv.org/pdf/2610.14415
[waic]: https://dev.to/yuan_leon_c6eefdcc3877be0/waic-2026-world-model-debate-six-embodied-ai-teams-on-physics-benchmarks-and-deployment-dpf
[il-releases]: https://github.com/isaac-sim/IsaacLab/releases
[microduck]: https://developer.nvidia.com/blog/using-ai-agents-to-teach-robots-like-microduck-to-walk-in-simulation/
[amd-worldlabs]: https://siliconangle.com/2026/09/28/amd-acquires-world-model-developer-world-labs-for-8-2B/
[genesis-a]: https://pipelineroad.com/news/20261117-genesis-ai-raises-500m-series-a-at-3-5b-valuation-for-factor
[ami]: https://www.techcrunch.com/2026/01/23/whos-behind-ami-labs-yann-lecuns-world-model-startup/
[lw-funding]: https://equalocean.com/news/2026031121786
[skild-s1]: https://www.therobotreport.com/skild-ai-unveils-s1-flagship-robot-foundation-model/
