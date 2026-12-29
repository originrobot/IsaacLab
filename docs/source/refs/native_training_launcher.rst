.. _native-training-launcher-reference:

Native状态训练启动器参数参考
================================================================================

本页对应 ``scripts/reinforcement_learning/start_native_training.ps1`` 及其
``isaaclab_o3de.native.train_native`` 实现。
操作步骤见 :doc:`使用O3DE native viewer运行状态量训练 <../how-to/run_native_state_training>`。

脚本参数
--------------------------------------------------------------------------------

以下11项是脚本声明的全部业务参数。PowerShell的通用参数不是训练配置。
路径建议使用带引号的绝对C盘路径。

.. list-table:: 参数、默认值和约束
   :header-rows: 1
   :widths: 20 22 58

   * - 参数
     - 默认值
     - 约束和用途
   * - ``-Mode``
     - ``Train``
     - 仅 ``Train``、``Play``、``Resume``。
   * - ``-Task``
     - ``Isaac-Lift-Franka``
     - 正式注册ID或下表兼容别名。名称必须匹配 ``^[A-Za-z0-9_][A-Za-z0-9_.-]*$``，还需通过注册和能力检查。
   * - ``-NumEnvs``
     - ``4``
     - 仅接受4。当前不是可任意扩大环境数的入口。
   * - ``-Iterations``
     - ``2``
     - 整数1至12。Train为新训练轮数，Resume为本次追加轮数。Play的步数由PlaySteps控制。
   * - ``-PlaySteps``
     - ``64``
     - 整数1至330。仅控制Play的有限回放步数。
   * - ``-MaxSteps``
     - ``384``
     - 整数1至384。Train和Resume需满足原rollout乘Iterations不大于此值，Play需满足PlaySteps不大于此值。
   * - ``-Checkpoint``
     - 未指定
     - Play和Resume必填，Train禁止指定。需为现有、可信、本地C盘 ``.pt`` 文件，不支持URL、自动下载或模型选择器。
   * - ``-RunDirectory``
     - 自动唯一目录
     - 需为当前Workspace的 ``tmp`` 下尚不存在的子目录。脚本创建目录；引号字符和现有目录被拒绝。
   * - ``-ProjectPath``
     - Workspace下的 ``IsaacLabO3DEProject-ptc17``
     - 需为现有本地C盘路径。Python还要求等于当前部署工程的固定路径，并非任意O3DE工程选择器。
   * - ``-AssetRoot``
     - 下述Isaac资产镜像目录
     - 需为现有本地C盘目录。必须能解析原任务资源，并与现有导出映射相符，不会自动补资源。
   * - ``-CheckOnly``
     - 未启用
     - 预检配置、依赖和本地资源，不创建宿主、不运行物理或训练。仍受Mode与checkpoint组合检查及步数上限约束。

默认路径
--------------------------------------------------------------------------------

脚本从自身目录向上两级确定Lab，Lab父目录为Workspace。
当前部署如下：

.. code-block:: text

	Lab = C:\Users\cloud.jin\Workspace\IsaacLab
	Workspace = C:\Users\cloud.jin\Workspace
	ProjectPath = C:\Users\cloud.jin\Workspace\IsaacLabO3DEProject-ptc17
	AssetRoot = C:\Users\cloud.jin\Workspace\asset_mirror\https\omniverse-content-production.s3-us-west-2.amazonaws.com\Assets\Isaac\6.2
	RunDirectory = <Workspace>\tmp\native-state-training\yyyyMMdd_HHmmss_<8位launch token>

``<Workspace>`` 和 ``<8位launch token>`` 是上行的说明占位符，不是应输入的目录名。
Lab、Python、ProjectPath和AssetRoot路径不能带引号字符或以反斜杠结尾。
资产根目录的使用不等于网络下载。脚本不安装依赖、构建native模块或导出资产。
已有pyd位于工程的 ``build\windows\bin\host_profile``，实际DLL runtime目录是
``build\windows\bin\release``。不能从历史目录名推断是profile构建。

正式ID和兼容入口
--------------------------------------------------------------------------------

.. list-table:: 旧别名到正式ID
   :header-rows: 1

   * - 兼容别名
     - 正式ID
   * - ``Lift``、``Isaac-Lift-Franka-O3DENative``
     - ``Isaac-Lift-Franka``
   * - ``AnymalDFlat``、``Isaac-Velocity-Flat-AnymalD-O3DENative``
     - ``Isaac-Velocity-Flat-AnymalD``

``start_native_lift_training.ps1`` 是当前通用脚本的参数转发入口，默认也指向Lift。
它不再是一份独立的历史实现。别名表是兼容转换，不是任务支持白名单。
产品入口按正式注册配置和真实provider、USD stage、官方clone-plan及本地导出资源判断能力。

步数、时限和固定配置
--------------------------------------------------------------------------------

.. list-table:: 模式预算
   :header-rows: 1

   * - 模式
     - 请求步数
     - 协作预算
     - 硬限
   * - Train
     - 原PPO rollout乘Iterations
     - 165秒
     - 180秒
   * - Play
     - PlaySteps
     - 165秒
     - 180秒
   * - Resume
     - 原PPO rollout乘Iterations
     - 270秒
     - 300秒

预算包含worker启动和初始化。协作检查依赖程序到达检查点，硬限由PowerShell监督。
到达硬限后仅终止持有句柄确认的owned进程。各进程收尾等待最长5秒，命令返回能晚于预算截止点。
脚本不会自动重试、扩时或切换backend。

这里的step是一次并行 ``env.step``，不是单个环境样本，也不是物理子步。
4env运行64个step产生256个环境transition。
MaxSteps不限制原任务内部初始化预填充、物理子步或viewer tick的次数，时间预算仍然生效。
超过上限会报错，不会截短原PPO rollout或改变观测、奖励、动作。

RSL框架、``cuda:0``、seed42、Newton MJWarp和native Release viewer由当前入口固定。
没有对应的用户切换参数，也没有相机、视频、无viewer继续训练、任意Hydra配置或无限运行参数。
O3DE仅显示状态。Lift的几何点云观测保留，不是相机像素输入。
RemoteConsole在native初始化后关闭，不修改系统网络或防火墙。
其他backend调用者的legacy默认不因本脚本改变。

日志、模型和恢复语义
--------------------------------------------------------------------------------

RunDirectory包含 ``stdout.log``、``stderr.log``、``supervisor.json``，以及Python生成时的
``summary.json``。成功真实运行还记录源映射证明、原始位姿数组和runner状态边界。
早期失败时部分文件不存在。CheckOnly不产生训练checkpoint，其supervisor里的实际native OS退出码能为null。

正式RSL输出位于Lab的 ``logs\rsl_rl\<experiment_name>\<run_name>``。
experiment_name来自原任务PPO配置，run_name含时间戳及native模式标识。
不要根据Task字符串自行拼checkpoint路径，优先读取成功summary的 ``checkpoint.path`` 和 ``checkpoint.sha256``。
TensorBoard统计和原任务配置也在正式RSL运行目录。

新训练两轮的末迭代索引为1，对应 ``model_1.pt``。
Resume从checkpoint末索引m开始，本次N轮完成后的保存索引为 ``m + N - 1``。
索引不是已完成轮数的累计计数。Resume恢复actor、critic、normalizer、optimizer和迭代状态，
不恢复物体位姿、随机数全状态或完整仿真现场。

Train不能靠传Checkpoint隐式恢复，必须显式用Resume。
checkpoint存在性预检不验证其Task、网络形状或全部内容，实际正式RSL加载仍能失败。
不可信checkpoint不能使用。异常或超时不保证保存新模型。

已验证范围和不支持能力
--------------------------------------------------------------------------------

T11在2026-11-25上海时间完成以下短Train，均为4env、两轮，原rollout未改：

.. list-table:: T11真实短训练
   :header-rows: 1

   * - 正式ID
     - 每轮rollout
     - 本次step
   * - ``Isaac-Lift-Franka``
     - 32
     - 64
   * - ``Isaac-Velocity-Flat-AnymalD``
     - 24
     - 48
   * - ``Isaac-Cartpole``
     - 16
     - 32

这些运行核验了实际Python退出码、网络权重更新、有限损失、checkpoint保存、源映射与实际矩阵、正常关闭和owned清理。
ANYmal真实运行使用了旧PS转发入口并传正式ID，旧Lift和AnymalDFlat别名另外做了离线PS预检。
通用Play、Resume本轮没有真实运行。历史Lift专用A、B、C运行不是通用接口的本轮验收。
本次T12仅整理文档，没有执行本页任何示例。

当前能力限于原manager-based ManagerBasedRLEnv、原RSL PPO、已有Newton MJWarp支持和可精确关联的本地资源。
未知任务、无RSL注册、无Newton配置、Direct或custom env入口、相机或CNN image-policy、未导资源、
不支持的terrain或程序几何、来源或材料身份歧义都会明确拒绝。
同几何但无真实源身份也不能匹配。不会自动下载、安装、导出、猜mesh、漏对象或fallback到legacy。
例如当前Reach的table Cube缺精确已有导出资源，不能推断为受支持任务。

发布body及其可见default或render几何必须完整绑定。
发布流外的静态地面、灯光和debug marker不由当前viewer映射复现，这不改变原任务物理或policy输入。
没有图像证据，因此视觉外观未验收。短Train不证明学会、收敛或完整回合覆盖。
资源释放断言历史缺口仍保留，进程退出码0不等于该专项已通过。

退出码和常见诊断
--------------------------------------------------------------------------------

Python正常完成或CheckOnly成功返回0，配置或能力拒绝通常返回2，运行或清理失败返回1，
协作超时返回124，Python捕获KeyboardInterrupt返回130。
PowerShell自身异常、参数绑定失败或Ctrl+C传播能影响最终状态，不保证所有中断都返回130。
以命令的 ``$LASTEXITCODE``、``supervisor.json`` 和生成时的 ``summary.json`` 联合判断。
``owned_processes_finished``、``forced_owned_cleanup`` 和 ``actual_python_os_rc`` 用于核对真实进程收尾，
不能只看controller或日志里的完成文字。

.. list-table:: 诊断与处理
   :header-rows: 1
   :widths: 40 60

   * - 诊断
     - 处理
   * - ``ValidateSet``、``ValidateRange`` 或 ``ValidatePattern``
     - 对照参数表检查值。NumEnvs只能为4，Iterations和步数均有边界。
   * - ``Missing existing path``、``Release runtime required`` 或DLL加载错误
     - 检查现有部署和匹配的Release文件。脚本不负责安装、下载或编译；不要改成legacy继续。
   * - ``RunDirectory must be a new unique directory``
     - 换成Workspace的tmp下尚不存在的子目录，不要复用旧证据目录。
   * - ``Play/Resume requires``、``Use Resume explicitly``
     - 检查Mode与Checkpoint组合。确认可信C盘pt文件存在且属于同一Task。
   * - ``task ID is not registered``、``no original RSL``、Newton配置拒绝
     - 核对正式注册ID和原任务能力。存在注册名不代表当前native流程支持。
   * - ``camera/image-policy training is deferred``
     - 暂不运行该相机任务，不能通过删除原观测或切物理伪装支持。
   * - ``resource/geometry preflight rejected``、``unmapped/unsupported geometry`` 或 ``ambiguous``
     - 保留完整差额、prim路径和源身份日志。资源、官方源关联或材料歧义未解决前不训练；不自动导出或按名称猜模型。
   * - ``above finite step cap``
     - 减少Iterations或在1至384范围内设置足够的MaxSteps。不改原rollout来凑步数。
   * - viewer被关闭、移除，或缺少新完整帧
     - 本次训练失败并停止，不会静默继续无viewer训练。保留日志后排查。
   * - 超时或硬限告警
     - 先查supervisor里的cooperative_seconds和hard_seconds。个别底层超时文案保留Lift或165字样，不代表Resume预算变成165秒。

源码入口
--------------------------------------------------------------------------------

- :download:`PowerShell脚本 <../../../scripts/reinforcement_learning/start_native_training.ps1>`。
- :download:`Python参数与正式RSL接线 <../../../source/isaaclab_o3de/isaaclab_o3de/native/train_native.py>`。
- :download:`任务与资源能力检查 <../../../source/isaaclab_o3de/isaaclab_o3de/native/task_capabilities.py>`。
- :download:`checkpoint和有限step检查 <../../../source/isaaclab_o3de/isaaclab_o3de/native/lift_session.py>`。
