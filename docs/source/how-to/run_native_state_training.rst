:orphan:

.. _how-to-native-state-training:

使用O3DE native viewer运行状态量训练
================================================================================

本页用于当前Windows部署。先核对 :doc:`参数、限制和验收范围 <../refs/native_training_launcher>`。
脚本会在训练Python进程内创建Release O3DE viewer。不要先开外部Game。
legacy的外部Game、TCP 7432和共享内存不属于这个入口，也不会作为失败后的备用通路。

准备现有部署
--------------------------------------------------------------------------------

1. 使用当前仓库中的完整脚本，不要把PS文件单独复制到桌面后运行。
   脚本通过自身位置寻找Lab和 ``.venv\Scripts\python.exe``。
2. 确认已有本地资源。不要用本页命令安装或重新生成资源。

   - Lab：``C:\Users\cloud.jin\Workspace\IsaacLab``。
   - O3DE工程：``C:\Users\cloud.jin\Workspace\IsaacLabO3DEProject-ptc17``。
   - 引擎：``C:\Users\cloud.jin\Workspace\o3de``。
   - 工程内已有Release native模块、Release DLL、``mappings_v2.7`` 和对应GLB、缓存模型。
   - 已有本地Isaac资产镜像，以及可导入的RSL-RL、Torch和TensorBoard。
   - 已有可用的 ``cuda:0``。脚本没有CPU模式或设备切换参数。

3. 打开Windows PowerShell。以下命令使用脚本绝对路径，不要求当前目录为Lab。
   ``-ExecutionPolicy Bypass`` 仅作用于新开的这一个 ``powershell.exe`` 进程。
   不要为运行脚本修改持久执行策略。

先预检任务
--------------------------------------------------------------------------------

运行配置和资源预检：

.. code-block:: powershell

	powershell.exe -NoProfile -ExecutionPolicy Bypass -File "C:\Users\cloud.jin\Workspace\IsaacLab\scripts\reinforcement_learning\start_native_training.ps1" -Task "Isaac-Lift-Franka" -CheckOnly

检查输出中的日志目录。退出码0表示此次预检通过。
``CheckOnly`` 会导入配置和依赖、读取本地USD及导出数据，但不创建native宿主、不运行物理或训练。
结果中的 ``final_mapping_pending_runtime=true`` 表示实际provider和官方clone-plan的最后绑定仍待运行时检查。
预检成功不保证任意任务可训练，也不验证checkpoint架构兼容性或渲染外观。

运行两轮短训练
--------------------------------------------------------------------------------

运行默认4env、两轮Lift训练：

.. code-block:: powershell

	powershell.exe -NoProfile -ExecutionPolicy Bypass -File "C:\Users\cloud.jin\Workspace\IsaacLab\scripts\reinforcement_learning\start_native_training.ps1" -Task "Isaac-Lift-Franka"

等待脚本退出。默认训练有限，不是无限训练。
首次使用会等待既有Warp运行时缓存准备和任务初始化。
Lift原有reset buffer预填充也计入启动预算，不能把等待直接当作卡死。

读取终端显示的 ``stdout.log``、``stderr.log`` 和 ``summary.json``。
成功训练的 ``summary.json`` 中，``checkpoint.path`` 给出正式RSL模型文件。
用 ``$LASTEXITCODE`` 读取命令退出码。非零退出时先查日志，不要自动重跑。

切换正式任务ID
--------------------------------------------------------------------------------

先对新任务运行 ``-CheckOnly``，再训练。
下列两个正式ID也完成了T11短训练验证：

.. code-block:: powershell

	powershell.exe -NoProfile -ExecutionPolicy Bypass -File "C:\Users\cloud.jin\Workspace\IsaacLab\scripts\reinforcement_learning\start_native_training.ps1" -Task "Isaac-Velocity-Flat-AnymalD"
	powershell.exe -NoProfile -ExecutionPolicy Bypass -File "C:\Users\cloud.jin\Workspace\IsaacLab\scripts\reinforcement_learning\start_native_training.ps1" -Task "Isaac-Cartpole"

每行是一次独立运行，不要把它们当作自动重试列表。
其他任务必须满足当前资源和backend能力，不能只凭注册名推断支持。
相机任务暂不支持。任务被拒绝时不要切到legacy来代替native结果。

加载模型回放
--------------------------------------------------------------------------------

.. warning::

   下列是现有接口的用法，不是T11通用Play真实验收结论。
   只加载自己信任且与Task匹配的本地checkpoint。
   把 ``YOUR_RUN_DIRECTORY`` 替换为实际运行目录，或直接复制 ``summary.json`` 的 ``checkpoint.path``。
   不要原样使用占位路径。

运行64个回放step后退出：

.. code-block:: powershell

	$checkpoint = 'C:\Users\cloud.jin\Workspace\IsaacLab\logs\rsl_rl\lift_franka\YOUR_RUN_DIRECTORY\model_1.pt'
	powershell.exe -NoProfile -ExecutionPolicy Bypass -File "C:\Users\cloud.jin\Workspace\IsaacLab\scripts\reinforcement_learning\start_native_training.ps1" -Task "Isaac-Lift-Franka" -Mode Play -Checkpoint $checkpoint -PlaySteps 64

恢复训练并另存结果
--------------------------------------------------------------------------------

继续使用上节替换后的可信checkpoint路径。
``Resume`` 恢复模型、normalizer、optimizer和迭代索引，不恢复完整仿真状态。
通用Resume在T11本轮没有真实运行。

运行另外两轮训练：

.. code-block:: powershell

	$checkpoint = 'C:\Users\cloud.jin\Workspace\IsaacLab\logs\rsl_rl\lift_franka\YOUR_RUN_DIRECTORY\model_1.pt'
	powershell.exe -NoProfile -ExecutionPolicy Bypass -File "C:\Users\cloud.jin\Workspace\IsaacLab\scripts\reinforcement_learning\start_native_training.ps1" -Task "Isaac-Lift-Franka" -Mode Resume -Checkpoint $checkpoint -Iterations 2

从这次运行的 ``summary.json`` 读取新checkpoint路径。
新训练结果写入新的正式RSL运行目录，不要求覆盖输入checkpoint。
不要把 ``model_1.pt`` 的数字当成累计训练轮数。

调整已有参数
--------------------------------------------------------------------------------

先对三轮Lift、96步上限的组合进行预检：

.. code-block:: powershell

	powershell.exe -NoProfile -ExecutionPolicy Bypass -File "C:\Users\cloud.jin\Workspace\IsaacLab\scripts\reinforcement_learning\start_native_training.ps1" -Task "Isaac-Lift-Franka" -Iterations 3 -MaxSteps 96 -CheckOnly

确认预检结果后，移除 ``-CheckOnly`` 才会训练。
``MaxSteps`` 是准入上限，不会把原PPO rollout截短。
步数和时间预算是独立限制，预检通过不保证三轮能在时限内完成。

需要固定日志位置时，指定一个尚不存在的Workspace临时子目录：

.. code-block:: powershell

	powershell.exe -NoProfile -ExecutionPolicy Bypass -File "C:\Users\cloud.jin\Workspace\IsaacLab\scripts\reinforcement_learning\start_native_training.ps1" -Task "Isaac-Lift-Franka" -CheckOnly -RunDirectory "C:\Users\cloud.jin\Workspace\tmp\native-state-training\YOUR_NEW_RUN_DIRECTORY"

先把 ``YOUR_NEW_RUN_DIRECTORY`` 改成每次唯一的新目录名。
不要预先创建这个目录，也不要复用已存在的目录。
``ProjectPath`` 和 ``AssetRoot`` 的合法用途见参数参考，不能靠改路径安装新工程。
脚本不接受任意Hydra覆盖、学习率、seed或设备参数。

停止运行并查看错误
--------------------------------------------------------------------------------

需要提前停止时，在运行命令的控制台按Ctrl+C。
不要先手动关闭viewer窗口，因为训练会把viewer丢失当成错误，停止继续训练。
脚本在收尾时仅清理本次持有进程句柄确认的owned进程，不会结束旧Game或其他Python。
中断、超时或其他异常不保证有可用的新checkpoint。

若进程超过硬限，监督脚本终止本次owned进程。
清理仍有等待时间，不能把硬限理解为控制台恰好在该秒返回。
需要排查时，保留整次日志目录，按 :doc:`错误与退出参考 <../refs/native_training_launcher>` 查找诊断。
