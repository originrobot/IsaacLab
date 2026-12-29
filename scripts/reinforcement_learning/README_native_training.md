# Native状态训练脚本使用文档

当前Windows部署的中文文档：

- [操作指南：预检、训练、切换任务、回放和恢复](../../docs/source/how-to/run_native_state_training.rst)
- [参数参考：全部参数、默认值、边界、日志、错误及已验范围](../../docs/source/refs/native_training_launcher.rst)

入口为本目录的 `start_native_training.ps1`。`start_native_lift_training.ps1` 是兼容转发入口。
不要先启动外部Game。脚本只使用同进程Release O3DE native viewer，不会fallback到legacy。

T11验证了Lift、ANYmal-D Flat和Cartpole的短Train。通用Play和Resume本轮未实跑。
文档中的命令是使用示例，T12整理文档时没有执行这些命令。
