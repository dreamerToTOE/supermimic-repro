# A 首次正式配置短测

运行 `r1-s1-a-smoke` 用提交 `626d2d5d14fd1c452c2beb2b4cf22257d167ccb0`，seed 0、256 环境、32 步 PPO rollout。23:11:42 KST 开跑，23:14:26 KST 在首个 PPO 优化小批的更新前检查退出。已经实际采集 8,192 个控制步，完成 PPO 更新 0 次。旧概率比最大绝对偏差 **0.0067425370**，超过预设的 **0.001**。只生成了初始化 checkpoint。 [实际调用](command.txt) · [阶段事件](phases.jsonl) · [首个异常](train-tail.log) · [初始化哈希](checkpoint-sha256.txt)

同采样形状下的旧概率检查已通过。锁定 mjlab 的 CUDA matmul 默认 TF32，第一次大批量且有梯度的优化前向使用不同的编译特化，可能产生累积的联合对数概率差。修订用 IEEE FP32 执行 A/B 的 PPO Actor 前向，调用结束即恢复原 CUDA matmul 配置。保留已采集动作与旧 logprob，保留原容差以及 WM、C 和仿真设置。修订后的锁定 CPU 回归 13 项通过，GPU 结论以新运行的首个实际优化批量为准。 [资源及失败计数](metrics.json)
