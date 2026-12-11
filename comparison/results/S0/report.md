# R1-S0 源码核查与可执行入口

本机开发使用已锁定的 SuperMimic 与 mjlab，各 40 个源 CSV 和 NPZ 均与清单匹配。A/B/D 的 PPO 是本轮对照实现。C 经原版 CLI 和训练循环运行，复现侧记录墙钟、想象步和 checkpoint。 [源码与资产核验](local-asset-validation.txt) · [统一入口](../../run.sh)

## 论文与锁定代码的边界

Fig. 4(a) 在 LAFAN1 全库评估上比较 PPO-Sim 与 SuperMimic。作者给 PPO-Sim 每 GPU 8,192 个环境，SuperMimic 每 GPU 4,096 个环境。Fig. 5(a) 测的是匹配 50 Hz 步定义的前向吞吐。Fig. 5(b) 的约 64 倍来自三动作训练回报与想象步，不是冻结 CPU 物理评分，也不是总训练时间。R1 的主比较统一为 256 个物理环境，D 另外固定 WM 和起点。 [论文 v3 的 §4.1–4.2](https://arxiv.org/pdf/2610.28480v3#page=7)

锁定 mjlab 提供 rsl-rl 5.5.2 的通用跟踪 PPO。其 G1 策略使用不同的观测、512／256／128 ELU 网络和 24 步采样。锁定 SuperMimic 的公开训练入口构造 WM 加 BPTT 或 Actor-Critic BPTT。本文的 A 与 B 重用公开 GenCoord Actor 均值及相同口径的 Critic 输入，保留 B/C 的官方采集、Replay、WM 训练和动作时间对齐。 [锁定 mjlab G1 PPO](https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/tasks/tracking/config/g1/rl_cfg.py) · [锁定官方策略 learner](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/learners/policy_learner.py)

| 组 | 真实采集 | 策略更新 | CUDA 路径待 S1 实验验证 |
| --- | --- | --- | --- |
| A PPO-Sim | 当前高斯策略，原生 GenCoord、reset、奖励与终止 | 32 步物理 rollout、原始动作 logprob、硬终止 GAE、PPO | Warp 使用原生物理图，PPO 前向使用 Inductor |
| B PPO-WM-online | 与 C 同样使用官方确定性均值采集；采集随新策略和回报自适应分布演进 | 原生 WM 及 Replay，上游 H=32 × 4,096 想象起点，冻结 WM 后的全新高斯 rollout，soft survival PPO | 原生 WM 图和编译路径，PPO optimizer 图单独计数 |
| C SuperMimic-online | 官方物理、Replay、采样 | 官方 WM 与可微 BPTT，原版 Critic、bootstrap 和优化器 | 原生 WM 与策略 learner 图 |
| D 固定 WM | 先用预定 C checkpoint 的均值 Actor 在单独进程采集固定物理起点；优化阶段真实步为 0 | 从同一 C Actor、Critic 初始化，复用同一 WM、上下文及起点索引流，分支用 PPO 或原版 BPTT | 独立记录两个策略图，初始策略映射与固定模型分数另表 |

S1 预注册 PPO 配置为 4 epochs × 4 minibatches、clip 0.2、初始逐维 std 0.5 并可学习、log std 限制在 [−5, 2]、Adam 2e−4、value 系数 0.5、entropy 系数 0、最大梯度范数 1、γ=0.99、λ=0.95。PPO 的采样与损失使用相同 float32 Actor 前向，保留上游 CUDA matmul 设置，在第一个实际优化小批复核旧概率比。A 的环境观测归一化在批间更新。B 使用官方物理采集的归一化更新，想象 rollout 和全部 PPO epochs 期间固定。C 保留原始优化器与单次 BPTT Actor 更新。A 的初始化按同 seed 从头生成，省去 WM 构造会改变随机数消费。D 在两分支加载同一份 Actor 和 Critic 权重。 [A 适配](../../src/ppo_sim.py) · [B 适配](../../src/ppo_wm.py) · [D 适配](../../src/frozen_wm.py)

## 奖励、GAE 与记录口径

以 (r_t) 表示物理或 WM 步后、参考推进前的 dt 缩放奖励。两类 GAE 都计算

`delta[t] = r[t] + gamma * bootstrap[t] * V(t+1) - V(t)`

`adv[t] = delta[t] + gamma * lambda * trace[t] * adv[t+1]`

A 的物理失败和任务动作终点同时关闭 bootstrap 与 trace。纯仿真超时关闭 trace，bootstrap 使用原生 reset 覆盖之前的实际下一状态及相应参考帧。B/D 的两个掩码均为 (s_t=1-p_t)。第 (t) 条样本拥有 `gamma^t * product(s_i, i<t)` 的策略权重，当前奖励先得分再衰减后续项。这个权重在每批所有 PPO epochs 固定。B/D 的 Critic 以原始 V 计算 GAE，再按官方单步奖励上界裁剪目标，MSE 对样本等权。原版 C 的末端 Actor bootstrap 另含截断后的 Critic 值。

Gaussian PPO 使用写入 rollout 的原始样本及固定 old logprob，仿真中的位置目标变换发生在其后。A/B/D 用部署均值独立打分。B/D 记录的是实际生成的全部想象步，折扣生存质量另列，PPO epochs 只统计优化次数。D 公共起点采集的物理步、固定池中模型评分的额外前向步和策略训练计数分别记录。存档用于重新加载评分和证明参数变化，完整等价续训还需要优化器、回放、环境和 RNG 状态。 [PPO 数学](../../src/ppo.py) · [冻结物理评分](../../../eval-protocol.md)

## S1 执行口径

单动作固定 `walk1_subject1`，seed 0，256 个物理环境。A smoke 为 256 个采集迭代，B/C 为 241 个迭代，额外覆盖官方 graph 首放后的下一次 replay。各组另用新目录从头做 4,000 个采集迭代或 600 秒墙钟的 pilot。计数和终止点以实际完成的 learner 边界为准。B/C 从 1,000 行 Replay 之后测两段各 400 个迭代的窗口，A 从同一物理量级取两个各 10 个 PPO 更新的窗口。D 在固定的 C smoke 端点采集共享池，两个分支各更新五次，以覆盖三次 eager 预热、捕获与首次重放、后续重放。阶段通过以计数、有限更新、可重放权重和 CPU 评分为准，吞吐、显存和费用等待 4090 实测。 [本机测试与预定命令](commands.txt) · [S1 证据校验器](../../validate_s1.py) · [阶段状态](../../STATUS.md)

## 本机 CPU 证据

锁定环境下 13 项测试通过。A 固定动作测试覆盖官方观测、动作、奖励、动作终点和超时，超时 t+1 输入与不自动重置的对照一致。缩小配置的 A CLI 完成 128 真实步与两轮 PPO；B、C 各完成 26 真实步、两轮 WM 和策略更新以及 32 想象步，首轮 WM 损失逐项一致。B/C 端点相对初始档的 WM、Actor 与 Critic 参数均有限且已变化。三组末份 Actor 在独立 CPU 进程加载并取得评分。D 测试的共享起点来自六个实际物理步；PPO 和 BPTT 各更新两次，固定 WM 与上下文的摘要保持一致。

同一 R0 冻结 Actor 的旧数据在本机复跑 `walk1_subject1`，与既有远端评分的完成状态、13,066 步及 **0.7163459022517875** 完全一致。A 早期 CLI 的 PyTorch 全局精度查询与上游已启用的 backend 精度配置冲突，改为读取 CUDA matmul 的 backend 配置后复跑通过。B/C 小尺寸 CLI 的多个网络宽度需以单个 Python tuple 字面值传入。CPU 成绩用于接线与计数验收。 [证据摘要](test-summary.json) · [A 快照哈希](cpu-a-checkpoint-sha256.txt) · [B 快照哈希](cpu-b-checkpoint-sha256.txt) · [C 快照哈希](cpu-c-checkpoint-sha256.txt) · [统一入口帮助](launcher-help.txt)
