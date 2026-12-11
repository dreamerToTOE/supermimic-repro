# R1 实验协议（预注册，实施前锁定）

## 1. 对照定义
A: 原始 mjlab/MuJoCo Warp rollout -> 当前随机策略的 on-policy buffer -> GAE/PPO；不用 WM，不对仿真反传。
B: 物理仿真采集 -> replay -> 同 C 的 WM 监督更新 -> 从 replay 采样想象起点 -> 冻结 WM、随机 Actor 生成新 rollout -> detach 状态/奖励 -> GAE/PPO（old logprob、ratio、clipping、value loss、entropy、minibatch/epochs、KL）；不能在 PPO epochs 中更换 WM 或旧策略概率。每次外层策略更新后继续物理采集。
C: 锁定官方 GenCoord G1，保持原始 WM 和 BPTT 主循环。Actor 学习时冻结 WM 参数、不切断对输入的梯度，Critic bootstrap、soft survival 等按源码。必要的共用适配只放复现侧并记录 diff；原版历史基线不覆盖。
D: 使用相同的已训练且可加载 WM checkpoint、normalization buffers、sim context、motion data、共享起点池（由物理轨迹产生，独立存储并哈希）；模型参数/归一化、起点分布冻结，PPO/BPTT 都不再采集物理训练数据。固定起点随机数种子/预生成索引，按各自消耗轨迹数取样，不能把旧 Actor 的 rollout 用于 PPO 更新。初始均值策略主干权重一致（映射后检查固定输入输出）、Critic 初值尽量一致；PPO 必须有可计算 logprob 的随机动作分布，BPTT 原版确定性，区别需列出。D 的预训练来源/开销单列，不能称从零样本效率；若共享模型覆盖不足需报告模型外推和真实评分，禁止挑选有利于某算法的模型或起点。至少记录固定模型想象目标与真实物理回报，若二者背离不得以想象分数声称物理提升。

## 2. 控制变量
- 使用 GenCoord G1、29 位置动作、同一 PD/动作缩放、50Hz 控制、200Hz 物理、同一动作数据及 hash、奖励/终止/参考推进、默认 rep_state 与 motion goal、历史长度1；不能偷换为论文 proprio/history10。Actor 均值主干和 Critic 输入/容量尽量匹配；若标准 PPO 的结构、输入或 value 特权信息不等，必须列入差异表，提供匹配版本优先。
- 训练仿真参数、DR 范围与频率、初态扰动、reset 机制/采样分布、motion time 对齐、截断/终止 bootstrap 一致或显式记录。原版 return-adaptive reset 随策略成绩自然变化；记录每方法采样分布；D 使用固定分布。不要误把参考时间结束与物理失败混为一谈。
- B/C 同 WM 模型、训练损失、监督 8 帧/7 转移、2048 x10 批、replay 每环境1000、replay ratio16、策略起点采样与 H=32，原则上每 10,240 真实控制步配对 learner 一轮（以实际 runner 调度为准），B 的 PPO rollout 4096x32；PPO 的更新 epochs、minibatch、clip/std/entropy/LR 可合理调优。A 的 PPO rollout 长度默认32，batch 随 env 数，合理调优后冻结；不强迫相同 optimizer 更新次数，另行报告。
- PPO 的 hard done/timeout 与 WM 的 soft survival 必须有数学说明与单元测试。建议 PPO-WM 用同一软终止概率对应的 survival-weighted 回报/GAE（例如奖励权重与未来 discount 的严格等价约定），或声明采用 hard/sampled termination 并用小型敏感性实验验证结论；不能悄悄换目标。检查奖励是否含 dt、是否按动作前参考帧评分、critic bootstrap、优势归一化、动作裁剪与 logprob 一致性。尤其避免 PPO 在裁剪后的动作上错误计算高斯 logprob。
- 使用相同独占 GPU 型号、驱动/软件、计时协议，统一使用用户已租用的独占 RTX4090（参见 [4090执行手册](04_RTX4090_RUNBOOK.md)；尽量同一实例）；固定256个物理环境为主比较，D 无物理采集。若 PPO 适合更大并行数，另给同硬件各自合理吞吐配置的补充对照（不混入固定配置主结果）。所有方法记录实际编译与 CUDA graph 状态，避免故意禁用 PPO 加速。原版 C 保持精度设置；记录各方法实际精度。历史 RTX4080 结果不进入4090主对照的墙钟倍率或多种子统计。统一独立CPU评估环境，迁移时先验证同 checkpoint 回归。
- 每组从头训练，正式 seed 0/1/2；初始可行性和小预算超参筛选独立于正式结论，候选表和预算事先记录，不反复挑选最好 seed。若预算不足，只能标注 pilot/partial，不称多种子验证。所有正式运行使用相同评估 seed0、确定性策略（PPO 取均值）、冻结 CPU 物理评估，原生碰撞候选容量35；容量502仅可做补充敏感性对照。

## 3. 计量定义（各轴不得混淆）
- N_phys：训练采集物理控制步总数，num_envs × 实际外层采集步（每控制步四个5ms子步）。评估、warmup 探针、超参筛选单列；D 冻结阶段 N_phys=0，公共 WM 预训练成本另列。不能把数据集帧数、仿真子步数或想象步混入。
- N_imag：Actor rollout 生成的实际 WM 控制步总数（区分有效/分配步如有提前终止）；C 原版每轮4096×32=131072。PPO 多 epoch 对同样 rollout 的复用不重复计数；WM 监督训练预测转移另计 N_wm_pred。记录 Actor/Critic/WM optimizer step 数。
- t_train：从启动到训练完成的进程墙钟，含初始化、编译、采集、WM/Actor/Critic 更新、日志与 checkpoint，不含独立 CPU 评估。另记录稳态训练、GPU event 分项和端到端墙钟；同 GPU 独占，评估不干扰训练。对照 GPU-hour，不能拿 CPU 评估时间替代训练时间。
- 物理评估每动作 Normalized Return=实际累计 reward/(0.1×完整参考帧数)，等权宏平均，早停不缩短分母；完整跟踪=正常到最后帧且未失败。逐动作报告失败原因、覆盖率、真实步及奖励。参见 ../eval-protocol.md。单/三动作 pilot 使用相同口径但不同集合，不与40条分数横比。
- A/B/C 画物理评估回报 vs N_phys、t_train；D 画想象回报及物理回报 vs N_imag、policy learner time；B/C 也记录 N_imag。M 报同一批量和同控制 dt 的 forward steps/s、peak memory。主阈值 0.75、0.78、0.80；0.82 是论文参考（不同口径）；阈值首次达到仅按实际评估点记录为区间（上一个点、当前点），未达到标记右删失；禁止外推或虚构加速倍数。单/三动作阈值另定义或不使用。汇总每 seed 曲线、均值/标准差、配对差值与样本数，不用 n=3 夸大显著性。
- 全部评估为训练库动作跟踪，不是未知动作泛化或真实 G1 上机验证。

## 4. 实现验收（训练前）
至少测试：状态/goal/action 维度及同输入均值；固定动作下原版物理与适配物理的一致性；WM 预测和 reward/termination 与原版一致；原版 BPTT loss/梯度非零且 finite、WM 参数不变，PPO-WM detach/旧 logprob/ratio=1（未更新时）/GAE/timeout/soft survival 数值用小例子验证；独立 CPU checkpoint 加载（若 PPO 架构变化，只最小扩展评估入口并回归原版旧权重）；计数器核对；随机种子与完整 checkpoint/恢复策略。记录 tests、实际配置、脚本 SHA、数据 hash、环境与 GPU 采样。禁止仅凭 loss 下降认定正确。
