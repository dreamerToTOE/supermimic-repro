# SuperMimic 官方复现 R0

执行主机为 Ubuntu 22.04.5、单张 RTX 3070 8 GiB。任务为 `SuperMimic-GenCoord-G1`，训练种子 0。测试日期为 2026-12-09（韩国时间）。

这是第一次 RTX 3070 实测的阶段记录。随后补测了 8 环境，并在 RTX 4080 跑通正式训练和独立评分。当前结果以归档索引为入口。 [硬件补测](archive/hardware/README.md) · [完整归档](archive/README.md)

## 首页摘要

| 项目 | R0 结论 |
| --- | --- |
| 工程状态 | 固定环境、40 条动作、GPU 物理采集、Replay 抽样、WM 更新和独立评估入口已验证。单动作 64 和 32 环境均在第一次 Actor 想象前向 OOM。当前只有初始化权重和相应评估，完整训练闭环受阻。 |
| 论文可比性 | 公开实现与论文存在 actor 观测、历史、优化器、动作探索和 reset 分箱等差异。40 条候选库规模吻合，Fig. 4 的运行配置、逐条文件指纹及 0.82 对应真实预算尚未取得。 |
| 推荐配置 | 当前桌面占用下暂无本机正式档位。保持固定核心设置，在 24 GB RTX 3090 从 64 环境重新验证完整 learner 和图回放，再扫描正式并行数。 |
| 预计用时区间 | 本机完整训练无有效稳态样本，每百万真实控制步用时及正式 ETA 待完整 learner 通过后测量。40 条初始化评估用时 28.77 s。 |
| 租卡建议 | 提交 24 GB RTX 3090 按需短测供规划窗口审核。Runpod 公示 USD 0.22–0.50/GPU 小时，短测后再用该卡的实测数据作报价。 |
| 待决定事项 | 审核 RTX 3090 验证窗口与费用上限、正式预算、最大可接受重跑时间，以及有无 Fig. 4 作者配置可补。 |

## S0　论文与固定代码

[配置核对表](config-audit.md) 逐项列出论文证据、固定提交默认值、R0 生效口径和对可比性的影响。公开默认 Actor 为 68 维 `rep_state`、历史 1，论文为带噪声 proprio 历史 10。公开默认 WM 窗长 8 帧实际监督 7 个未来转移，Actor 使用 32 步想象。公开代码用 Muon 与 fused Adam、无采集动作噪声，并使用最新的想象体速度奖励重锚。保留固定版本的 actor、WM、critic、优化器、采集与 reset 行为。

Fig. 4(a) 在一张 H100 SXM5 80 GB、4,096 环境上，约 1.2 小时达到 0.82，每个 checkpoint 独立测试 40 条。Fig. 4(b,c) 记录训练回报。Table A.5 的 320,000 iterations 属于论文附录的 BONES-SEED 条件，Fig. 4(a) 目标点的真实交互与更新预算无法由该表确定。 [论文正文 §4.1](https://arxiv.org/pdf/2610.28480v3#page=6) · [Fig. 4](https://arxiv.org/pdf/2610.28480v3#page=7) · [Table A.5](https://arxiv.org/pdf/2610.28480v3#page=16)

## S1　环境与入口

| 实测项 | 结果与证据 |
| --- | --- |
| 固定来源 | [版本清单](versions.md) · [两个 checkout 的 remote、SHA、status 和 lock hash](archive/environment/checkouts.txt) |
| 安装 | `uv lock --check` 和 `uv sync --locked --python 3.13` 退出 0，实际 Python 3.13.15。 [锁检查](archive/environment/uv-lock-check.log) · [安装日志](archive/environment/uv-sync-summary.log) · [包路径](archive/environment/package-imports.log) |
| GPU 运行 | NVIDIA 580.196.07 可运行 Torch cu132 矩阵乘、Warp 1.19 JIT GPU kernel、Inductor JIT 小算子及 CUDA Graph capture/replay。四个探针均退出 0。 [退出码](archive/environment/probe-exit.txt) · [Torch](archive/environment/probe-torch.log) · [Warp](archive/environment/probe-warp.log) · [Inductor](archive/environment/probe-inductor.log) · [Graph](archive/environment/probe-graph.log) |
| G1 | 64 环境，29 动作，`full_state=(64,71)`，reset 后执行三个真实控制步，状态和奖励均有限。首轮 G1 进程含冷 Warp 和 G1 Inductor 缓存，墙钟 176.16 s，最大 RSS 约 2.98 GiB。 [GPU G1 日志](archive/environment/probe-g1-extract.log) · [进程计时](archive/environment/probe-g1-wall.txt) |
| 入口 | train、play、benchmark 的帮助均成功。play 接受本地 motion 路径，仍依赖 W&B runner config 与模型 artifact。benchmark 需要 W&B，取 run 关联的首个 motion artifact，前向基准没有本地 checkpoint 参数。 [train](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/scripts/train.py) · [play](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/scripts/play.py) · [benchmark](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/scripts/benchmark.py) |

驱动实际通过上述探针。CUDA 13.x 的小版本兼容有使用条件，完整训练以 learner 实测为准。 [NVIDIA CUDA 13.2 说明](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/index.html#cuda-driver) · [CUDA 小版本兼容](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)

## S2–S3　资产与作者 checkpoint

[资产说明](motion-assets.md) · [40 条数据 manifest](data-manifest.csv) · [G1 执行器映射](g1-actuators.csv) · [G1 参考姿态与足底抽查](motion-assets.md#实机资产验收与参考姿态抽查)

作者默认短动作的 W&B SDK 需要凭据，匿名元数据请求返回 403。R0 使用 Issue #28 指出的公开数据路径，固定 Hugging Face revision `ce1572906efe6157840e8474d5a0d7aa87481e74`。以锁定转换器逐条 30→50 Hz，输出 441,140 帧，首尾时间跨度合计 8,822.000 秒，约 2.45056 小时。锁定的训练 MotionLoader 验证 40 条边界和完整的 29 关节顺序。通过物理模型对照了 906 个参考姿态。 [清单 SHA-256](archive/environment/asset-manifest-sha256.txt) [转换记录](motion-assets.md#转换与边界) · [资产检查](archive/environment/asset-check-extract.log) · [Issue #28](https://github.com/HybridRobotics/supermimic/issues/28)

S3 记为 N/A。公开 Releases 为空，项目页的演示权重是单独的浏览器包，现有元数据无法确认其对应的 run、训练配置、提交、评估轨迹或官方 `.pt` 格式。S4 的本地权重另行验收。 [权重证据](config-audit.md#作者配置与权重溯源)

## S4　训练与独立评估

两个单动作运行都使用 GPU 0、seed 0、`rep_state`/历史 1、WM 10×2,048×8 帧、Actor 1×4,096×32 步和固定 Critic 配置。配置对照确认另外的变动来自本地数据、运行上限、并行环境数、命名与保存时点。地形并行数由 mjlab 跟随场景并行数设置，`external` 由官方入口绑定默认 `return` reset 调度。 [64 环境生效配置](archive/hardware/runs/r0-smoke/effective-config.json) · [配置微分](archive/environment/config-verification.txt) · [32 环境生效配置](archive/hardware/runs/r0-smoke-32/effective-config.json) · [复跑命令](README.md)

| 单动作运行 | 到失败时真实控制步 | 调度对 / 完成 WM 调用及 minibatch | Actor / Critic 完成更新 | 第一个错误 |
| --- | ---: | ---: | ---: | --- |
| 64 环境 | 10,304 | 2 / 1 次、10 个 minibatch | 0 / 0 | iteration 160，第一次想象前向请求 14.00 MiB，CUDA 报剩余 27.00 MiB。 |
| 32 环境 | 10,272 | 2 / 1 次、10 个 minibatch | 0 / 0 | iteration 320，第一次想象前向请求 10.00 MiB，CUDA 报剩余 41.12 MiB。 |

两次的第一次调度均为 iteration 0，此时 Replay Buffer 中只有 1 行，官方 Runner 跳过 learner。WM 调用前采了 10 次长度 8 的 replay window，随后 Actor 从 replay 再抽一次起点。64 和 32 环境的 WM `Loss/state` 分别为 4.16063 和 4.14064，其余 WM loss 均有限。两次在想象前向即中断，Actor BPTT、Critic 拟合、两类 learner 图捕获与回放未到达。基础 CUDA Graph 测试位于 S1。 [64 训练日志](archive/hardware/runs/r0-smoke/train.log) · [64 阶段和计数](archive/hardware/runs/r0-smoke/phases.jsonl) · [32 训练日志](archive/hardware/runs/r0-smoke-32/train.log) · [32 阶段和计数](archive/hardware/runs/r0-smoke-32/phases.jsonl)

W&B 离线 run、本地 logger 和三份第 0 步权重均落盘。第 0 步在首次 learner 更新前，只有初始化权重及少量采集后归一化状态。失败发生后 Runner 无额外保存。官方 artifact 清理线程尝试查询 W&B API，记录缺少 API key 的警告后继续。 [64 初始化权重哈希](archive/hardware/runs/r0-smoke/checkpoint-sha256.txt) · [32 初始化权重哈希](archive/hardware/runs/r0-smoke-32/checkpoint-sha256.txt) · [保存逻辑](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/runners/supermimic_runner.py#L650-L681)

独立评估在新的 CPU 进程严格加载官方第 0 步 actor 和其生效配置。执行冻结的本地协议，覆盖先单条再全库，每条从首帧开始，以完整参考回合计算分母。单条 `run1_subject5` 为 40/11,891 实际控制步，`anchor_pos` 失败，Normalized Return 0.0012549744，端到端 8.29 s。全库覆盖 40/40，0 条正常结束，40 条跟踪失败，实际 1,644/441,140 步，等权均值 0.0014177046，端到端 28.77 s（物理闭环 20.594 s）。同一动作跨进程结果一致。长 clip 边界探针在第 501 控制步无时间截断，另测参考末帧触发正常结束且不跨 clip。第 0 步评分用于验证计分流程，训练后 checkpoint 评估待完整 learner 通过。 [冻结协议](eval-protocol.md) · [单条 eval.csv](archive/hardware/eval/3070-step-000000-single/eval.csv) · [40 条 eval.csv](archive/hardware/eval/3070-step-000000-full/eval.csv) · [40 条汇总](archive/hardware/eval/3070-step-000000-full/eval-summary.json) · [计分复核](archive/environment/step-000000-validation.txt)


## S5　容量与吞吐

全库 64 环境诊断到了第一次 learner 周期，采集 10,304 个控制步，Replay Buffer 抽样 11 次，WM 完成 10 个 minibatch，`Loss/state=3.61828`，随后在 iteration 160 的想象前向 OOM。CUDA 错误显示请求 20.00 MiB、剩余 46.44 MiB。全库进程对应的 motion glob、资产开销、生效配置和失败均已保存。全库 32 环境另以新进程确认加载 40 条、441,140 帧，采集 10,272 个控制步并完成 10 个 WM minibatch，`Loss/state=3.34628`。它在 iteration 320 的相同阶段 OOM，CUDA 报申请 20.00 MiB、剩余 37.25 MiB。 [32 全库日志](archive/hardware/runs/r0-full-32/train.log) · [64 全库日志](archive/hardware/runs/r0-full-64-diagnostic/train.log) · [64 生效配置](archive/hardware/runs/r0-full-64-diagnostic/effective-config.json) · [64 事件](archive/hardware/runs/r0-full-64-diagnostic/phases.jsonl) · [32 全库事件](archive/hardware/runs/r0-full-32/phases.jsonl)

| 运行 | 启动时设备占用 MiB | 设备峰值占用 / 最低空闲 MiB | 训练进程显存峰值 MiB | 进程墙钟 |
| --- | ---: | ---: | ---: | ---: |
| 单条 64 | 1,584 | 7,796 / 23 | 6,420 | 321.74 s |
| 单条 32 | 1,385 | 7,777 / 42 | 6,422 | 96.43 s |
| 全库 64 诊断 | 1,350 | 7,772 / 47 | 6,358 | 204.69 s |
| 全库 32 | 1,409 | 7,781 / 38 | 6,368 | 94.58 s |

采样周期 1 s。CUDA 报告可见容量 7.63 GiB，设备名义容量为 8,192 MiB。单条 64 环境首个 OOM 的 PyTorch allocated 为 5.88 GiB，另外 120.51 MiB 已 reserved 尚未使用，进程总量 6.27 GiB。差额含 Warp、CUDA context 和其他运行时分配。在完成首次 WM 后，同为 64 环境的全库 Torch allocated 比单条高 117.19 MiB，符合多出的参考张量规模。单条 64 有一个软件热限频标记，发生在 WM 返回附近，同一时刻还有软件功耗限制，完整日志保留。全库 64 峰值 62 °C、124.26 W，全库 32 峰值 67 °C、120.03 W。两次全库训练采样中均无热降频标记。主机进程峰值 RSS、功耗、温度、GPU 利用率和 allocator 峰值见原表。 [归档汇总](archive/hardware/run-summary.csv) · [64 设备](archive/hardware/runs/r0-smoke/gpu-device.csv) · [32 设备](archive/hardware/runs/r0-smoke-32/gpu-device.csv) · [全库 64 设备](archive/hardware/runs/r0-full-64-diagnostic/gpu-device.csv) · [全库 64 进程显存](archive/hardware/runs/r0-full-64-diagnostic/gpu-process.csv)

全库 64 诊断的 Python 导入后时点为 5.13 s，资产和环境构造耗时 8.73 s，第一条物理采集完成时点为 20.10 s。首轮 WM 的墙钟为 2.40 s。第 0 步三份权重序列化 0.0595 s、归档 0.0253 s，出错至进程退出约 4.6 s。单条 64 首次 WM 含冷编译 45.81 s，后续三次使用预热缓存约 2.4 s。全库单步加载探针单独测得 `MotionLoader` 耗时 0.147 s，Torch allocated 增加 119.48 MiB。该探针随后执行了 64 个真实控制步并正常退出，checkpoint 后台线程收尾 0.477 s。 [全库单步加载事件](archive/hardware/runs/r0-full-64-assets/phases.jsonl) [全库进程时间](archive/hardware/runs/r0-full-64-diagnostic/wall.txt) · [阶段记录](archive/hardware/runs/r0-full-64-diagnostic/phases.jsonl)

全库 64 的分项诊断用 CUDA Events 观察了迭代 12–21 的 10 个物理和奖励控制步，合计 387.68 ms，含同步与该段初始化开销，对应诊断采样 1,651 个控制步/秒。11 次 replay 调用合计 14.21 ms。第一次 eager WM 更新事件区间为 2.383 s，对应该次隔离区间约 4.20 个 WM minibatch/s。首轮想象开始至 OOM 的事件间隔约 169.17 s，包含 CPU 端编译和提交间隙。分项事件区间可互相包含。Actor BPTT、Critic、learner 图重放整体耗时与整环稳态吞吐缺少完整样本。 [CUDA Events 原值](archive/hardware/runs/r0-full-64-diagnostic/phases.jsonl) · [分项聚合表](archive/environment/r0-cuda-phases.csv)

按通过前档再升档的约束，128–4,096 档未启动。最小已知全库失败档位为 32。当前机器没有通过完整训练的并行档位，也没有已完成的满缓存稳态窗口。若有可用训练档，脚本在满 Replay Buffer、进入 graph replay 后计两段各 81,920 个真实控制步，不将分项时长重复加入整环墙钟。 [复跑说明](README.md)


## S6　RTX 3070 阶段的计划及 ETA

当前 GPU 核心流程的瓶颈是 4,096 条想象轨迹的显存。首选在 RTX 3090 24 GB 用同一锁定环境、seed 0、同一 manifest 核实前向、反向、CUDA Graph 与保存。单卡 24 GB 较本机 8 GB 增加 16 GB 名义容量。现有 OOM 时进程已占 6.27 GiB，扩大到 4,096 环境仅 Replay Buffer 就约 2.51 GiB。两项为容量下界的估算依据，后续 BPTT、Critic 与图私有池的峰值仍需实测。以 64 环境为首个验证档，通过后再扫档，以整环吞吐与显存余量选档。 [RTX 3090 公示规格和费率](https://www.runpod.io/gpu-models/rtx-3090)

| 待审提案 | 口径 |
| --- | --- |
| 固定输入 | SuperMimic `5fb92297ab4fe3d86629d9f0c635334791bb0d5f`，mjlab `379c55e88b1dec73f93943e524a879b2ebbf45c5`，数据见 [manifest](data-manifest.csv)，核心值见 [S0 配置](config-audit.md)。 |
| 下一轮短测 | 先在 24 GB 按 README 从单条到全库跑通，收集两段相同真实步数的稳态窗口。每百万步用时按 `1,000,000 / 实测控制步每秒` 计算。Runpod 公示 Community USD 0.22/h、Secure USD 0.50/h，示例 4 GPU 小时预算为 USD 0.88–2.00 的计算费，存储和实际库存另计。 [费率](https://www.runpod.io/gpu-models/rtx-3090) |
| 正式训练规模 | 审核候选为 10,240,000 真实控制步，目标约 1,000 对完整 learner 调用，即约 10,000 个 WM、1,000 个 Actor 和 20,000 个 Critic minibatch。按通过档位把交互预算舍入到整 Runner 迭代，记录实际完成数。该提案来自固定训练的每约 10,240 真实步一次配对，作为可测量的首段里程碑。Fig. 4 的 0.82 保留为后续参照目标。 |
| 保存、独立评估和停止 | 提议每约 1,024,000 个真实控制步保存并独立评估 40 条，最后一个预算边界也保存。OOM、非有限损失或跟踪评估流程异常时暂停审核，完成预算后以曲线和逐条指标审查继续条件。评估顺序计入墙钟，按实际回合长度重新计时。 |
| ETA 算法 | 用通过档的两个稳态窗口分别估算 `真实步数 / 整环吞吐`，再加窗口外的启动、编译、收尾和保存阻塞。端到端再加顺序执行的各次 40 条实测评估。初始化评估仅运行 1,644 个实际步，后续 actor 跟踪更久时评估用时会上升。本轮缺少完整 learner 稳态样本，RTX 3070 每百万步及正式训练 ETA 均无法验证。 |
| 持久化与重跑 | 官方 W&B warm start 只加载 WM bundle。actor、critic 和 WM 保存为单独的 state dict 或 bundle，actor 的实际加载已复验。保存内容缺 Adam/Muon 状态、Replay Buffer、RNG 和迭代位置。若进程中断，严格等价的重跑需从头开始。建议把 4 小时作为暂定最大重跑损失，需规划窗口确认。预测单次运行超出该上限时，先另行验收完整恢复或明确接受整次重跑。 |
| 并行数低于 4,096 | 按真实交互步和实际模型更新数横向比较。较少并行轨迹、较小全池容量与不同 reset 经验会改变抽样分布，Actor 和 WM minibatch 在低并行档仍保持大小及更新节拍。 |


## 失败、告警与处置

| 现象 | 证据 | 归因与处置 | 状态 |
| --- | --- | --- | --- |
| 作者 registry 资产访问失败 | [访问记录摘要](config-audit.md#作者配置与权重溯源) | 使用固定公开 G1 数据，哈希和加载已复验。 | 作者 artifact 的版本和 digest 仍未知。 |
| 物理 Line Search 达到迭代上限 | [G1 CUDA 探针末尾](archive/environment/probe-g1-extract.log) | 使用锁定默认的 `ls_iterations=20`。探针继续完成且状态奖励有限。 | 已记录运行时警告。 |
| 单动作 64 及 32 环境 CUDA OOM | [64 日志](archive/hardware/runs/r0-smoke/train.log) · [32 日志](archive/hardware/runs/r0-smoke-32/train.log) | 首个失败位置在编译后的 `WorldModelEnv.step`，出现在 4,096 条想象批次完成前。减半并行数后重现，表明当前占用下瓶颈无法靠缩小这一档物理/replay 峰值解除。 | 已完成独立复验。显存更充足的平台待测。 |
| 全库 64 及 32 环境 CUDA OOM | [64 日志](archive/hardware/runs/r0-full-64-diagnostic/train.log) · [32 日志](archive/hardware/runs/r0-full-32/train.log) | 全量 motion 和 Replay Buffer 已加载，WM 更新完成，随后在同一想象阶段耗尽显存。 | 全库最小已知失败 32，满缓存后稳态和升档受阻。 |
| W&B artifact 查询需要 API key | [离线训练日志](archive/hardware/runs/r0-smoke/train.log) | 已观察到本地权重和 W&B 文件完整落盘。后台版本查询失败由官方实现捕获。 | 云端 artifact 路径与作者 play/benchmark 仍需获授权的 run。 |
| CPU 评估 broadphase overflow | [全库诊断记录](archive/collision/README.md) | 锁定 `nconmax=35`，全库评估仍枚举完毕，逐条指标通过复算。 | 评估时记录警告次数和受影响配置。 |
