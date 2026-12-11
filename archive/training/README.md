# RTX 4080 正式训练与独立评估

公开 SuperMimic GenCoord G1 在固定版本、RTX 4080 和 256 个并行环境上完成三次从头训练。冻结首轮 A 在 10,240,256 步得到 **0.513511 / 27 条完整**。最高观测点是 seed 1 的 **0.797678 / 37 条完整**，使用 61,440,256 个真实控制步。独立评估按容量 35、相同 CPU 物理协议计分。 [训练数据清单](../../data-manifest.csv) · [独立物理评估定义](../../eval-protocol.md) · [固定版本](../../versions.md)

## 精确复跑设置

先按 [安装说明](../../README.md) 准备并校验原锁文件、40 个公开源动作及转换后的 NPZ。训练沿用官方 `5fb9229`、mjlab `379c55e`、Python 3.13.15、Torch 2.15.0+cu132、NVIDIA 580.196.07，以及默认 learner、精度、采样分布、奖励和 CUDA Graph。记录器增加日志、显存采样和定期权重快照。记录中的真实控制步为 `256 × (保存 step + 1)`，因为零基迭代先采集再更新和保存。控制周期 20 ms，单个控制步内有四个物理子步。

在新的运行目录从零开始，使用以下仓库根目录命令。实际调用的摘录保留了第二个 seed 参数的位置，锁定 CLI 以最后出现的值为准。seed 1 日志及生效配置同时确认这一点。 [A 实际参数](runs/formal/command.txt) · [Seed 0 长跑参数](runs/seed0-long/command.txt) · [Seed 1 参数](runs/seed1-attempt4/command.txt)

```bash
export SUPER_MIMIC_GPU=0
scripts/run-train.sh r0-4080-formal-256 \
  --motion-file "$PWD/data/npz/*.npz" --env.seed 0 --num-envs 256 \
  --runner.log-interval 20 --runner.save-interval 4000 --runner.max-iterations 40001
scripts/run-train.sh r0-4080-budget-256 \
  --motion-file "$PWD/data/npz/*.npz" --env.seed 0 --num-envs 256 \
  --runner.log-interval 20 --runner.save-interval 40000 --runner.max-iterations 160001
scripts/run-train.sh r0-4080-seed1-256-attempt4 \
  --motion-file "$PWD/data/npz/*.npz" --env.seed 1 --num-envs 256 \
  --runner.log-interval 20 --runner.save-interval 40000 --runner.max-iterations 240001
```

每次保存的 `effective-config.json` 含构造 actor 所需的 `runner_cfg`。以下命令用新进程在 CPU 上回放最终保存点。

```bash
export CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source scripts/environment.sh
checkpoint=runs/r0-4080-seed1-256-attempt4/checkpoints/step-240000
/usr/bin/time -v -o evidence/seed1-final-cpu-time.txt \
  upstream/supermimic/.venv/bin/python scripts/evaluate.py \
  --motion-file 'data/npz/*.npz' --expected-clips 40 \
  --checkpoint "$checkpoint/actor.pt" --runner-config "$checkpoint/effective-config.json" \
  --out-dir evidence/seed1-final-cpu --device cpu --seed 0
```

## 完整训练记录

| 运行 | 真实控制步 | WM、Actor、Critic 各完成轮数 | 两图各重放次数 | 训练进程墙钟 | 设备／训练进程采样峰值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 冻结 A，seed 0 | 10,240,256 | 1,000 | 997 | 15:47.58 | 10,940／10,282 MiB |
| 长跑，seed 0 | 40,960,256 | 4,000 | 3,997 | 59:49.18 | 11,121／10,284 MiB |
| 第四次运行，seed 1 | 61,440,256 | 6,000 | 5,997 | 1:27:49 | 11,042／10,282 MiB |

两类图分别用于世界模型和 Actor/Critic，均在迭代 160 记录捕获及首放，表中次数包含首放。每个完整 learner 轮分别执行 10 个 WM、1 个 Actor BPTT、20 个 Critic minibatch。训练过程记录使用固定的 CUDA 路径，所有归档训练的 learner 指标均有限。GPU 进程首末采样跨度分别为 938.47、3,560.15、5,260.326 秒。整卡峰值可含其他占用，PyTorch allocated／reserved 峰值约为 8.10／9.47 GiB。 [A 训练校验](runs/formal/training-validation.json) · [Seed 0 长跑校验](runs/seed0-long/training-validation.json) · [Seed 1 完整训练校验](runs/seed1-attempt4/training-validation.json)

三个端点比对各自的 step 0。WM、Actor 和 Critic 各有 **14、36、10** 个参数张量发生变化，检查的张量均有限。Seed 1 完整运行的 160k、200k、240k WM 统计量也通过有限值检查。三个完整运行分别校验了 44、20、28 个 checkpoint 权重或配置文件。 [A 参数比对](runs/formal/parameter-compare.json) · [Seed 0 端点参数比对](runs/seed0-long/parameters-step-160000.json) · [Seed 1 端点参数比对](runs/seed1-attempt4/attempt4-parameters-step-240000.json) · [Seed 1 WM 上下文](runs/seed1-attempt4/attempt4-sim-context-proof.json)

首轮十点评估的并行阶段墙钟为 **2:31:38**，十个 CPU 进程累计 **4:53:00.92**，另有最终点独立复跑 **46:25.94**，其中存在重叠。从训练开始到远端评估结束为 **2:47:31**。Seed 0 长跑四点评估墙钟 **1:23:49**，四进程累计 **2:40:44.86**，训练到评分完成 **2:23:41**。Seed 1 成功运行三点并行评估队列用时 **44:12**，训练到评分完成 **2:12:35**。Wall time 为 GNU time 进程值或明确标记的队列时钟，GPU 采样跨度是另一个量。 [逐点外部墙钟及分项](eval-checkpoints.csv)

## Seed 1 的中断与重试

前两次因为共享 GPU 出现外部计算占用停止，第三次因一项瞬时外部 GPU 占用触发守卫。三次都由守卫以退出码 75 结束，未发现 OOM 或已记录的非有限指标。每次重试从头训练，原有 checkpoint 缺少可等价恢复训练所需的优化器、Replay Buffer 和随机数状态。第三次的迭代 26,560 完成了世界模型更新，策略轮只记录到开始。第四次的 step 0 与首跑的三套初始模型权重摘要相同。

| 尝试 | 守卫占用窗口 | 最后有记录的采集步 | 最近保存 step／采集步 | 评估状态 |
| --- | ---: | ---: | ---: | --- |
| 1 | 1:05:02 | 44,160,256 | 160,000／40,960,256 | 40 条全库，0.731216，33 条完整 |
| 2 | 28:06 | 18,529,536 | 40,000／10,240,256 | 保留权重 |
| 3 | 10:42 | 6,799,616 | 0／256 | 只保存了初始化点 |

[退出、更新和保存证据](interruptions.csv) · [首次中断末段事件](runs/seed1-attempt1/phase-events-excerpt.jsonl) · [第二次中断末段事件](runs/seed1-attempt2/phase-events-excerpt.jsonl) · [第三次中断末段事件](runs/seed1-attempt3/phase-events-excerpt.jsonl) · [最终运行阶段摘录](runs/seed1-attempt4/phase-events-excerpt.jsonl)

## 学习曲线与比较

| 运行和点位 | 真实训练控制步 | 容量 35 的等权回报 | 完整跟踪 |
| --- | ---: | ---: | ---: |
| 冻结 A 端点 | 10,240,256 | 0.513511 | 27/40 |
| Seed 0 长跑 | 10,240,256 | 0.412430 | 25/40 |
| Seed 0 长跑 | 20,480,256 | 0.548174 | 25/40 |
| Seed 0 长跑 | 30,720,256 | 0.686530 | 31/40 |
| Seed 0 长跑端点 | 40,960,256 | 0.784971 | 38/40 |
| Seed 1 首跑中断的最近存档 | 40,960,256 | 0.731216 | 33/40 |
| Seed 1 第四次运行 | 40,960,256 | 0.752514 | 34/40 |
| Seed 1 第四次运行 | 51,200,256 | 0.768418 | 35/40 |
| Seed 1 第四次运行端点 | 61,440,256 | **0.797678** | **37/40** |

同一 40.96M 预算下，seed 0 比完成训练的 seed 1 高 **0.032458**，完整多 4 条。两次同种子 seed 1 的 40.96M 结果相差 **0.021298**。Seed 1 端点的早停分别为 `fallAndGetUp1_subject1` 3,148／8,411（`anchor_ori`）、`fallAndGetUp1_subject4` 814／8,411（`anchor_pos`）、`fight1_subject3` 8,038／12,244（`anchor_pos`）。完成率是跑到最后参考帧且未触发失败的动作比例。逐条归一化回报使用完整分母 `0.1 × 参考控制步数`，提前终止的动作仍计入宏平均。动作等权覆盖率是逐动作实际步／参考步之比的平均。只针对已执行步的奖励量用已执行步数作为分母。

现有证据支持公开代码训练与 CPU 评分流程的复现。最高实测 **0.797678 / 37/40** 距本地参考线 **0.82** 为 **0.022322**。论文 Fig. 4(a) 的 0.82 来自使用 H100 与 4,096 环境的独立设置。作者的达标交互步数、逐文件数据身份和 LAFAN1 完整评分协议缺少可核验记录，公开代码的观测历史、优化和超参数也存在差异。报告中的训练墙钟和本地回报只在记录的协议下解释。 [论文 Fig. 4(a)](https://arxiv.org/pdf/2610.28480v3#page=7) · [配置对照](../../config-audit.md)

[A 十点独立学习曲线](figures/formal-physical-learning.png) · [A 训练指标曲线](figures/formal-learner.png) · [Seed 0 长跑曲线](figures/seed0-long-learning.png) · [Seed 1 学习曲线](figures/seed1-learning.png) · [配对分析汇总](series/seed1-budget-paired-summary.csv) · [两次 seed 1 同预算逐动作对照](series/seed1-repeat-paired.csv)

## 原始记录的归档口径

- [逐 checkpoint 指标](eval-checkpoints.csv) 有 19 组记录，其中 18 组为主要评分，最后一类 `repeat=1` 是 A 最终点的独立复跑。
- [逐动作记录](eval-per-clip.csv) 保留原始评估字段与精度，共 760 行。每个点覆盖 40 条，原始 `checkpoint` 字段中的机器路径已改为相对运行路径。回报、步数、失败标签、数据和 actor 摘要保持原数值。原始 CSV 的 SHA-256 单列在逐 checkpoint 表。
- [最终各点评分日志摘录](eval-final-progress-excerpt.log) 保存每个运行的最后一点及 A 的复跑逐条结果。原始整进程警告的计数见逐 checkpoint 表。
- [A 44 项](runs/formal/checkpoint-sha256.txt)、[Seed 0 长跑 20 项](runs/seed0-long/checkpoint-sha256.txt)、[Seed 1 中断 1 的 20 项](runs/seed1-attempt1/checkpoint-sha256.txt)、[中断 2 的 8 项](runs/seed1-attempt2/checkpoint-sha256.txt)、[中断 3 的 4 项](runs/seed1-attempt3/checkpoint-sha256.txt)和[完整运行 28 项](runs/seed1-attempt4/checkpoint-sha256.txt)列出原始权重与配置 SHA-256。模型文件保存在原实验端。可在保存的原运行目录核验 `sha256sum -c checkpoint-sha256.txt`。新的从头训练以配置和预算为验收，权重摘要用于身份校验。
- [原件与归档摘要](source-digests.csv) 记录截取前原始文件及归档文件的哈希。脱敏生效配置可阅读，原始配置 SHA-256 仍以 checkpoint 清单为准。

从仓库根目录运行 [归档校验器](verify_archive.py)，重新根据项目 manifest、checkpoint 摘要和逐条结果计算每点分数和覆盖率，同时核验 A 最终点重复评分。

```bash
python3 archive/training/verify_archive.py
```
