# R0 独立 G1 物理评估

评估程序在新进程中从本地 `actor.pt` 与训练生效的 `runner_cfg` 构建 actor，并用同一组固定的 G1 关节控制器在 mjlab / MuJoCo Warp 中闭环运行。`rep_state` 或 `proprio` 输入、历史长度及网络结构取自该 checkpoint 的配置。使用官方仿真侧观测构造、历史补帧、motion encoder、actor 构造及权重加载接口。保留真实物理步、奖励和跟踪终止。评估入口仅使用 world model 构造器提供的表示与维度，`world_model.pt`、`critic.pt` 和 W&B run 无需参与闭环。[官方训练侧 actor 构造](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/runners/supermimic_runner.py#L112-L193) · [官方播放器的物理观测与 actor 步](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/scripts/viewers.py#L242-L259) · [官方历史构造](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/scripts/viewers.py#L114-L125)

| 项目 | 固定的本地协议 |
| --- | --- |
| 场景与随机性 | 1 个环境，种子 0，G1 平地物理，5 ms 物理步与 20 ms 控制周期。保留同一组 PD 部件和动作缩放。关闭观测噪声、reset 扰动和随机采样。脚底 14 个碰撞几何体的切向摩擦系数设为 1.0，编码器偏差和质心随机偏移设为 0。以官方训练配置的 startup 事件写入上述常数，以保留模型的 SimContext 布局。 |
| 顺序与续帧 | 固定词法顺序读取匹配的每个 NPZ，核对文件和名称互异、各 clip 与加载器的次序相符、50 Hz 与控制频率一致。每回合显式选择一条，调用官方参考状态写入路径，从第 0 帧开始。该路径仍使用官方关节软限位裁剪。模型的前瞻目标保持在当前 clip 的边界内。 |
| 计步与结束 | 参考帧 `t` 的观测生成动作，再行 4 次物理子步，按当前参考帧 `t` 计算奖励和跟踪终止。每个参考帧最多计一次，包含最后一帧，完整期望步数为 NPZ 帧数。动作清单的时长量度为首尾帧间的 `N−1` 个间隔。关闭 10 秒训练 timeout 与自动 reset，保留 `motion_end`，由评估命令在结束或失败后原样保留当前参考帧。环境在奖励和终止检查时沿用上游的 1 个物理子步运动学滞后。 |
| 跟踪失败 | 保留 pelvis 高度误差 `>0.25 m` 与重力投影 z 分量差 `>0.8`。两者均触发时记录两项。结束同一步触发跟踪终止时计为失败。失败步为从 1 开始的控制步编号，该步奖励包含在分子内。非有限动作、奖励或完整状态会使程序报错，已持久化的逐条行保留。 |
| 归一化 | 官方物理环境的实际步奖励含 `dt=0.02` 缩放。六项跟踪奖励的正权重和为 5，正项各自上界为 1，动作变化率及关节限位为非正项，故步奖励解析上界为 0.1。最大累计奖励为 `0.1 × NPZ 帧数`，完整或失败使用同一完整参考时长。比值保留原值。 |
| 聚合 | 逐条 `Normalized Return` 取等权平均，失败计入平均，各 clip 只计一次，`completed + failed = clips_evaluated`。同时公开每条帧数、实际步数和累计奖励，便于复算。`40/40` 指 40 条均被评估，完成与失败数量另列。 |

论文正文定义了完整回合的归一化回报，Fig. 4(a) 说明每个 checkpoint 覆盖 40 条 LAFAN1 动作。首帧、确定性 actor、固定摩擦、无观测噪声和无域随机化的本地设置来自附录 F.1（BONES-SEED）。Fig. 4 的这些细节、参考帧计步、失败与最后一帧同一步的归类及逐条聚合权重缺少可独立核实的作者协议。本地用固定初始状态、固定参数和无探索的 actor。mjlab 明示 MuJoCo Warp 的确定性有实现限制，应通过相同 checkpoint 和设备的重复输出验证稳定性。[论文 §4.1](https://arxiv.org/pdf/2610.28480v3#page=6) · [Fig. 4](https://arxiv.org/pdf/2610.28480v3#page=7) · [论文附录 F](https://arxiv.org/pdf/2610.28480v3#page=17) · [mjlab 随机性实现](https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/utils/random.py#L9-L26)

[训练 G1 环境](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/tasks/env_cfgs.py#L162-L200) · [奖励、终止与控制周期](https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/tasks/tracking/tracking_env_cfg.py#L209-L315) · [物理量的取样与终止顺序](https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/envs/manager_based_rl_env.py#L428-L499) · [官方参考状态写入](https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/tasks/tracking/mdp/commands.py#L751-L766) · [奖励步长缩放](https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/managers/reward_manager.py#L122-L140) · [上游归一化步奖励上界](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/envs/world_model_env.py#L48-L51)

## 复跑

从 `supermimic-repro` 根目录执行。`R0_CHECKPOINT_DIR` 为带有训练后 `actor.pt` 的归档目录，`R0_RUNNER_CONFIG` 为这些权重对应的生效配置文件，文件顶层必须包含 `runner_cfg`。使用不同输出目录以保留各次运行记录。

```bash
export CUDA_VISIBLE_DEVICES=0
export WARP_CACHE_PATH="$PWD/.cache/warp-eval"
export TORCHINDUCTOR_CACHE_DIR="$PWD/.cache/torchinductor-eval"
PY=upstream/supermimic/.venv/bin/python

"$PY" -u scripts/evaluate.py --motion-file data/npz/run1_subject5.npz \
  --expected-clips 1 --checkpoint "$R0_CHECKPOINT_DIR/actor.pt" \
  --runner-config "$R0_RUNNER_CONFIG" --out-dir evidence/eval-single

"$PY" -u scripts/evaluate.py --motion-file 'data/npz/*.npz' \
  --expected-clips 40 --checkpoint "$R0_CHECKPOINT_DIR/actor.pt" \
  --runner-config "$R0_RUNNER_CONFIG" --out-dir evidence/eval-40

"$PY" -u scripts/evaluate.py --motion-file 'data/npz/*.npz' \
  --expected-clips 40 --boundary-probe --out-dir evidence/eval-boundary
```

`eval.csv` 有逐条得分、控制步、失败原因、输入 NPZ 和 actor 的 SHA-256。`eval-summary.json` 有等权平均、完整的覆盖计数以及资产加载、checkpoint 建模/加载和物理闭环阶段耗时。汇总中的墙钟从模块导入后开始。命令外的 `/usr/bin/time` 可以纳入进程启动、模块导入和退出。

边界诊断逐步将机器人设在原始参考状态并施加该帧的关节位置，覆盖默认 500 步上限后的第 501 个真实控制步，然后显式选择该 clip 的最后一帧，以同一套物理和 `motion_end` 检查最后一步没有 wrap 或改写。诊断结果写入 `boundary-probe.json`，独立的 actor 评估使用连续、无参考补助的物理闭环。

## 独立流程验收

固定版本的 CPU MuJoCo Warp 在 `run1_subject5` 实测通过边界诊断。第 501 步正常推进，最终参考帧 11,890 的物理步触发 `motion_end` 并保留该帧。含冷编译的独立进程耗时 48.05 秒。加载完整动作库后，对最短的 `fallAndGetUp3_subject1` 复验，同样跨过 500 步上限并保留其最后帧 5,108，独立进程耗时 14.81 秒。[单条边界诊断](evidence/eval-cpu-boundary/boundary-probe.json) · [全库边界诊断](evidence/eval-cpu-boundary-full/boundary-probe.json) · [单条进程日志](evidence/eval-cpu-boundary/run.log)

用初始化后保存的临时 actor 验证本地构造和加载路径，先实跑一条，再实跑 40 条，全量实际完成 1,794 个控制步。40 条的名称、帧数和 SHA-256 与 manifest 全部相符。提前终止步、完整分母、未裁剪的归一化结果和等权聚合可从 CSV 复算。重复的 `run1_subject5` 在两个新进程得到一致回报和失败原因。独立全量进程耗时 32.62 秒，其中物理闭环 23.99 秒。锁定的 `nconmax=35` 在这次诊断中产生 11 次 `broadphase overflow` 警告，日志保留原文。初始化权重的结果只用于流程核验，正式耗时应按训练权重的实际控制步重测。[流程检查](evidence/eval-diagnostic/validation.txt) · [诊断汇总](evidence/eval-diagnostic/full/eval-summary.json) · [进程日志](evidence/eval-diagnostic/full.log)

另用官方 GPU Runner 输出的 step 0 checkpoint 与同目录的 `effective-config.json` 在两个新进程以 `--device cpu` 验证。`run1_subject5` 在第 40 步触发 `anchor_pos`，单条进程耗时 8.29 秒。全库覆盖 40/40，40 条均触发跟踪失败，实际 1,644 个控制步，完整参考 441,140 步，等权平均回报 0.001417704577。全库进程耗时 28.77 秒，其中物理闭环 20.59 秒、资产加载 0.92 秒、actor 构建与加载 0.11 秒。全库日志记录了同一 `nconmax=35` 配置下 14 次 broadphase 溢出。该 checkpoint 保存于 learner 首次更新前，计时只覆盖初始化 actor 的实际轨迹。[单条结果](evidence/eval-smoke/step-000000-single/eval.csv) · [全库结果](evidence/eval-smoke/step-000000-full/eval.csv) · [汇总](evidence/eval-smoke/step-000000-full/eval-summary.json) · [独立复算](evidence/eval-smoke/step-000000-validation.txt)

另外从 `run1_subject5` 抽取首两帧作为边界诊断输入。同一 step 0 actor 闭环走完 2/2 控制步，末帧索引保留为 1，逐条 CSV 标记为 `complete`，失败字段为空。该截取文件独立于 40 条数据清单。[两帧回合诊断](evidence/eval-diagnostic/two-frame/eval.csv)
