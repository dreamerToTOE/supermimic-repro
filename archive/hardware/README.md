# R0 硬件短测与完整 learner 验收

锁定的 SuperMimic GenCoord G1 在 RTX 3070 8 GB 的单动作 64、32、8 环境都于第一次想象前向 OOM。RTX 4080 以相同 8 环境配置完成前向、反传、Critic、CUDA Graph 捕获与后续回放，随后全库 64、128、256 环境均完成两段稳态窗口。256 环境被选用于正式复现。此页的短测仅验收流程、容量和速度。 [全阶段归档索引](../README.md) · [逐运行指标](run-summary.csv)

## 固定版本与输入

- 复现脚本基线为 `64780e768d92468bf29523f9357cad859abe3261`，SuperMimic 为 `5fb92297ab4fe3d86629d9f0c635334791bb0d5f`，mjlab 为 `379c55e88b1dec73f93943e524a879b2ebbf45c5`。2048 样本的 WM 每轮 10 小批、8 帧窗口，Actor 4096 样本、32 预测步，Critic 每轮 20 小批。使用公开 `rep_state`、1 帧历史、1000 行 Replay Buffer、replay ratio 16、seed 0、5 ms 物理步和 20 ms 控制步。原优化器、精度和 CUDA Graph 路径从固定上游加载。 [版本与锁摘要](../../versions.md) · [配置审计](../../config-audit.md) · [3070/4080 同配置校验](single-motion-config-verification.json) · [全库档位配置差异](full-library-config-diff.json)
- 单条为 `run1_subject5`，50 Hz 转换后为 11,891 帧，NPZ SHA-256 为 `c7d4fb078b129cbdbc05198c9dcafde4df02df1a02612e1289583a77884850a1`。全库为同一固定 revision 下的 40 条、441,140 帧。 [数据来源与转换](../../motion-assets.md) · [逐条数据 manifest](../../data-manifest.csv) · [可直接校验的 40 个 NPZ 哈希](npz-sha256.txt)
- RTX 3070 使用 Ubuntu 22.04.5，RTX 4080 使用 Ubuntu 24.04.5。两边实测 NVIDIA 驱动 580.196.07、CPython 3.13.15、Torch 2.15.0+cu132、MuJoCo Warp 4.0.1、Warp 1.19.0。4080 的 Torch、Warp、Inductor、CUDA Graph 和 G1 GPU 探针均通过，进程墙钟分别为 4.38、5.01、19.90、1.10、117.52 秒。G1 探针配置 64 环境，单动作 reset 后走三步并核验有限值。 [复跑入口](../../README.md#锁定环境) · [两卡探针摘要](setup/probes.csv)

## RTX 3070 显存边界

下表迭代编号从 0 开始。GPU 显存峰值按 1 秒采样，OOM 申请、空闲及 allocator 数据来自第一条异常快照。设备峰值含当时的系统占用，训练进程峰值只保留本次评估归属的进程采样。PyTorch 的“保留未用”列是异常提供的 `reserved but unallocated`，完整 allocator 字段以归档的阶段采样为准。两种显存量在不同位置测得。 [逐运行计数、首样本占用和峰值](run-summary.csv)

| 档位 | 第一次失败迭代／已采真实步 | OOM 申请／剩余（MiB） | Torch allocated（GiB）／保留未用（MiB） | 设备／训练进程峰值（MiB） | 程序墙钟 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [单条 64](runs/r0-smoke/train.log) | 160／10,304 | 14.00／27.00 | 5.88／120.51 | 7,796／6,420 | 321.74 s |
| [单条 32](runs/r0-smoke-32/train.log) | 320／10,272 | 10.00／41.12 | 5.86／138.97 | 7,777／6,422 | 96.43 s |
| [单条 8](runs/r0-smoke-8/train.log) | 1,280／10,248 | 16.00／53.88 | 5.48／120.52 | 7,769／6,008 | 129.92 s |
| [全库 32](runs/r0-full-32/train.log) | 320／10,272 | 20.00／37.25 | 5.80／145.82 | 7,781／6,368 | 94.58 s |
| [全库 64](runs/r0-full-64-diagnostic/train.log) | 160／10,304 | 20.00／46.44 | 5.80／138.30 | 7,772／6,358 | 204.69 s |

8 环境在编译后的 Actor 前向申请 `(4096, 2048)` BF16 张量时失败。32 环境堆栈定位至想象中的 `WorldModelEnv.step`。单条 8 与 32 环境开跑首样本设备已用／空闲分别为 1,792／6,027 MiB 和 1,385／6,434 MiB。空闲、进程开销和申请时点共同影响结果。所有失败运行已完成首轮 WM 的 10 个 minibatch，Actor BPTT、Critic 更新及两类 learner 图捕获均未完成。失败前最新可加载归档为 step 0。完整 40 条的 64 环境单步加载探针正常退出，独立观察到 `MotionLoader` 约 0.147 s 和 Torch allocated 增量 119.48 MiB。这些记录只覆盖当时的主机占用和固定软件。 [8 环境阶段](runs/r0-smoke-8/phases.jsonl) · [32 环境阶段](runs/r0-smoke-32/phases.jsonl) · [全库单步加载](runs/r0-full-64-assets/phases.jsonl)

在新的 CPU 进程用 step 0 Actor 确认评分入口可运行。单条 `run1_subject5` 提前在第 40／11,891 步触发 `anchor_pos`，归一化回报 0.0012549744。全库 40 条均早停，实际 1,644／441,140 步，等权回报 0.0014177046，进程墙钟 28.77 s。 [单条 CSV](eval/3070-step-000000-single/eval.csv) · [全库 CSV](eval/3070-step-000000-full/eval.csv) · [评分协议](../../eval-protocol.md)

## RTX 4080 单条闭环

8 环境实际采集 **51,208** 个控制步，完成 5 对 learner，WM／Actor／Critic 共完成 50／5／100 个 minibatch。两类 learner 在零基迭代 5,120 捕获并完成首次 CUDA Graph 重放，迭代 6,400 各再回放一次。进程墙钟 358.36 s。开跑空闲 15,247 MiB，设备／训练进程峰值为 10,817／10,128 MiB，设备最少空闲 5,120 MiB。事件记录的分配／保留峰值为 7.82／9.35 GiB。初次 WM、策略 learner 均计入冷编译，分别耗时约 31.65、191.06 s。最后一次 WM、策略 learner 分别约 0.186、0.238 s。 [命令](runs/r0-4080-smoke-8/command.txt) · [阶段记录](runs/r0-4080-smoke-8/phases.jsonl) · [存盘哈希](runs/r0-4080-smoke-8/checkpoint-sha256.txt)

`compare_checkpoints.py` 比较 step 0 与 step 1,280、6,400，后两点的 WM、Actor、Critic 权重均有限，且分别有 14、36、10 个参数张量发生实际变化。两份更新后 Actor 由不同 CPU 进程独立装载并各完成一条评分记录。实际跟踪有早停，短测的通过条件为更新、图回放、保存、重载和独立评分闭环。 [首次更新后的参数校验](eval/4080-step-001280/compare-checkpoints.json) · [末次更新后的参数校验](eval/4080-step-006400/compare-checkpoints.json)

| CPU 重载点 | 实际／参考步 | 终止 | 归一化回报 | 进程墙钟 |
| --- | ---: | --- | ---: | ---: |
| [第 1,280 步](eval/4080-step-001280/eval.csv) | 44／11,891 | `anchor_pos` | 0.0013352143 | 5.25 s（暖缓存） |
| [第 6,400 步](eval/4080-step-006400/eval.csv) | 43／11,891 | `anchor_pos` | 0.0013680286 | 31.10 s（包含冷编译） |

## RTX 4080 全库档位与计时

三个独立进程逐档运行，整体短测占用窗口为 **368 s**，含档位切换。UV、Torch、Warp 版本和核心训练参数沿用上面的锁定版本。每档填满 1000 行 Replay Buffer，并完成两类图捕获后，采两个各 81,920 真实控制步的窗口。每个窗口对应两类图各 8 次重放、80 WM／8 Actor／160 Critic minibatch。表中的窗口为整环实测，训练、采集与日志等窗口内开销已经计入。64 档含本轮首轮全库编译，128 和 256 档重用缓存。 [起止状态](tiers.tsv) · [逐窗口实测](windows.csv) · [汇总与 ETA 情景](eta-estimate.json)

| 档位 | 实际短测真实控制步／更新对 | 两窗口（秒） | 两窗口吞吐（步/s） | 设备峰值／最少可用（MiB） | 训练进程峰值（MiB） | 进程墙钟 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [64](runs/r0-4080-eta-64/phases.jsonl) | 227,904／22 | 18.018／18.113 | 4,547／4,523 | 10,758／5,178 | 10,112 | 209.27 s |
| [128](runs/r0-4080-eta-128/phases.jsonl) | 291,968／28 | 10.977／10.969 | 7,463／7,468 | 10,835／5,101 | 10,190 | 77.60 s |
| [256](runs/r0-4080-eta-256/phases.jsonl) | 420,096／41 | 7.327／7.322 | 11,180／11,188 | 10,961／4,975 | 10,316 | 71.49 s |

256 短测的 `step-001640` 权重经有限值与实际变化验证。独立 CPU 评估进程 16.38 s 正常退出，40/40 条计分。40 条提前终止，共运行 1,840／441,140 控制步，等权归一化回报 **0.00187979**，记录了 42 条 broadphase overflow 告警。评分用公开容量 35。 [参数校验](eval/4080-full-step-001640/compare-checkpoints.json) · [逐条 CSV](eval/4080-full-step-001640/eval.csv) · [评分摘要](eval/4080-full-step-001640/eval-summary.json)

256 档短测选择依据是通过的最高吞吐、采样余量和新的 CPU 重载验证。估计首轮名义 1,024 万控制步需 949.7–955.2 s，后续以独立正式训练的实测为准。窗外的 56.84 s 含初次启动、预热、初末保存及退出。计算用 `窗外秒数 + (目标步数 − 窗外实测步数) / 整环吞吐 + 额外存盘开销`。原排期再用 25% 敏感度给出约 16–20 分钟 GPU 训练。CPU 总耗时随提前终止位置而变，十次 CPU 评分平均达到参考步 25% 时估计整个项目 2.60–3.64 小时，达到 50% 时为 4.40–5.90 小时。1,024 万步是首轮里程碑。论文 Fig. 4 达到 0.82 的真实交互预算没有可复验记录。 [完整估时输入与情景](eta-estimate.json) · [论文运行边界](../../config-audit.md#fig-4-参照及证据边界)

## 复跑与证据口径

在仓根目录按 [版本](../../versions.md) 安装锁定环境，按 [资产手册](../../motion-assets.md) 准备 40 份输入，然后校验。单条和全库命令分别使用新进程，先确认 GPU 空闲。

```bash
sha256sum -c archive/hardware/npz-sha256.txt

# 3070 与 4080 的同配置 8 环境对照。每次都用新的运行名
SUPER_MIMIC_GPU=0 scripts/run-train.sh r0-smoke-8-recheck \
  --motion-file "$PWD/data/npz/run1_subject5.npz" --num-envs 8 \
  --runner.max-iterations 6401 --runner.save-interval 1280

# 仅在前档通过后升档
SUPER_MIMIC_GPU=0 scripts/sweep-point.sh 64 r0-4080-eta-64-recheck
SUPER_MIMIC_GPU=0 scripts/sweep-point.sh 128 r0-4080-eta-128-recheck
SUPER_MIMIC_GPU=0 scripts/sweep-point.sh 256 r0-4080-eta-256-recheck
python3 scripts/summarize_windows.py runs/r0-4080-eta-256-recheck

run="$PWD/runs/r0-4080-eta-256-recheck"
CUDA_VISIBLE_DEVICES= uv run --locked --project upstream/supermimic python scripts/compare_checkpoints.py \
  "$run/checkpoints/step-000000" "$run/checkpoints/step-001640"
CUDA_VISIBLE_DEVICES= uv run --locked --project upstream/supermimic python scripts/evaluate.py \
  --motion-file "$PWD/data/npz/*.npz" --expected-clips 40 \
  --checkpoint "$run/checkpoints/step-001640/actor.pt" \
  --runner-config "$run/checkpoints/step-001640/effective-config.json" \
  --out-dir "$run/cpu-eval" --device cpu --seed 0
```

各运行目录含仓根可执行的 `command.txt`、脱敏配置、原存盘哈希、训练关键阶段和一秒设备／本训练进程显存采样。失败运行的 `train.log` 保存首个异常和调用位置。环境配置副本去掉了绝对路径和 Python 对象地址，原存盘 SHA-256 对应原始权重及配置文件。复跑请用新产生的 `effective-config.json` 配套新权重。设备和进程采样使用以首个设备样本为原点的秒数，阶段时间戳保留 UTC。程序墙钟是外部时间记录，从入口到退出，GPU window 是进程内同步边界的实测。取证后可在仓根运行 `python3 archive/hardware/verify.py` 复核十份运行记录、六个稳态窗口和五组 CPU 评分。 [阶段清单及评分校验器](verify.py) · [R0 记录器](../../scripts/record_train.py) · [窗口复算器](../../scripts/summarize_windows.py)
