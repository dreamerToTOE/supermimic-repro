# S4 剩余任务、成本与验收

12 月 12 日 13:53 KST 收到更新，继续在同一按量 RTX 4090 上完成已约定的全批复现。12 月 13 日 04:00 是先前约 30 小时的估算时刻。当前按 12 月 11 日 22:00 KST 起算的 48 小时计划执行，12 月 13 日 21:00 前预留收尾，22:00 为上限。只使用当前实例，未增加付费服务。保留原有机型、驱动、独占、空间、哈希、不同目录和完整配对检查。 [历史发车依据](seed1-budget.md) · [硬件手册](../../04_RTX4090_RUNBOOK.md)

账单截至页面 12 月 12 日 18:00:15，共 21 笔已支付，余额账户扣款 **¥36.83**，另扣 **2.00 SJB**。13:00:13 时的 16 笔累计 ¥26.93 和 2.00 SJB 已计入，随后五个整点每次各扣 ¥1.98。首笔 ¥1.22，完整小时常见 ¥1.98 或 1.98 SJB，部分小时分账户扣款或存在分币差异。这里引用同一实例的累计部分实付。此前 S2 的较早记录包含在内。计费存在延迟，最终实付待核。

## 时间估算与原件

1. seed 1 在 12:45:05 KST 启动，S3 同配置云队列实测 6:00:53，预计 18:46 左右退场。A/B 原件随下一方法训练接收，C 镜像按上次约 7 分钟估算。三组正常退出、收齐原件和复算 SHA 后，在独占、空间和授权可用时接 seed 2。
2. seed 2 同序全库 A→B→C，按三次 7,350 秒预留 6:07:30。预计次日 00:55–01:01 结束训练。专用接收程序先保存 seed 2 评分输入和原件。前一个种子持有全局控制器锁时，只在已证实有空位的情况下做单项评分，保留原评分目录和排他锁。前一个种子释放锁后才启动完整的下一套本机控制器。总共最多六个单线程 CPU 进程。
3. 两个 D 配对都各自从三动作 C 训练开始，各建新的 16,384 步均匀起点池，随后在同一模型、池和匹配初始化上分别跑 PPO 与 BPTT。按 S2 的 55:30.46 重复两套约用 1:51:01，另计两套同步和独立评估。每套 C 与两支各有 3,600 秒合法上限，最慢情景明显长于该点估计。只在整套资源条件满足时启动。 [三动作执行入口](../../run_s4_frozen.sh) · [来源和种子检查](../../check_frozen_source.py)
4. 若沿用 S3 的实际覆盖和传输吞吐，全批连同 CPU 收尾、S5 和推送初估次日 04:10–05:15 KST。受 C 实际完成率、网络、编译和 D 首次评分步数影响，需以实测更新。云训练耗时、CPU 进程累计、评估跨度及租赁时钟分列。云端原件与本机复算副本分别验收。

## C 末点诊断的并行回归

主评仍用同一 i7-10700F、固定 CPU 原评估程序、容量 35、seed 0 和完整 40 条。诊断增加可选的 `--wait-for-baseline-s`。它先根据锁定清单按原顺序在独立进程采集，再等主评原子发布完整证明。比较前检查主评运行环境、Actor、配置与输入哈希，校验主评 CSV、摘要及日志的 SHA，再对两份完整评分及每条关键字段逐项验证。默认顺序路径保留。只在空余槽足够时重叠，不能改变评分、插值或补短缺动作。 [实现](../../score_tracking_errors.py)

用 `r1-s4-a-seed1/step-000000` 的同一份已验主评作回归。标准诊断和新路径独立运行。新路径结束采集后才向其提供原主评目录，避免把未发布的部分记录用于验收。两次各 40/40 条评分字段与原结果精确一致，两个误差 CSV 逐字节相同，SHA-256 为 `d6b84a32342edb36424f129caaf535088447dabeef584e394504aa56234dbe0d`。另测缺少证明和篡改 CSV 均拒绝验收。两进程外部墙钟 35.51 与 38.51 秒，后者包含等待。该初态只有 1,805 个实际步，只验证流程和一致性。C 的节省时间须由实跑测量。 [顺序证明](overlap-check/standard.json) · [并行证明](overlap-check/overlap.json) · [误差表](overlap-check/verified-measurements.csv)

复跑时使用新的输出目录，主评命令沿用 `comparison/score_saved.py --clips all`。两种方式均不改动原始主评。

```bash
py=upstream/supermimic/.venv/bin/python
run=r1-s4-a-seed1
step=step-000000
base=evidence/r1-s4/seed1
for mode in standard overlap; do
  extra=()
  if [[ "$mode" = overlap ]]; then extra=(--wait-for-baseline-s 7200); fi
  MUJOCO_GL=disable CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    "$py" -I comparison/score_tracking_errors.py \
      --checkpoint "$base/remote-runs/$run/checkpoints/$step" \
      --baseline-dir "$base/cpu-scores/local-primary/$run/$step" \
      --out-dir "$base/recheck/$mode" "${extra[@]}"
done
cmp "$base/recheck/standard/tracking-errors.csv" "$base/recheck/overlap/tracking-errors.csv"
```

## 调度验证

新部署的 seed 2 队列和预检文件使用独立名称，原 seed 1 进程保持不变。上传小包 SHA-256 为 `73b9baa785d67e7496945a9ace4a267002dba2b55310a21105a47b2267197e93`，四个文件在目标机逐个核对。替代队列在本机隔离目录用假训练命令验过五种情况。前组失败、目录已存在、时间不足、错误种子都在首组运行前退出，正常情形按 A→B→C 逐组验证清单。两种子主评分共用的控制器互斥锁也经过占用与释放检查。部署本身不触发发车。

D 保留 S2 训练入口，只独立指定新 seed、源和运行名。四个阶段的来源校验器已在 S2 C／池／两支原始日志和权重上复核，接受正确种子并拒绝错种子。执行前还要核验 40 条数据、锁定版本、同一空闲 GPU 和硬盘。完整的阶段命令为 `R1_CUTOFF_UTC='2026-12-13 12:00:00 UTC' bash comparison/run_s4_frozen.sh 1`，第二套用参数 `2`。每一套只用自己的三动作 C 权重，按原生 SHA 验证后进入下个阶段。
