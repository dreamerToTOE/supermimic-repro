# 全库 seed 0 启动记录

2026-12-12 **03:24:18 KST**，指定 RTX 4090 开始 `r1-s3-a-seed0`。B、C 由同一个串行调度器在上一组完整退出且复核 checkpoint SHA 后依次启动。S2 的 GPU 与 CPU 队列均已成功退出。启动前复查 40 条源 CSV、40 个 NPZ、两份 uv.lock、两个上游 SHA、云数据盘空间及 GPU 独占。03:24:42 KST 捕捉到 A 的 PID、762 MiB 进程显存、40 条动作与首次采集入口。预采集 `step-000000` 的实测物理步为 0。 [预检原始摘要](preflight.txt) · [G2 预算和固定网格](G2-budget.md)

同一持久盘上的复现仓根目录，按以下顺序执行。每组用 256 物理环境、seed 0 和同一独立时钟上限。入口根据各 runner 的末尾次序将 B、C 的外层参数设为 240001。原始格式的合法存档通过本机接收校验后进入独立评分队列。

```bash
export UV_OFFLINE=1 MUJOCO_GL=disable SUPER_MIMIC_GPU=0
bash comparison/run_formal.sh A 0 240000 r1-s3-a-seed0
bash comparison/run_formal.sh B 0 240000 r1-s3-b-seed0
bash comparison/run_formal.sh C 0 240000 r1-s3-c-seed0
```

流式评分使用各组已完成的 `checkpoint_boundary` 和逐文件 SHA-256，按相同冻结环境在本机执行。最终以原训练清单重新核对已经评分的 checkpoint。当前阶段的启动快照与每次传输在本机 `evidence/r1-s3/` 保留。

[三组生效配置、执行参数、复跑命令与首次更新计时](config-evidence.md)
