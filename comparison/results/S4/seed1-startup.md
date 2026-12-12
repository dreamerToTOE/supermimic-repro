# S4 seed 1 已启动

2026-12-12 12:45:05 KST，同一台 RTX 4090 的 seed 1 串行队列开始运行 A PPO-Sim。随后按 A→B→C 独立从头初始化，每组完成后在原目录验证 checkpoint SHA-256，再启动下一个方法。运行名为 `r1-s4-a-seed1`、`r1-s4-b-seed1` 和 `r1-s4-c-seed1`。S3 训练、34 个原生存档、1,360 条主评分和各组末点 40/40 诊断均已通过。启动依据是已验证远端提交 `49bc80525a07e337e54b8826c6476724133da769`。 [S3 结果](../S3/report.md) · [S4 预算门禁](seed1-budget.md)

12:33:51 KST 复查相同两份上游、依赖锁、40 CSV 和 40 NPZ 的哈希，已部署的正式训练入口及阶段日志脚本也与 S3 相同。独占 RTX 4090 驱动为 580.105.08，预检无其他计算进程，可用显存 24,080 MiB，云持久盘可用 16,202,698,752 B。

实际队列对每个方法调用以下命令。每个正式运行用 256 个环境、相同 40 条动作、实际合法边界的 61,440,256 个真实控制步或 7,200 秒上限。A 的物理批量网格允许 61,440,000 步上限，B/C 使用 240,001 外层迭代。继续保留 10.24M 实步及 20 分钟两种网格，以及合法终点。 [S3/S4 配置](../../02_STAGES.md) · [生效配置参考](../S3/config-evidence.md)

```bash
export UV_OFFLINE=1 MUJOCO_GL=disable SUPER_MIMIC_GPU=0
for method in A B C; do
  run="r1-s4-${method,,}-seed1"
  bash comparison/run_formal.sh "$method" 1 240000 "$run" || exit
  (cd "runs/$run" && sha256sum -c --strict checkpoint-sha256.txt) || exit
done
```

本机在 12:45:14 KST 启动独立接收和评分控制器。合法边界写盘后按原始 SHA 验 Actor 和配置，主评与端点误差共享最多六个单线程 CPU 槽。每组退出后的完整原生镜像与下一组云端训练重叠。主评分固定本机 CPU、容量 35、评估 seed 0、50 Hz 与完整参考分母。三组 GPU 队列初估约 18:46 KST 完成，继续等待本机主评分、诊断、镜像验收及报告。
