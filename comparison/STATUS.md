# R1 当前状态

状态：S0 本机 CPU 验收通过。G0 云端锁定环境验收进行中，S1 正式配置短测待 G0 通过。

2026-12-11 韩国时间。已接入授权租赁实例，初次查询为 RTX 4090、24,564 MiB 总量、24,080 MiB 空闲、驱动 580.105.08，查询时没有计算进程。依赖、探针和独立评分的 GPU 实例门禁仍在进行。实例实付单价、剩余时间与额外授权额度为 UNKNOWN。 [4090 执行手册](04_RTX4090_RUNBOOK.md)

| 阶段 | 当前 | 证据 | 下一步 |
|---|---|---|---|
| G0 | IN_PROGRESS | 主机与 GPU 已核验，锁定环境正在准备 | 完成锁、数据、Torch、Warp、Inductor、CUDA Graph、G1 与 CPU 评分探针 |
| S0 | CPU_PASS | [实现审计](results/S0/report.md) · [13 项 CPU 测试及日志摘要](results/S0/test-summary.json) | G0 通过后启动 S1 正式配置 smoke |
| S1 | NOT_STARTED | [单动作预注册命令](results/S0/commands.txt) | A/B/C smoke 与 pilot、D 两分支、统一 CPU 评分和实测估时 |
| S2 | NOT_STARTED | — | 三动作与固定 WM、吞吐测试 |
| S3 | NOT_STARTED | — | 全库 seed0 |
| S4 | NOT_STARTED | — | seed1/2 |
| S5 | NOT_STARTED | — | 汇总与交接 |

每阶段更新实际 commit、run ID、预算、墙钟、显存、异常、修正、证据链接。当前默认参数和预算是预注册建议，S0/S2 可依据实际资源按协议调整并留痕。R0 既有成绩不变。InstantTrack 未纳入。
