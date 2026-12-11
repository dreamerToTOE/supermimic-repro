# R1 当前状态

状态：G0、S0、S1 **PASS**，S2 **进行中**。现有租赁总授权约 30 小时。

2026-12-12 02:55 KST 更新。S2 GPU 队列已正常退出，统一云 CPU 评分已启动。G0 已验证指定 RTX 4090，空闲显存为 24,080 MiB，驱动 580.105.08。截至已核对的三笔实例账单，余额扣款 ¥3.20，另扣 1.98 SJB。总费用尚未结算，运行按 12 月 11 日 22:00 KST 的保守起点核算授权余量。 [4090 预检](results/S0/4090-preflight/README.md) · [实例账单与额度口径](results/S2/plan.md#实例账单与额度)

| 阶段 | 当前 | 证据 | 下一步 |
|---|---|---|---|
| G0 | PASS | [锁定资产、真实 GPU 探针与跨主机 CPU 评分](results/S0/4090-preflight/README.md) | 门禁已经通过 |
| S0 | PASS | [实现审计](results/S0/report.md) · [13 项 CPU 测试及日志摘要](results/S0/test-summary.json) | 在 4090 上验证正式配置 |
| S1 | PASS | [正式配置 smoke、D 两分支和三组 1.024M pilot](results/S1/report.md) · [8 个独立评分、计数与哈希校验](results/S1/test-summary.json) | 已同步本机并核验初始化、末份权重与固定池 |
| S2 | IN_PROGRESS | [三动作运行口径及计费基准](results/S2/plan.md) · [C 评分与共享模型](results/S2/c-online/README.md) · [固定模型 D-PPO](results/S2/d-ppo/README.md) · [固定模型 D-BPTT 末点](results/S2/d-bptt/README.md) · [M 六条路径和八档批量](results/S2/M/README.md) | A/B/C 和 D 全部训练权重已在本机验哈希。M 48/48 通过。统一云 CPU 正在评预定网格。 |
| S3 | NOT_STARTED | — | 全库 seed0 |
| S4 | NOT_STARTED | — | seed1/2 |
| S5 | NOT_STARTED | — | 汇总与交接 |

每阶段更新实际 commit、run ID、预算、墙钟、显存、异常、修正、证据链接。当前默认参数和预算是预注册建议，S0/S2 可依据实际资源按协议调整并留痕。R0 既有成绩不变。InstantTrack 未纳入。
