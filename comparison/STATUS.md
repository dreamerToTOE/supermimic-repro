# R1 当前状态

状态：G0、S0、S1、S2 **PASS**，S3 **PASS**，S4 **运行中**。继续同一按量 RTX 4090 的原定全批计划，端到端上限为 12 月 13 日 22:00 KST。

2026-12-12 17:53 KST 更新。S3 seed 0 三组的 34 点／1,360 条主评分及三组末点各 40 条运动误差复跑通过。C 在 51,200,256 步取得 0.825997、40/40，两小时末点为 0.777842、35/40。S4 seed 1 A 于 14:45:24 完成云端验哈，本机 71 件原件（1,212,326,959 B）、12 个存档的 480 条独立评分及末点复跑全部通过。A 在 51.20M 为 0.147601、4/40，60,375,040 步的两小时末点降至 0.001790、0/40，保留原始结果。B 在 16:45:39 完成云端检查，原队列同秒开始 C。B 的 10 个合法存档和主要日志共 71 件、843,088,782 B 本机验哈通过。B 两小时实际 40,796,928 步，最后一个共同物理网格至多为 30.72M。B 全部 10 点、400 条主评通过，30.72M 为 0.296439、17/40，两小时末点为 0.279444、14/40。B 末点误差复跑于 17:52:47 开始。C 已存到 30.72M，主评分并行推进。账单截至 13:00:13 的 16 笔已支付记录共 ¥26.93 和 2.00 SJB，按账户分列，最终费用待结算。从 12 月 11 日 22:00 KST 保守核算授权余量。 [S3 全库报告](results/S3/report.md) · [S4 资源门禁](results/S4/seed1-budget.md) · [最新排期、计费与并行验证](results/S4/window-update.md)

| 阶段 | 当前 | 证据 | 下一步 |
|---|---|---|---|
| G0 | PASS | [锁定资产、真实 GPU 探针与跨主机 CPU 评分](results/S0/4090-preflight/README.md) | 门禁已经通过 |
| S0 | PASS | [实现审计](results/S0/report.md) · [13 项 CPU 测试及日志摘要](results/S0/test-summary.json) | 在 4090 上验证正式配置 |
| S1 | PASS | [正式配置 smoke、D 两分支和三组 1.024M pilot](results/S1/report.md) · [8 个独立评分、计数与哈希校验](results/S1/test-summary.json) | 已同步本机并核验初始化、末份权重与固定池 |
| S2 | PASS | [三动作机制实验](results/S2/report.md) · [严格验证](results/S2/test-summary.json) · [M 六条路径和八档批量](results/S2/M/README.md) | 云 CPU 30/30 个点，90 条逐动作结果；M 48/48；原始权重共 273 项已在本机验 SHA。 |
| S3 | PASS | [G2 预算与公共网格](results/S3/G2-budget.md) · [锁定资产与硬件复核](results/S3/preflight.txt) · [运行命令与启动证据](results/S3/startup.md) · [A 训练及备份验收](results/S3/a-training/README.md) · [B 训练及备份验收](results/S3/b-training/README.md) · [C 训练及备份验收](results/S3/c-training/README.md) · [本机 CPU 校准](results/S3/calibration/README.md) | 训练、原生备份、34 点主评分和三组末点误差齐备。 |
| S4 | IN_PROGRESS | [seed 1 启动](results/S4/seed1-startup.md) · [预算](results/S4/seed1-budget.md) | [D seed 0 同机 39 条](results/S4/d-seed0/README.md) 已验证。[A 训练与备份](results/S4/seed1/a-training/README.md) 已验证。[B 训练与备份](results/S4/seed1/b-training/README.md) 已验证，C 正在运行。[额外原件](results/S4/backup/README.md) · [seed 1 阶段报告](results/S4/seed1/report.md) · [已验评分](results/S4/seed1/evidence/verified-scores/eval-checkpoints.csv) · [实际存档](results/S4/seed1/evidence/all-checkpoints.csv) |
| S5 | NOT_STARTED | — | 汇总与交接 |

每阶段更新实际 commit、run ID、预算、墙钟、显存、异常、修正、证据链接。当前默认参数和预算是预注册建议，S0/S2 可依据实际资源按协议调整并留痕。R0 既有成绩不变。InstantTrack 未纳入。
