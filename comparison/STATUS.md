# R1 当前状态

状态：G0、S0、S1、S2 **PASS**，S3 **运行中**。现有租赁总授权约 30 小时。

2026-12-12 07:32 KST 更新。S3 A、B 已分别在两小时墙钟上限完成 61,341,696 和 39,987,456 个真实控制步。两组原生存档和训练日志已经本机核验。C 于 07:24:52 KST 从同一串行队列接续。S2 独立 CPU 网格和本机备份核验均通过。截至已核对的三笔实例账单，余额扣款 ¥3.20，另扣 1.98 SJB。总费用尚未结算，运行按 12 月 11 日 22:00 KST 的保守起点核算授权余量。 [4090 预检](results/S0/4090-preflight/README.md) · [实例账单与额度口径](results/S2/plan.md#实例账单与额度)

| 阶段 | 当前 | 证据 | 下一步 |
|---|---|---|---|
| G0 | PASS | [锁定资产、真实 GPU 探针与跨主机 CPU 评分](results/S0/4090-preflight/README.md) | 门禁已经通过 |
| S0 | PASS | [实现审计](results/S0/report.md) · [13 项 CPU 测试及日志摘要](results/S0/test-summary.json) | 在 4090 上验证正式配置 |
| S1 | PASS | [正式配置 smoke、D 两分支和三组 1.024M pilot](results/S1/report.md) · [8 个独立评分、计数与哈希校验](results/S1/test-summary.json) | 已同步本机并核验初始化、末份权重与固定池 |
| S2 | PASS | [三动作机制实验](results/S2/report.md) · [严格验证](results/S2/test-summary.json) · [M 六条路径和八档批量](results/S2/M/README.md) | 云 CPU 30/30 个点，90 条逐动作结果；M 48/48；原始权重共 273 项已在本机验 SHA。 |
| S3 | IN_PROGRESS | [G2 预算与公共网格](results/S3/G2-budget.md) · [锁定资产与硬件复核](results/S3/preflight.txt) · [运行命令与启动证据](results/S3/startup.md) · [A 训练及备份验收](results/S3/a-training/README.md) · [B 训练及备份验收](results/S3/b-training/README.md) · [本机 CPU 校准](results/S3/calibration/README.md) | A 全网格评分与末点误差复核通过，B 评分与 C 训练并行。 |
| S4 | NOT_STARTED | — | seed1/2 |
| S5 | NOT_STARTED | — | 汇总与交接 |

每阶段更新实际 commit、run ID、预算、墙钟、显存、异常、修正、证据链接。当前默认参数和预算是预注册建议，S0/S2 可依据实际资源按协议调整并留痕。R0 既有成绩不变。InstantTrack 未纳入。
