# R1 当前状态

**G0 至 S4 已通过，S5 汇总验收中。** 2026-12-13 04:22 KST，九组全库训练共 103 个实际存档、4,120 条独立物理结果，360 条末点复测精确一致。D 的三套来源与池、117 条同机评分、126 个模型观测均通过。云端训练和传输已结束。本机两次验算 1,896 项训练原件一致。阶段账单截至页面 04:00:10 为 ¥56.63 与 2.00 SJB，最终费用待结算。

[S3 全库报告](results/S3/report.md) · [S4 资源门禁](results/S4/seed1-budget.md) · [计费与并行验证](results/S4/window-update.md)

| 阶段 | 当前 | 证据 | 下一步 |
|---|---|---|---|
| G0 | PASS | [锁定资产、真实 GPU 探针与跨主机 CPU 评分](results/S0/4090-preflight/README.md) | 门禁已经通过 |
| S0 | PASS | [实现审计](results/S0/report.md) · [13 项 CPU 测试及日志摘要](results/S0/test-summary.json) | 在 4090 上验证正式配置 |
| S1 | PASS | [正式配置 smoke、D 两分支和三组 1.024M pilot](results/S1/report.md) · [8 个独立评分、计数与哈希校验](results/S1/test-summary.json) | 已同步本机并核验初始化、末份权重与固定池 |
| S2 | PASS | [三动作机制实验](results/S2/report.md) · [严格验证](results/S2/test-summary.json) · [M 六条路径和八档批量](results/S2/M/README.md) | 云 CPU 30/30 个点，90 条逐动作结果；M 48/48；原始权重共 273 项已在本机验 SHA。 |
| S3 | PASS | [G2 预算与公共网格](results/S3/G2-budget.md) · [锁定资产与硬件复核](results/S3/preflight.txt) · [运行命令与启动证据](results/S3/startup.md) · [A 训练及备份验收](results/S3/a-training/README.md) · [B 训练及备份验收](results/S3/b-training/README.md) · [C 训练及备份验收](results/S3/c-training/README.md) · [本机 CPU 校准](results/S3/calibration/README.md) | 训练、原生备份、34 点主评分和三组末点误差齐备。 |
| S4 | PASS | [seed 1](results/S4/seed1-startup.md) · [seed 1 分组结果](results/S4/seed1/report.md) · [seed 2 启动](results/S4/seed2-startup.md) · [seed 2 训练与评分](results/S4/seed2/report.md) · [独立复算](results/S4/validation.md) · [额外原件](results/S4/backup/README.md) | [D seed 0 同机 39 条](results/S4/d-seed0/README.md) 已验证。seed 1 [主评分严格验收](results/S4/seed1/strict-validation/validation.json)通过，[C 误差复跑](results/S4/seed1/c-training/tracking-summary.json)通过。[D seed 1](results/S4/d-seed1/README.md)通过。[D seed 2](results/S4/d-seed2/README.md)通过。[seed 2 的 35 点与 120 条末点复测](results/S4/seed2/report.md)通过。 |
| S5 | IN_PROGRESS | [训练原件验收](results/S4/backup/README.md) · [备份结束时的云端状态](results/S5/remote-idle-at-backup.txt) | [D 配对复核](results/S5/frozen/validation.json) · [物理评分](results/S5/frozen/physical.png) · [模型目标](results/S5/frozen/model.png)。正在汇总全库结果并复核两份报告。 |

每阶段更新实际 commit、run ID、预算、墙钟、显存、异常、修正、证据链接。当前默认参数和预算是预注册建议，S0/S2 可依据实际资源按协议调整并留痕。R0 既有成绩不变。InstantTrack 未纳入。
