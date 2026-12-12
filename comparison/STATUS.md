# R1 当前状态

状态：G0、S0、S1、S2 **PASS**，S3 **PASS**，S4 **运行中**。继续同一按量 RTX 4090 的原定全批计划，端到端上限为 12 月 13 日 22:00 KST。

2026-12-13 03:28 KST 更新。S3 seed 0 的 34 个存档与三组末点误差复跑通过。C 在 51,200,256 步取得 0.825997、40/40，两小时末点为 0.777842、35/40。S4 seed 1 的 213 件原件、34 点 1,360 条主评及三组末点 120 条误差复跑通过。两小时末点 A 0.001790、0/40，B 0.279444、14/40，C 0.803832、38/40。seed 2 A 的 71 件原件、12 点 480 条主评及末点误差全部通过，末点 0.156875、5/40。B 完成 40,980,736 步，11 个存档、77 件原件及 7 件附加原件已验。B 的 11 点主评已齐，40.96M 与两小时末点的回报分别为 0.339038、0.336506，完成动作相同，均 20/40。C 在 00:57:53 完成队列验收，共 56,781,056 步、12 个存档。三组已验本机训练原件 219 件，seed 2 已验证 33/35 个点、1,320 条主评。C 两小时末点 0.822233、37/40，执行 436,865 步。80 和 100 分钟存档及 C 末点误差复跑待完成。九组正式训练与[两次 D 配对训练](results/S4/frozen-startup.md)均正常结束。全批训练原件重读 [1,896/1,896 项](results/S5/backup.json)通过。D 三个种子均已验收，共 39 点、117 条物理成绩和 126 个固定模型观测。两支从 200 轮起所有实际物理评分均为 0/3。03:27:34 第二次全量回读获得完全相同的原件回执。账单截至页面 12 月 13 日 02:00:11，同一实例 29 笔累计实付 ¥52.67 和 2.00 SJB，最终费用待结算。 [S3 全库报告](results/S3/report.md) · [S4 资源门禁](results/S4/seed1-budget.md) · [最新排期、计费与并行验证](results/S4/window-update.md)

| 阶段 | 当前 | 证据 | 下一步 |
|---|---|---|---|
| G0 | PASS | [锁定资产、真实 GPU 探针与跨主机 CPU 评分](results/S0/4090-preflight/README.md) | 门禁已经通过 |
| S0 | PASS | [实现审计](results/S0/report.md) · [13 项 CPU 测试及日志摘要](results/S0/test-summary.json) | 在 4090 上验证正式配置 |
| S1 | PASS | [正式配置 smoke、D 两分支和三组 1.024M pilot](results/S1/report.md) · [8 个独立评分、计数与哈希校验](results/S1/test-summary.json) | 已同步本机并核验初始化、末份权重与固定池 |
| S2 | PASS | [三动作机制实验](results/S2/report.md) · [严格验证](results/S2/test-summary.json) · [M 六条路径和八档批量](results/S2/M/README.md) | 云 CPU 30/30 个点，90 条逐动作结果；M 48/48；原始权重共 273 项已在本机验 SHA。 |
| S3 | PASS | [G2 预算与公共网格](results/S3/G2-budget.md) · [锁定资产与硬件复核](results/S3/preflight.txt) · [运行命令与启动证据](results/S3/startup.md) · [A 训练及备份验收](results/S3/a-training/README.md) · [B 训练及备份验收](results/S3/b-training/README.md) · [C 训练及备份验收](results/S3/c-training/README.md) · [本机 CPU 校准](results/S3/calibration/README.md) | 训练、原生备份、34 点主评分和三组末点误差齐备。 |
| S4 | IN_PROGRESS | [seed 1](results/S4/seed1-startup.md) · [seed 1 分组结果](results/S4/seed1/report.md) · [seed 2 启动](results/S4/seed2-startup.md) · [seed 2 训练与评分](results/S4/seed2/report.md) · [独立复算](results/S4/validation.md) · [额外原件](results/S4/backup/README.md) | [D seed 0 同机 39 条](results/S4/d-seed0/README.md) 已验证。seed 1 [主评分严格验收](results/S4/seed1/strict-validation/validation.json)通过，[C 误差复跑](results/S4/seed1/c-training/tracking-summary.json)通过。[D seed 1](results/S4/d-seed1/README.md)通过。[D seed 2](results/S4/d-seed2/README.md)通过。仅余 seed 2 两个在线存档和一项末点诊断。 |
| S5 | IN_PROGRESS | [训练原件验收](results/S4/backup/README.md) · [备份结束时的云端状态](results/S5/remote-idle-at-backup.txt) | [D 配对复核](results/S5/frozen/validation.json) · [物理评分](results/S5/frozen/physical.png) · [模型目标](results/S5/frozen/model.png)。全库验收和报告待完成。 |

每阶段更新实际 commit、run ID、预算、墙钟、显存、异常、修正、证据链接。当前默认参数和预算是预注册建议，S0/S2 可依据实际资源按协议调整并留痕。R0 既有成绩不变。InstantTrack 未纳入。
