# SuperMimic R1 验收记录

**G0 至 S5 全部通过。** 2026-12-13 04:23 KST 已完成本轮预定训练、评分、分析、备份和云端作业核查。使用同一 RTX 4090，256 个物理环境，训练种子 0、1、2。未启动额外训练。InstantTrack 仍暂停。

[最终报告](results/S5/FINAL_REPORT.md) · [学习交接](results/S5/LEARNING_HANDOFF.md) · [离线复核命令](results/S5/commands.txt) · [本批验收摘要](results/S5/test-summary.json)

## 结果

| 方法 | 3,072 万真实步档 | 两小时末点 | 三次末点完整跟踪 |
|---|---:|---:|---:|
| A · PPO-Sim | 0.084871 | 0.129171 ± 0.116037 | 19/120 |
| B · PPO-WM-online | 0.298173 | 0.325148 ± 0.041216 | 53/120 |
| C · SuperMimic-online | 0.693258 | 0.801302 ± 0.022303 | 110/120 |

回报先在每次训练的 40 条动作间等权平均，再报告三种子均值，± 为样本标准差。3,072 万步是所有配对齐全的最后一个共同物理档位。C 的 seed 0 在 51,200,256 步曾达到 0.825997、40/40，末点回落至 0.777842、35/40。seed 1 与 seed 2 的末点分别为 0.803832、38/40 和 0.822233、37/40。**本地协议有越过 0.82 的存档，尚未证明论文性能在同条件下稳定复现。**

## 分阶段证据

| 阶段 | 状态 | 验收内容 |
|---|---|---|
| G0 | PASS | [锁定依赖、动作与设备预检](results/S0/4090-preflight/README.md) |
| S0 | PASS | [实现审计](results/S0/report.md) · [13 项测试](results/S0/test-summary.json) |
| S1 | PASS | [单动作正式配置与 pilot、8 份主评、首次 A 优化前拦停与复核](results/S1/report.md) |
| S2 | PASS | [三动作 30 点 90 条](results/S2/report.md) · [六条前向路径 48 项](results/S2/M/README.md) |
| S3 | PASS | [正式预算](results/S3/G2-budget.md) · [seed 0 的 34 点](results/S3/report.md) · [CPU 回归](results/S3/calibration/README.md) |
| S4 在线 | PASS | [seed 1 的 34 点](results/S4/seed1/report.md) · [seed 2 的 35 点](results/S4/seed2/report.md) · [六张表复算](results/S4/seed2/evidence/independent-rebuild.json) |
| S4 固定模型 | PASS | [D0](results/S4/d-seed0/README.md) · [D1](results/S4/d-seed1/README.md) · [D2](results/S4/d-seed2/README.md) · [117 条物理评分，126 个固定模型观测](results/S5/frozen/validation.json) |
| S5 | PASS | [全库 103 点、4,120 条、末点 360 条复测](results/S5/online/validation.json) · [142 份本机主评证明](results/S5/timing/primary-proofs.csv) · [实测耗时](results/S5/timing/cpu-time.json) |

## 备份与计费

本机两次逐项核对 [1,896 件训练原件](results/S5/backup.json)，回执一致。文件按路径共 19,570,427,606 字节，权重和原始日志保存在私有 evidence 目录。[备份清单说明](results/S4/backup/README.md) · [云端队列退出及传输](results/S4/frozen-startup.md) · [最后一次只读检查](results/S5/remote-idle-final.txt)

同一实例截至页面 12 月 13 日 04:00:10 的累计实付为 ¥56.63 和 2.00 SJB，最终费用待平台结算。[账单口径与时间窗口](results/S4/window-update.md)。本记录未执行电源或计费操作。
