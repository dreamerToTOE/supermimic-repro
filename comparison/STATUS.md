# R1 当前状态

状态：G0、S0、S1 **PASS**。用户确认现有租赁总授权约 30 小时，S2 已启动。

2026-12-11 韩国时间。G0 于 23:11:00 通过，S1 A 于 23:11:42 开跑。指定 RTX 4090 的空闲显存为 24,080 MiB，驱动 580.105.08。云端采用相同依赖锁的离线缓存与无渲染入口。实例实付单价、剩余时间与额外授权额度为 UNKNOWN。 [4090 预检及运行证据](results/S0/4090-preflight/README.md)

| 阶段 | 当前 | 证据 | 下一步 |
|---|---|---|---|
| G0 | PASS | [锁定资产、真实 GPU 探针与跨主机 CPU 评分](results/S0/4090-preflight/README.md) | 门禁已经通过 |
| S0 | PASS | [实现审计](results/S0/report.md) · [13 项 CPU 测试及日志摘要](results/S0/test-summary.json) | 在 4090 上验证正式配置 |
| S1 | PASS | [正式配置 smoke、D 两分支和三组 1.024M pilot](results/S1/report.md) · [8 个独立评分、计数与哈希校验](results/S1/test-summary.json) | 已同步本机并核验初始化、末份权重与固定池 |
| S2 | IN_PROGRESS | [三动作运行口径及计费基准](results/S2/plan.md) | C 预定端点供后续 M 与 D，继续完成 A/B 和独立 CPU 评分 |
| S3 | NOT_STARTED | — | 全库 seed0 |
| S4 | NOT_STARTED | — | seed1/2 |
| S5 | NOT_STARTED | — | 汇总与交接 |

每阶段更新实际 commit、run ID、预算、墙钟、显存、异常、修正、证据链接。当前默认参数和预算是预注册建议，S0/S2 可依据实际资源按协议调整并留痕。R0 既有成绩不变。InstantTrack 未纳入。
