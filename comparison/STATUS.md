# R1 当前状态

状态：PLANNED / NOT_STARTED（仅计划，未实现新代码、未运行训练）。

2026-12-11：用户已租用 RTX4090，主对照硬件已调整。G0 接入及 GPU/依赖/资产/授权租期验收尚未执行；实际实例型号、驱动、吞吐、剩余时长和费用待 Codex 实测。参见 [4090执行手册](04_RTX4090_RUNBOOK.md)。

| 阶段 | 当前 | 证据 | 下一步 |
|---|---|---|---|
| S0 | NOT_STARTED | — | G0租卡预检；读锁定源码与论文，建立对照实现与测试 |
| S1 | NOT_STARTED | — | 单动作 smoke / ETA |
| S2 | NOT_STARTED | — | 三动作与固定 WM、吞吐测试 |
| S3 | NOT_STARTED | — | 全库 seed0 |
| S4 | NOT_STARTED | — | seed1/2 |
| S5 | NOT_STARTED | — | 汇总与交接 |

每阶段更新实际 commit、run ID、预算、墙钟、显存、异常、修正、证据链接。当前默认参数和预算是预注册建议，S0/S2 可依据实际资源按协议调整并留痕。R0 既有成绩不变。InstantTrack 未纳入。
