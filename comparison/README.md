# SuperMimic 对照实验 R1（计划，尚未执行）

## 目的
本轮是求职主项目的机制对照，不是继续堆训练预算，也不是声称复现论文所有结果。完成后由 ChatGPT 与用户分析，再恢复第二章学习。既有 R0 归档不可改写；InstantTrack 不在范围内。

基线：SuperMimic 5fb92297ab4fe3d86629d9f0c635334791bb0d5f、mjlab_research 379c55e88b1dec73f93943e524a879b2ebbf45c5；论文 arXiv:2610.28480v3，Fig. 4/5 与 §4.2。先检查原文、固定源码及可用 PPO 实现，明确哪些是作者原始方法，哪些是本项目新写的近似对照。不得用最新 upstream 代替锁定版本。
- [R0 归档](../archive/README.md)；[训练](../archive/training/README.md)；[配置差异](../config-audit.md)；[评估](../eval-protocol.md)；[版本](../versions.md)。
- R0 seed1 61,440,256 真实控制步、0.797678 / 37/40、RTX4080 1:27:49；seed0 40,960,256 步、0.784971 / 38/40。历史记录是参考，不自动并入公平实验。论文 0.82 仍只是参考，不是已验收性能。

## 2026-12-11 硬件修订
用户已租用 RTX4090；R1 正式实验全部统一使用该租用平台，不再等待 RTX4080。保持原256环境及 learner 配置，旧4080数据仅作历史参考。先完成 [RTX4090 接入与成本门禁](04_RTX4090_RUNBOOK.md)，再依原 R1 阶段执行。未授权额外租卡/续租。

## 四个比较模块
| ID | 方法 | 研究问题 |
|---|---|---|
| A | PPO-Sim | 同物理环境、相同任务下传统策略梯度的基线 |
| B | PPO-WM-online | 与 C 同在线采集/WM 学习框架，但 Actor 使用 PPO；检验综合效率差异 |
| C | SuperMimic-online | 锁定代码核心 BPTT 基线；检验完整方法 |
| D | 固定共享 WM：PPO-WM-frozen vs BPTT-WM-frozen | 同模型、起始状态分布和目标下，隔离梯度优化机制 |
| M | forward / learner 微基准 | 分离物理步、WM 前向及 BPTT/ PPO 计算成本 |

A/B/C 对比真实交互、训练时间和最终物理表现；D 对比想象步数、更新时间及固定模型上与物理评估的差距。M 不能替代端到端训练。不得把 A/B/C 差距全部归因于单一变量；不得把 M 的前向倍率与 D 的步数倍率直接相乘。模型预测低误差也不等于梯度准确。本轮不实现梯度正则等新算法；梯度诊断放在最后可选项。

## 文档入口
- [01_PROTOCOL](01_PROTOCOL.md)：控制变量、指标、实现检查与统计定义。
- [02_STAGES](02_STAGES.md)：逐阶段运行、验收、预算与中止规则。
- [03_CODEX](03_CODEX.md)：执行指令、产物和交接要求。
- [04_RTX4090_RUNBOOK](04_RTX4090_RUNBOOK.md)：已租4090快速验收、实测估时、计费及资产持久化。
- [STATUS](STATUS.md)：实时进度表（初始全部未运行）。

选择独立分支 codex/supermimic-comparison，保持 codex/supermimic-archive 原样。代码与结果分别放 comparison/ 下，尽量复用现有 scripts，官方两个 checkout 保持 detached 固定 SHA 且不直接改写。计划中的命令/脚本名须由 Codex 实现或验证后才能执行。
