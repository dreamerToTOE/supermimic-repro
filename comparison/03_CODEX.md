# Codex 执行任务（R1）

用户要求先完成对照与分析，再继续学习。你负责实现、运行、记录；不承担教学。阅读本目录 README、01_PROTOCOL、02_STAGES、04_RTX4090_RUNBOOK、STATUS，以及 R0 归档。严格依据固定上游 commits 和论文 v3。没有现成 PPO-WM 时自行实现可审计的对照，不声称官方复现。不要改动已归档分支、原始数据/权重或上游 checkout。

## 启动
用户已经租用 RTX4090，不需要等待实验室显卡。先确认在已授权租卡实例执行或已有用户提供的远程连接，禁止猜测连接信息。按04手册完成G0预检。
在已有本地 supermimic-repro 仓根检查未提交改动；若有冲突保留并报告，不强制切分支或清理。干净时：
```bash
git fetch origin
git switch codex/supermimic-comparison
# 若本地分支不存在，使用 git switch --track origin/codex/supermimic-comparison
# 确认工作区干净后同步；有分叉则报告，不 force/reset
git pull --ff-only origin codex/supermimic-comparison
git status --short
git log -1 --oneline
git -C upstream/supermimic rev-parse HEAD
git -C upstream/mjlab_research rev-parse HEAD
nvidia-smi
source scripts/environment.sh
```
缺 checkout 或依赖时按根 README 安装，不修改锁文件。核对数据 manifest 和 GPU 占用，缺资源只做可执行的 S0/测试并明确阻塞。

## 实施与执行
1. S0 先核查原论文与源码，输出 PPO 基线可用性、接口差异、soft termination 处理的公式、实验配置和预算。实现本地适配及统一训练/评估 CLI，单元测试、CPU 回归；给出真实可运行命令及 --help 证据。建议代码目录 comparison/src/、comparison/tests/、comparison/configs/，不要假定已经有 train_compare.py 或其他新脚本。
2. S1 单动作 smoke、计数/独立评估/显存和稳态估时；先输出门禁结果再进入 S2。
3. S2 三动作机制实验与 M 微基准，冻结共享 WM 的 PPO/BPTT 对照，按预算筛选 PPO 超参。报告所有候选与失败，不挑有利结果。
4. S3/S4 全库正式对照；同一独占 RTX4090、同 256 env、相同真实步/墙钟上限、seed0/1/2，C 也重新跑以确保统一计时和配置。保留 checkpoint 和 CPU 评分证据。超过48h总预计时长、超出现有授权租期/费用、需新增租卡或续租、GPU不可用时停止并报告；不自动付费。先完成seed0三组，再逐个完成seed1/2配对。
5. S5 汇总与可选梯度诊断。即使 PPO 获胜、WM 表现差、论文倍率未出现，也如实报告。代码不静默修改配置，任何修订记录原因、前后对照、受影响 run。

## 每阶段归档规范
- 每个阶段完成或阻塞后更新 STATUS.md，逐阶段独立 commit/push 到 codex/supermimic-comparison。不得直接 merge 默认归档分支。
- comparison/results/S0/ ... S5/：report.md，commands.txt，effective-config.json 或每 run 配置，metrics.csv，test-summary.json，关键日志/sha256/环境与计时证据；每 run 唯一 ID；实际命令可复制。大权重、全量日志、原始动作安全保留在已授权本地或持久盘，记录路径和 hash 并验证可读，释放租卡前向用户报告备份状态，不提交大文件/凭据。
- comparison/results/S5/FINAL_REPORT.md：实验问题/假设、实现与论文差异、每阶段 PASS/FAIL/等、异常→原因→解决→残余问题、各方法真实步/想象步/更新数/训练时间/显存、完整跟踪与逐动作物理评分、每 seed 的曲线及均值标准差、阈值时间区间/未达标、M 吞吐数据、D 想象与真实差距。解释三种效率（样本/计算/梯度）各自支持什么结论，不相乘、不夸大泛化；列出无法隔离的混杂因素。给出图及 CSV、日志相对链接。
- comparison/results/S5/LEARNING_HANDOFF.md：给 ChatGPT 的技术学习交接，按“实验想验证什么→控制变量→实际观察→能得出的结论→不能得出的结论→下一步”组织；包含 PPO-Sim vs PPO-WM-online vs SuperMimic-online、固定 WM PPO/BPTT 对照、前向微基准及异常，附确切路径/commit。补充对 BPTT、Critic bootstrap、模型偏差、时间/样本/想象步差异的实验证据。不要写仅有术语的教学文。

不要求所有组达到0.82，不允许为了通过而伪造结果。计划完成判定：核心 A/B/C、D、M 都有可核验证据，正式多种子完整或明确 PARTIAL（附原因与缺项），最终交接报告存在并推送。若关键实验阻塞，先提交已完成部分并报告需要的具体资源或决策。
