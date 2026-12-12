# D seed 0 同机复核

S2 原主结果来自云 CPU，继续保留。S4 跨种子分析在同一台 i7-10700F 上对照。这里复用本机已有的三动作 C 来源终点和 D 两支的独立评分证明。原本 D-BPTT 的第 0 轮与 D-PPO 共享均值权重，12 月 12 日用 D-BPTT 对应的原配置和 Actor 单独补齐该点评分。此次独立进程约 8 分钟，执行 38,613 步。两支初态和 C 来源的本机回报均为 0.7334752977、3/3。S2 云主评同点为 0.73355800、3/3，分开列出。

已验证 13 个检查点、39 条本机动作评分和 1,000 轮共享起点索引。固定 WM 评分每支 21 个点，独立物理评分每支 6 个点。首个更新后的物理评分点为第 200 轮，两支均 0/3。末点 PPO 回报 0.00104263、172 步，BPTT 回报 0.00258760、167 步。完整 S2 校验器复跑的 JSON 和原始 S2 摘要逐字段相等。

[源池、SHA 和验收记录](validation.json) · [物理汇总](eval-checkpoints.csv) · [逐动作](eval-per-clip.csv) · [固定模型观测](fixed-observations.csv) · [原 S2 结果](../../S2/report.md) · [多种子配对校验器](../../../validate_s4_pair.py)

复算命令从复现仓根执行，依赖已验的本机原件及评分目录。选择 0、200、400、600、800、1,000 轮和实际终点的并集。主评分与诊断结果分目录保留。

```bash
s=evidence/r1-s2/cpu-scores
d=evidence/r1-s4/d-seed0
python3 -B comparison/validate_s4_pair.py --seed 0 --runs evidence/r1-s2/remote-runs \
  --scores "$s"/{c,d-ppo,d-bptt-*-local} "$d/local-bptt-zero" --out-dir "$d/recheck"
```

按相同的起点和独立评分汇总[两支的全部共同观测](paired-observations.csv)、[预训练及策略优化的分项计时](timing.csv)和[按动作、预测时域拆开的误差](wm-prediction-error.csv)。原始阶段日志沿用 [S2 目录](../../S2/report.md)。D-PPO 的完整 GPU 采样比初次传输多 4 个训练结束后的空闲样本，峰值相同，见[清点证明](../backup/README.md)。
