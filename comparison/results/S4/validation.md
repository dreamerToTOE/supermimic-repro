# 从原件重建 S4 独立评分

每个种子从云端已完成的训练清单、本机原生镜像及逐点原始评分证明重建。无需启动仿真或训练。必须在有相应原件的本机执行，Git 只保留摘要、校验和和逐条结果。默认输入为 `evidence/r1-s4/seedN/`。一次流式接收的批次汇总可能只有最后一行，不用于科学统计。

1. [重建程序](../../aggregate_s4.py) 枚举原生 checkpoint，读取 `local-primary` 和 `local-overlap` 下已发布的证明。唯一键为运行名和存档编号。只允许逐动作科学字段相同的重复键。途中目录和旧尝试保留在原处。输出目录使用指向原始评分的链接，不能把这些链接当作新的异机备份。
2. [严格校验](../../validate_s4_seed.py) 读取原始配置、事件、采样、训练计数、训练权重与 SHA，复算保存边界、评分环境、输入、逐条结果和警告。退出码 0 代表优先网格通过，2 代表尚缺优先点，1 代表冲突或失败。完整验收另外要求所有存档的主评分和每组末点的 40 条误差复跑通过。误差复跑独立于主评，见[同机一致性回归](window-update.md)。
3. [观测统计](../../observed_scores.py) 使用相邻已评分存档定位阈值。首个缺点之后不补值。[配对统计](../../matched_stats.py) 逐个训练种子分别在公共实步、墙钟和 B/C 等想象步位置计算差值，然后汇总均值、样本标准差和有效种子数。每个方法有记录的描述性统计与三组都齐的主比较单列。保留原始合法边界的步数。

## 复跑单个种子

在仓根执行。将 `seed=1` 换成 `seed=2` 即切换种子。若目前仍在评估，严格校验可返回 2，后续可换新目录重建。主评使用冻结 3.13.15 环境。辅助 CSV 汇总使用本机 Python 3.10.12。

```bash
set -eu
seed=1
py=upstream/supermimic/.venv/bin/python
raw="evidence/r1-s4/seed$seed/remote-runs"
out="$(mktemp -d)"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -B comparison/aggregate_s4.py --seed "$seed" --out-dir "$out/scores"
"$py" -B comparison/validate_s4_seed.py --seed "$seed" \
  --a "$raw/r1-s4-a-seed$seed" --b "$raw/r1-s4-b-seed$seed" \
  --c "$raw/r1-s4-c-seed$seed" --scores "$out/scores" --out-dir "$out/verified"
python3 -B comparison/observed_scores.py --grid "$out/verified" \
  --scores "$out/scores/eval-checkpoints.csv" --out-dir "$out/observed"
```

## 从 Git 中的表格复算跨种子比较

以下命令只读取仓库里的 CSV。完整三种子数据齐备后，在 `--grid` 和 `--scores` 末尾分别追加 seed 2 的对应路径，并在 `--seeds` 末尾追加 `2`。

```bash
s3=comparison/results/S3/evidence
s4=comparison/results/S4/seed1/evidence
out="$(mktemp -d)"
python3 -B comparison/matched_stats.py --grid "$s3" "$s4" \
  --scores "$s3/validated-score-checkpoints.csv" "$s4/verified-scores/eval-checkpoints.csv" \
  --seeds 0 1 --out-dir "$out/matched"
```

## 回归记录

2026-12-12 19:05 KST 以 seed 1 的 26 个已评分点、1,040 条记录检查仓内入口。原有脚本和仓内版本产生逐字节相同的 2 张主评表、运行信息、校验 JSON 和 3 张验证表。两套程序均判定当时尚缺 6 个优先点，全网格总缺 8 个。以 seed 2 要求传入 seed 1 的材料，校验器拒绝。用本机 Python 3.10.12 复算的配对表与当时提交的 CSV 逐字节相同。Python 3.13.15 进行同一统计时，仅 21 格样本标准差因浮点舍入相差至多一个相邻可表示数，均值、原始分数、样本数、配对和达线判定均相同。

## 跨阶段复核与交接表

[全库汇总](../../summarize_online.py)读取每个已完成种子的严格校验和两张评分表，核对 SHA、实际计步、全库 40 条输入、分母、评分及末点误差的原始字段。完成率、执行区间平均奖励和全局／对齐误差均保留。阈值复用原相邻观测算法。末点对照按预定停止条件解释，等交互或等墙钟比较使用上节的匹配表。

[冻结模型汇总](../../summarize_frozen.py)从本机评分表、固定模型日志及逐组证明重建。每个种子单列预训练和起点池开销，核对源模型、冻结前后摘要、索引流、每 50 轮固定模型观测和每 200 轮的独立物理观测。先在同种子、同策略轮数上计算 BPTT 减去 PPO 的差，再按种子统计，样本标准差在 n=1 时留空。

以下为 12 月 12 日 22:14 KST 的回归命令。全库复算通过 68 点、2,720 条和 240 条末点复跑，单独篡改误差一致性标志、评分表或严格校验状态均被拒绝。冻结模型复算通过 1 份三动作来源、12 次独立分支评分及 42 个固定模型点。完整执行时去掉两个 `--through-seed` 参数及其取值，使用默认的 0、1、2。输出需使用空的新目录，使用正常 Python 解释器并保留断言。

```bash
out="$(mktemp -d)"
py=upstream/supermimic/.venv/bin/python
"$py" -B comparison/summarize_online.py --through-seed 1 --out-dir "$out/online"
"$py" -B comparison/summarize_frozen.py --through-seed 0 --out-dir "$out/frozen"
```
