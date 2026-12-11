# SuperMimic GenCoord G1 复现

复现固定版本的 SuperMimic GenCoord G1，覆盖 RTX 3070 的显存边界和 RTX 4080 上的完整训练、独立 CPU 评估及碰撞容量对照。冻结 CPU 协议下，本地最高等权 Normalized Return 为 **0.797678**，40 条中 **37 条完整跟踪**，对应 seed 1 的 61,440,256 个真实控制步。论文 Fig. 4(a) 的 **0.82** 为参考，论文性能复现尚未验收。 [完整归档索引](archive/README.md) · [RTX 3070 阶段报告](R0-report.md) · [论文可比性](config-audit.md)

## 锁定环境

[版本清单](versions.md) 记录两个上游、锁文件、平台和运行证据。两仓必须同级，`supermimic/uv.lock` 的 editable mjlab 指向 `../mjlab_research`。

```bash
mkdir -p upstream
git clone https://github.com/HybridRobotics/supermimic.git upstream/supermimic
git clone https://github.com/HybridRobotics/mjlab_research.git upstream/mjlab_research
git -C upstream/supermimic switch --detach 5fb92297ab4fe3d86629d9f0c635334791bb0d5f
git -C upstream/mjlab_research switch --detach 379c55e88b1dec73f93943e524a879b2ebbf45c5
source scripts/environment.sh
cd upstream/supermimic
uv lock --check
uv sync --locked --python 3.13
uv run --locked python src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 --help
uv run --locked python src/supermimic/scripts/play.py SuperMimic-GenCoord-G1 --help
uv run --locked python src/supermimic/scripts/benchmark.py --help
uv run --locked python "$R0_ROOT/scripts/probe.py" imports
for stage in torch warp inductor graph; do
    CUDA_VISIBLE_DEVICES=0 uv run --locked python "$R0_ROOT/scripts/probe.py" "$stage"
done
cd "$R0_ROOT"
```

按 [动作及机器人记录](motion-assets.md) 准备文件，逐条校验 [数据清单](data-manifest.csv)。从 source 后的复现仓根目录运行 G1 和训练。

```bash
export SUPER_MIMIC_GPU=0
export SUPER_MIMIC_MOTION="$R0_ROOT/data/npz/run1_subject5.npz"
CUDA_VISIBLE_DEVICES="$SUPER_MIMIC_GPU" uv run --locked --project "$R0_ROOT/upstream/supermimic" \
    python scripts/probe.py g1 "$SUPER_MIMIC_MOTION"

R0_STEADY_WINDOW=300 scripts/run-train.sh r0-smoke \
    --motion-file "$SUPER_MIMIC_MOTION" --num-envs 64 \
    --runner.max-iterations 1601 --runner.save-interval 800
```

记录脚本从独立的 `runs/<run-name>/` 调用官方 `train.main()`。Runner 仍在自身日志子目录按默认逻辑覆盖保存。记录器在完整保存返回时归档三份权重与配置，阶段记录保存在 `phases.jsonl`，日志和设备、进程显存采样与该次运行放在同一目录。阶段事件时间为 UTC，设备采样使用主机时间。W&B 按离线模式运行。运行目录唯一，重跑时使用新的名称。

R0 的本机故障复现分别以 32 环境的短跑和全库的首次 learner 作为对照。两条命令应顺序、独立执行，以便对比设备占用。下列命令用新名称保留本次证据。

```bash
scripts/run-train.sh r0-smoke-32-retry \
    --motion-file "$SUPER_MIMIC_MOTION" --num-envs 32 \
    --runner.max-iterations 3201 --runner.save-interval 320

R0_DIAGNOSTIC=1 R0_DIAGNOSTIC_EAGER_INDEX=1 scripts/run-train.sh r0-full-64-diagnostic-retry \
    --motion-file "$R0_ROOT/data/npz/*.npz" --num-envs 64 \
    --runner.max-iterations 161 --runner.log-interval 10 --runner.save-interval 160

scripts/run-train.sh r0-full-32-retry \
    --motion-file "$R0_ROOT/data/npz/*.npz" --num-envs 32 \
    --runner.max-iterations 321 --runner.log-interval 10 --runner.save-interval 320

scripts/run-train.sh r0-full-64-assets-retry \
    --motion-file "$R0_ROOT/data/npz/*.npz" --num-envs 64 \
    --runner.max-iterations 1 --runner.log-interval 10 --runner.save-interval 160
```

单动作通过后依次尝试完整数据的 64、128、256、512、1024、2048、4096 环境。每个档使用一个新的进程，前档通过后启动下一档，遇到显存失败时按报告里的阶段选择补测档位。

```bash
scripts/sweep-point.sh 64
python3 scripts/summarize_windows.py runs/r0-full-64
```

每档先填满每环境 1,000 行的 Replay Buffer，两段计时窗口各含 81,920 个真实控制步，再在末尾执行保存。记录器在窗口边界等待 GPU 完成，墙钟包括本窗口内日志和诊断记录本身的开销。最终保存、归档、退出分别记录。分项主机耗时含调度与等待，GPU 操作用另一次 `R0_DIAGNOSTIC=1` 短跑的 CUDA Events 核实。诊断标注为 eager 的部分来自 learner 的第三次 warm-up，常规吞吐来自确认出现 graph replay 的窗口。一次同步窗口只按实际墙钟计算整体速率。

更新后的 checkpoint 验证命令使用步骤 0 与最后一次已保存的步骤。独立物理评估见 [评估协议](eval-protocol.md)。

```bash
uv run --locked --project upstream/supermimic python scripts/compare_checkpoints.py \
    runs/r0-smoke/checkpoints/step-000000 runs/r0-smoke/checkpoints/step-001600
```

`upstream/`、`data/`、`runs/`、`evidence/` 和 `.cache/` 由本地管理。数据与模型权重通过 manifest 和运行目录内的 SHA-256 文件定位。
