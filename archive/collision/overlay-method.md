# 35／502 候选容量对照的复跑方法

操作对象是锁定 `mujoco-warp==4.0.1` 的 CPU 私有拷贝。保留原安装、训练代码与原生评分。原依赖可从 [SuperMimic 的锁文件](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/uv.lock) 获得。归档提供变更前后的文件 SHA-256，第三方包源码与已构建副本由复跑者在本机准备。 [变更和补丁哈希](overlay-hashes.json)

## 创建评估专用副本

1. 用锁定 venv 的 `importlib.metadata.distribution("mujoco-warp").locate_file("mujoco_warp")` 获取实际安装目录。复制到新目录的 `mujoco_warp/`，排除 `__pycache__` 和 `*.pyc`。记录所有相对路径和哈希，原包与改动后的副本共应有 283 个文件保持相同，变更限于下列三处文件。
2. 在 `_src/collision_driver.py` 的 NXN 分支，传给 `nxn_broadphase` 的候选写入上限改为 `ctx.collision_pair.shape[0]`，保持其他分支的上限和调度。定义 `CANDIDATE_CAPACITY = int(os.environ.get("R0_CANDIDATE_CAP", "35"))`，接受 35 或 502。前向碰撞创建 `create_collision_context(CANDIDATE_CAPACITY)`。创建前检查单 CPU world、`naconmax=35`、实际接触距离数组长 35、`naccdmax=35`、`njmax=250`、NXN 分支、69 个 geom、502 个预筛选对、无 flex、SDF 或 sleep、`awake_prev` 为空。预筛选对类型为 66 项上三角分布，非零索引 2、3、21、22、30 的计数分别为 2、31、1、59、409。
3. 在 `_src/collision_primitive.py` 的 primitive narrowphase，把遍历的 `dim` 改为 `ctx.collision_pair.shape[0]`。原实际接触的 push 槽位和容量不变。
4. 在 `_src/forward.py` 的 `_next_time_builder` 中另传 candidate capacity，把广相溢出条件改为 `ncollision > wp.static(candidate_capacity)`。保留 overflow 位及打印，打印包含候选与实际接触上限。构建积分内核时用 `collision_driver.CANDIDATE_CAPACITY` 实参，实际接触、CCD、约束及稀疏约束的检查均沿用原实现。
5. 对齐本实验副本的字节版本时可用 [overlay-hashes.json](overlay-hashes.json) 的三个前后哈希和历史补丁哈希核对。自行按说明实施的等价代码可能使用不同命名或注释，其源文件哈希也会不同。先完成隔离 35 与原生 35 的短配对，验收分数、步数、终止和累计奖励严格一致，再跑同 checkpoint 的 502。

原版 `naconmax` 由 35 个单 world 接触槽位推导，NXN 候选与实际接触依赖同一上限。早期共享探针给 `put_data` 显式传 `naconmax=256, naccdmax=35`，由此同时放大候选和实际接触槽位。其结果只作为早期辅助对照。隔离 35／502 主实验均验收 `nworld=1`，原生 `nconmax=35`、`naconmax=35`、CCD 35、约束行 250、稀疏约束容量 5,795。

## 新进程评分

从仓根执行，`R0_CANDIDATE_OVERLAY` 指向上一步准备的目录，Python 仍使用锁定解释器。示例给出指定权重下的全库诊断。重跑短配对时，在新目录中只为 [固定选样](data/library/checkpoint-identities.json) 创建 NPZ 软链接，把 glob 和条数改为实际选样，先以 35 跑一次。A 的八条与 seed 0 的五条名单可在对应的逐条 CSV 中读取。

```bash
PY=upstream/supermimic/.venv/bin/python
R0_CANDIDATE_OVERLAY="$PWD/evidence/archive-candidate-overlay"
R0_CHECKPOINT_DIR=runs/r0-4080-budget-256/checkpoints/step-160000
output=evidence/archive-candidate-502
mkdir -p "$output"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONUNBUFFERED=1 PYTHONPATH="$R0_CANDIDATE_OVERLAY" R0_CANDIDATE_CAP=502 \
  /usr/bin/time -v -o "$output/wall.txt" "$PY" -u archive/collision/evaluate-candidate.py \
  --overlay "$R0_CANDIDATE_OVERLAY" --record-dir "$output" \
  --motion-file 'data/npz/*.npz' --expected-clips 40 \
  --checkpoint "$R0_CHECKPOINT_DIR/actor.pt" \
  --runner-config "$R0_CHECKPOINT_DIR/effective-config.json" \
  --out-dir "$output/results" --device cpu --seed 0 >"$output/eval.log" 2>&1
```

把 `R0_CANDIDATE_CAP` 改为 35 并使用新的输出目录以验证副本原槽位。每个容量及 checkpoint 都应使用独立进程。固定运行记录中的三个稳定 502 全库进程最多并发三项。由 `/usr/bin/time` 取外部墙钟。 [每段进程时间](data/library/full-validation.json) · [告警及逐条日志摘录](logs/)

观测器从每次积分完成后、单独的 `forward` 前读取 `ncollision`、`nacon`、`nefc`。每个计分控制步对应 4 次子步。两个碰撞计数先自增再尝试写入，等于容量表示刚好用满，大于容量表示至少一个候选或接触槽未写入。观测范围覆盖闭环积分，辅助的 reset 与 forward 各有其碰撞过程。CCD 与稀疏约束另外读取日志。 [三组归档观测与比较](data/library/full-validation.json)

归档脚本单独做过一次 CPU 冒烟复核。用 A 的 step 0 Actor 重跑 `run1_subject5`，原生 35、隔离 35 与隔离 502 均得 41 步及相同回报，两个隔离进程分别观测到 164 个评分物理子步。 [归档脚本复核](cpu-probes/archive-wrapper-test.json)
