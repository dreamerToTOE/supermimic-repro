# R0 运动与 G1 资产

R0 的动作源为 `lvhaidong/LAFAN1_Retargeting_Dataset` 固定版本 `ce1572906efe6157840e8474d5a0d7aa87481e74`。作者默认 registry `supermimic/wandb-registry-motions/lafan_run1_subject5:latest` 的匿名元数据查询返回 HTTP 403，未取得 artifact 版本和 digest。公开 issue 记录了外部账号解析组织失败，并给出相同 Hugging Face clip 的本地转换路径。锚定数据文件已逐条核实为固定 revision 树中的 Git blob。 [训练调用](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/scripts/train_utils.py#L14-L34) · [issue #28](https://github.com/HybridRobotics/supermimic/issues/28) · [固定 G1 列表](https://huggingface.co/api/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/tree/ce1572906efe6157840e8474d5a0d7aa87481e74/g1)

数据卡将基础 LAFAN1 动捕标注为 CC BY-NC-ND 4.0。该 Hugging Face revision 根目录另有 Unitree 版权所有的 BSD-3-Clause 文本，数据卡没有解释它对 G1 CSV 的适用范围。复现仓归档来源、哈希和生成脚本。 [固定数据卡](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/raw/ce1572906efe6157840e8474d5a0d7aa87481e74/README.md) · [固定 LICENSE](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/raw/ce1572906efe6157840e8474d5a0d7aa87481e74/LICENSE) · [Ubisoft 原始数据说明](https://github.com/ubisoft/ubisoft-laforge-animation-dataset#ubisoft-la-forge-animation-dataset-lafan1)

## 转换与边界

| 项目 | R0 |
| --- | --- |
| 冒烟动作 | `data/npz/run1_subject5.npz`，源为 `g1/run1_subject5.csv`。 |
| 全库 | `data/npz/*.npz`，固定 G1 目录内的 40 条。按文件名排序、逐条转换。 |
| CSV 输入 | 264,705 帧，30 Hz。时间跨度按每条 `(帧数−1)/30` 求和为 8,822.166667 秒。 |
| NPZ 样本 | 50 Hz 帧网格合计 441,140 帧，跨度 8,822.000 秒（2.45056 小时）。每条有 5,109 至 13,656 帧。 |
| 训练口径 | 单控制步 0.02 秒。motions 容器有六组 `float32` 数组，每参考帧 71 个标量，合计 125,283,760 字节（119.48 MiB）。这项是参考张量大小。 |
| 论文可比性 | 库规模与 Fig. 4 的 40 条、2.45 小时一致。公开论文没有列出 40 条的文件指纹、具体 retarget revision 或生成脚本版本，无法对齐逐条姿态和速度、片段边界及训练采样轨迹。 |

转换调用锁定 mjlab 的 `csv_to_npz.MotionLoader`，在 CPU 上跑与官方 CLI 相同的插值和梯度逻辑，按 clip 写到各自路径。原始列为世界系 pelvis 位置、`xyzw` 四元数、29 个以弧度表示的关节角，输出是世界系 root 位姿及速度，四元数按 `wxyz`，关节速度为 rad/s。开始帧原样转换，结束网格落在输入末帧或之前，终点差小于一个输出周期。每条在写盘前检查形状、有限值、四元数单位范数和首尾位置。运行器经固定依赖按升序 glob，核对每条的帧率和完整关节顺序，再按独占 `motion_ends` 累积索引。 [官方转换及 NPZ 字段](https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/scripts/csv_to_npz.py#L45-L159) · [NPZ 字段](https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/scripts/csv_to_npz.py#L226-L237) · [MotionLoader](https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/tasks/tracking/mdp/commands.py#L50-L147) · [论文 Fig. 4](https://arxiv.org/pdf/2610.28480v3#page=7)

```bash
CUDA_VISIBLE_DEVICES= upstream/supermimic/.venv/bin/python scripts/prepare_motions.py run1_subject5
CUDA_VISIBLE_DEVICES= upstream/supermimic/.venv/bin/python scripts/prepare_motions.py
CUDA_VISIBLE_DEVICES= upstream/supermimic/.venv/bin/python scripts/check_g1_assets.py
```

## 机器人和坐标

`SuperMimic-GenCoord-G1` 使用锁定 `mjlab_research` 随附的 Unitree G1 29 自由度 MJCF 及相邻 STL。XML 路径为 `upstream/mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml`，SHA-256 为 `d6026290f4264198a0e8064f94bca7f20f7d3c72e9f6b48c019531360a9a8395`，完整 `xmls` Git tree 为 `697db1622216df4bc9ff494f611182462de6bf55`。固定依赖是资产来源，模型和 mesh 未单独替换。训练使用平面、5 ms 物理步和每 4 步更新位置指令，即 50 Hz。各关节和编译后 actuator ID、PD 参数、力矩上限、角度和动作尺度列于 `g1-actuators.csv`。模型按关节自然顺序接收动作，目标角度为 `default_joint_pos + scale × action − encoder_bias`，尺度按 `0.25 × effort_limit / stiffness`。 [G1 模型及网格](https://github.com/HybridRobotics/mjlab_research/tree/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/asset_zoo/robots/unitree_g1/xmls) · [资产与执行器](https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/asset_zoo/robots/unitree_g1/g1_constants.py#L20-L27) · [驱动参数](https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/asset_zoo/robots/unitree_g1/g1_constants.py#L91-L178) · [尺度与关节软限位](https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/asset_zoo/robots/unitree_g1/g1_constants.py#L253-L288) · [动作应用](https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/envs/mdp/actions/actions.py#L212-L224) · [步长](https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/tasks/tracking/tracking_env_cfg.py#L305-L315)

跟踪体顺序为 `pelvis`、`left_hip_roll_link`、`left_knee_link`、`left_ankle_roll_link`、`right_hip_roll_link`、`right_knee_link`、`right_ankle_roll_link`、`torso_link`、`left_shoulder_roll_link`、`left_elbow_link`、`left_wrist_yaw_link`、`right_shoulder_roll_link`、`right_elbow_link`、`right_wrist_yaw_link`。GenCoord 把 anchor 设为 pelvis，参考数据保存在未加并行环境偏移的世界系，物理位置转环境坐标时扣除环境原点。朝向目标根据实际 pelvis 朝向表示为相对旋转。 [跟踪体与足底 capsule](https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/tasks/tracking/config/g1/env_cfgs.py#L35-L67) · [GenCoord anchor](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/tasks/env_cfgs.py#L162-L185) · [世界系速度和位姿](https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/tasks/tracking/mdp/commands.py#L149-L160)

## 实机资产验收与参考姿态抽查

锁定任务配置的 MuJoCo CPU 模型实际编译为 `nq=36`、`nv=35`、`nu=29`、30 个关节、32 个 body（含 world）。动作目标顺序与 NPZ 的 29 关节顺序相同。官方 MotionLoader 一次加载完整 40 条并核对关节顺序、帧率及所有片段长度。441,140 帧的关节角均在编译模型的逐关节硬限位之内，最接近限位的样本仍留约 `4.0e-6 rad`。脚本从六类动作各选前 101 帧和均匀覆盖全片的 51 帧，去重后共 906 帧。每个姿态用官方参考 FK 和 MuJoCo `mj_fwdPosition` 双算 14 个跟踪体，位置和旋转的逐帧交叉检查通过。编译资产与参考姿态结果见脱敏的运行输出。 [资产检查摘录](archive/environment/asset-check-extract.log)

| 片段 | pelvis 高度范围（m） | 至少一只足最低点 ≤ 2 cm | 至少一只足有地面几何接触 | 最深穿透（mm） |
| --- | ---: | ---: | ---: | ---: |
| `run1_subject5` | 0.585–0.860 | 148/151 | 10/151 | 8.2 |
| `walk1_subject1` | 0.702–0.800 | 151/151 | 7/151 | 6.7 |
| `sprint1_subject2` | 0.637–0.788 | 146/151 | 119/151 | 7.5 |
| `dance1_subject2` | 0.583–0.810 | 151/151 | 125/151 | 19.4 |
| `jumps1_subject1` | 0.580–0.846 | 147/151 | 14/151 | 12.5 |
| `fallAndGetUp1_subject1` | 0.058–0.795 | 146/151 | 14/151 | 13.9 |

参考姿态分别表现出直立、低身、腾空和躺倒。足底经常在地面附近，抽样还观察到 6.7–19.4 mm 的足底穿透，以及部分近地姿态没有碰撞接触。测量将每帧参考 `qpos` 直接写到模型上，记录足底 capsule 相对平面的位置和该姿态的几何接触。
