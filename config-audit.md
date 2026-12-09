# R0 论文与固定提交配置核对

训练任务为 `SuperMimic-GenCoord-G1`。固定 SuperMimic `5fb92297ab4fe3d86629d9f0c635334791bb0d5f` 和 mjlab research `379c55e88b1dec73f93943e524a879b2ebbf45c5`。`uv` 对 mjlab 使用同级 `../mjlab_research` 的 editable 安装，依赖提交由复现仓库单独固定。表中的 R0 训练列给出获准的生效设置，实际启动的档位、每次运行的配置及证据见 [R0 报告](R0-report.md)。配置加载链为 `train.py` → task registry → `gencoord_env_cfg` → `unitree_g1_flat_tracking_env_cfg` → `make_tracking_env_cfg`，再由训练入口设定数据、并行数和 reset 模式。 [任务注册 L7–16][task] · [训练 L23–39、L51–94][train] · [env 覆写 L162–200][env] · [G1 L15–57][g1env] · [依赖 L9–20][pyproject]

## Fig. 4 参照及证据边界

- Fig. 4(a) 的 40 条、2.45 小时是 **LAFAN1 动作库规模**。论文所述单张 NVIDIA H100 SXM5 80 GB、4,096 并行环境的 SuperMimic 约 1.2 小时达到独立评估回报 **0.82**，每个曲线点是各 checkpoint 对全部 40 条的评分。Fig. 4(a) 没有给出达到 0.82 的精确迭代或真实交互步数，也没有公开该 run 的种子、40 条逐文件哈希或配置。 [正文 §4.1][paper6] · [Fig. 4 图注][paper7]
- Fig. 4(b,c) 聚合训练回合的 return，训练回合初态由回报采样决定并随训练变化。Fig. 4(a) 的每回合口径是完整参考回合的未折扣累计回报除以最大累计回报，提前终止的缺失步数不会缩短分母。Appendix F 的首帧、固定脚摩擦 1.0、无域随机化或观测噪声、确定性物理是 BONES-SEED 的明文协议。论文证实 Fig. 4 受控对照各方法用相同评估协议，未逐项给出 LAFAN1 的对应参数。R0 独立评估采用本地冻结协议并单列结果。 [正文 §4][paper6] · [Fig. 4][paper7] · [Appendix F][paper17]
- Table A.5 的 320,000 iterations、250,000 iterations 余弦降到 0.03×，以及单卡 `2e-4` 和双卡 `2√2×10⁻⁴` 学习率，按 §D.2 与 Table A.8 中 129,514 条过滤后 BONES-SEED 的单/双卡运行一起引用。缺少该预算与 Fig. 4(a) 的对应记录。 [Appendix D][paper15] · [Table A.5][paper16] · [Table A.8][paper18]

## 逐项配置核对

| 项目 | 论文证据 | 固定提交实际默认值 | R0 生效值 | 对可比性的影响 |
| --- | --- | --- | --- | --- |
| 机器人、模型、坐标 | Unitree G1、29 关节，论文 Appendix A 使用 pelvis 根。 [正文 §4][paper6] · [Appendix A][paper13] | 固定 mjlab 的 `asset_zoo/robots/unitree_g1/xmls/g1.xml` 和同目录网格。平地、`FULL_COLLISION`，足底 `condim=3`，其余碰撞 `condim=1`。14 跟踪刚体，G1 基类本是 `torso_link`，SuperMimic GenCoord 明确覆写为 `pelvis`，MuJoCo 四元数 `wxyz`。全状态去掉环境平移，根线/角速度从世界系转换到根体坐标以构造 `rep_state`。 [G1 资产 L20–27、L217–226、L253–277][g1asset] · [XML][xml] · [跟踪刚体 L39–57][g1env] · [GenCoord L26–44、L162–182][envstate] · [表示转换 L67–115][gencoord] | 使用同一资产与映射。关节、actuator 和动作数据清单见 R0 资产证据。 | G1 自由度和论文根选择一致。论文未给 Fig. 4 的模型资产哈希和逐刚体清单。 |
| PD、动作和关节限位 | 低增益 PD，`q_sp = αa + q₀`，逐关节设置未公开。 [Appendix A][paper13] | 每关节映射 `α = 0.25 × effort_limit / kp`，`q₀ = KNEES_BENT_KEYFRAME`。内建位置 actuator，`kp = armature × (2π×10)²`，`kd = 2×2×armature×2π×10`。电机名义扭矩上限 25/88/139/5 N·m，腰 pitch/roll 和踝组各用双 5020 配置。软关节范围系数 0.9。Actor 输出线性动作，默认 wrapper 与动作项没有额外动作 clip，物理指令应用时减 encoder bias。 [电机、PD 和映射 L91–178][g1motors] · [默认姿态 L198–210][g1pose] · [动作缩放 L253–288][g1scale] · [动作应用 L212–224][g1action] · [动作项 clip L19–32][actionclip] · [wrapper L12–24、L81–86][wrapperclip] | 原样。 | 同类动作接口，实际增益、约束和偏置决定轨迹，逐参数对应 Fig. 4 无法确认。 |
| 仿真与控制时钟 | MuJoCo Warp，50 Hz，4 × 5 ms。 [正文 §4][paper6] · [§4.2][paper8] | `dt_physics=0.005 s`，`decimation=4`，控制步 `0.020 s`，10 solver iterations，20 line-search iterations，`nconmax=35`、`njmax=250`。训练回合最长 10 s（500 控制步）。 [跟踪仿真 L288–315][simcfg] · [时钟 L264–286][mgrclock] | 原样。 | 1 个 runner iteration 对每环境采样 1 个真实控制步，吞吐按控制步而非仿真子步。默认回合长度不能用于独立的长 clip 计分。 |
| Actor 观测、历史、噪声 | Appendix A / Table A.1 以 10 帧 proprio 历史（每帧 93 维）为输入，含前一动作。关节角、速度、IMU 角速度、重力分别加 ±0.01、±0.5、±0.2、±0.05 均匀噪声。 [Appendix A][paper13] | `actor_obs=rep_state`、`history_length=1`。68 维 `[z, g_b, v_b, ω_b, q, q̇]`，不读上一步动作或合成传感器。mjlab 实际有同源 93 维 proprio group，但默认 Actor 读 `rep_state`，因此真实采集和想象都没有 proprio 噪声。`proprio` 为可选模式。 [Runner L50–69][rdefaults] · [采集输入 L473–493][runnerobs] · [观测组 L125–142][sensorobs] · [表示 L341–378、L453–473][sensorpath] · [想象输入 L114–130][wmobs] | 原样 `rep_state`/1。 | 观察空间、维度、可用状态、噪声和 history 均影响可学习性与 checkpoint 兼容。部署用的 proprio 输入和 ONNX 导出条件不同。 |
| Motion 目标窗口 | Appendix A/B 的 `K=10` 未来参考。 [Appendix A][paper13] · [Table A.4][paper15] | 每次从 `t` 起按 5 控制步一个目标，`t…t+45` 共 10 帧，0.9 s 展望，同 clip 末帧钳位。每帧关节位置、速度及 pelvis 相对姿态 rot6d。Actor 640 维，WM/Critic 的完整目标 670 维，多出每帧相对平移。 [目标常量 L95–111][goalconst] · [末帧/姿态 L157–234][goalwindow] · [任务目标 L80–96][goaltask] | 原样。 | 窗口帧数吻合，Fig. 4 的窗口间隔、目标维度和边界实现缺作者记录。 |
| 真实/想象奖励 | Table A.2，刚体位置、姿态、线/角速度各 1.0，根位置、姿态各 0.5，平滑 −0.1，软关节限制 −2，移除自碰撞惩罚。 [Appendix A][paper13] · [Table A.2][paper14] | 同权重，六项 `std` 依上述顺序分别为 `0.3, 0.4, 1.0, 3.14, 0.3, 0.4`，单控制步 `dt` 缩放，理论上限 `0.10`。刚体位置/姿态按当前根水平位置和航向重锚，线/角速度按航向旋转。物理刚体位置/姿态的重锚在命令推进时缓存，想象在动力学更新后重算。固定 SuperMimic 最后提交把目标两类速度重锚加入想象奖励，物理使用依赖中的 `to_robot_heading`。软关节越界按逐关节绝对超限线性累加，保留物理自碰撞。 [奖励配置 L209–250][rewcfg] · [GenCoord 覆写 L187–198][envov] · [物理实现 L26–113][mjreward] · [身体重锚与缓存 L550–596][retargetphysics] · [物理软限位 L81–96][jointpenalty] · [速度变更][velcommit] · [想象 L17–86][smreward] · [奖励缩放 L122–143][rewscale] | 原样。 | 名义权重和核宽一致。重锚细节可能改变每步误差、回报与策略优化方向，权重一致不足以建立 Fig. 4 精确可比。 |
| 物理终止 / 想象生存 | pelvis `abs(Δz)>0.25 m` 或 body-frame `abs(Δg_z)>0.8`，无末端失败项。§3 描述可微软终止和存活乘积。 [Appendix A][paper13] · [§3.2–3.3][paper5] | 真实额外有 clip 结束与时间上限两种 timeout，取消末端高度项。想象 soft done `sigmoid((max(height/0.25, tilt/0.8)-1)/0.05)`，Actor 默认启用存活掩码。物理与想象均在动作步后按动作前参考帧计分，随后推进命令。物理的派生量此时可能滞后一个 5 ms 子步，见依赖注释。 [配置 L257–282][termcfg] · [阈值 L27–54、L89–92][mjterm] · [想象 L84–104、L132–160][wmframes] · [物理 L438–489][mjframes] | 训练原样，独立评估 explicit clip 完整回合并记录失败与正常结束。 | 真实失败阈值相符。时间上限、最后帧计分及派生量时序会影响长动作评分。 |
| 域随机化与 sim context | Table A.3 的 `μ∈[0.3,1.2]`、关节偏置 ±0.01 rad、躯干 COM ±(0.025,0.05,0.05) m，移除外推冲量。 [Appendix A][paper13] · [Table A.3][paper14] | 三项都是 `startup`，每环境在启动时抽样，再跨回合保留。左右脚 14 个碰撞几何共享摩擦，COM 施加在 `torso_link`，SimContext 为 1+3+29=33 维，按 range 中心和半宽归一化。启动随机化保留，剔除 `push_robot`。 [mjlab 事件 L165–203][eventcfg] · [G1 作用实体 L59–62][g1dr] · [GenCoord L187–191][envov] · [上下文 L58–99、L102–153、L156–191][context] | 训练原样。独立评估固定名义 COM、零 encoder bias、足摩擦 1.0，记录本地协议。 | 与论文列出的范围一致。启动时抽样与每个回合重抽会产生不同的数据分布，Fig. 4 实际重抽频率无对应记录。 |
| 训练 reset 抽样 | §D.1 以 1 s 分箱，50% uniform、40% `softmax(-25 G/Gmax)`、10% 历史保留。 [Appendix D][paper15] | `return` → `external`。在拼接时间线上大约 0.2 s 分箱（`floor(n_frames/10)+1`），每 20 控制步更新，γ 0.99、memory 256，混合 50/40/10。10% 历史项使用 focus 概率平方的累计。初始 uniform。箱内随机帧且将抽到的 clip 最后一帧退一帧，依赖 reset 后更新命令。重置在参考 root 位置和姿态、线/角速度、关节角上按配置叠加独立均匀扰动，关节角最后钳在软限位。 [入口 L81–85][train] · [mjlab 分箱 L197–224、L417–428、L446–527][resetdep] · [扰动范围 L30–37、L139–154][resetcfg] · [ReturnSampler L17–34、L123–153][returnsampler] | 原样。 | 采样概率、分箱粒度和并行轨迹数影响 replay 数据及训练回报。评估逐条首帧协议单列。 |
| 采集动作噪声 | Algorithm A.1 和 Table A.5 写采集叠加 N(0,0.1²)，正文称探索噪声可选。 [§3.1][paper4] · [Appendix D][paper15] · [Table A.5][paper16] | 固定版本直接使用当前 Actor，储存实际动作，无采集动作噪声。 [采集 L519–547][collect] · [移除噪声提交][noisecommit] | 无采集动作噪声。 | 控制与 replay 的动作分布可能变化。该变更在公开历史中可追溯，Fig. 4 实际采用哪一版未知。 |
| Replay Buffer | 固定大小覆盖最旧数据，Table A.5 每环境 1,000 steps。 [Fig. 2][paper4] · [Table A.5][paper16] | 每环境 1,000 控制步的设备内 TensorDict 环形缓存。记录完整状态、动作、前一动作、动作前目标时刻、终止/截断、sim context。默认不存传感器历史，目标按帧重建。WM 从有合法窗的环境均匀抽样，再从各自合法窗均匀抽样，不跨 episode 边界。Actor start 从 replay 抽当前状态，历史长度 1。 [schema L314–371][replayschema] · [分配/覆盖 L16–52 与抽样 L96–121][buffer] · [Actor start L186–194][wmstart] | 原样，`1000×num_envs` 总容量。 | 档位下降缩小池中独立 rollout 数和总容量，learner batch 固定。按各字段的元素大小计算，replay 主存储 658 B/transition，即 64 环境约 40.2 MiB，4,096 环境约 2.51 GiB，另有索引、抽样及 allocator 等实际开销。不能用相同外层迭代数比较不同档位的真实预算。 |
| WM 监督时域、损失与 batch | §3.2 的 `k=8`，Eq. 1 对每个未来步监督，解析 head 可省略各自损失。Table A.5 每次 `10×2048` 个窗口。 [§3.2][paper5] · [Table A.5][paper16] | `horizon=8` 是八个 replay 帧，`actions.shape[1]-1` 实际评分 **7** 个预测转移。单次 10 个 minibatch，每个 2048 窗。GenCoord 权重 `(1/nominal_error²)`，根位置 0.01 m、根姿态 0.02 rad、关节位置 0.1 rad、关节速度 3.14 rad/s，逐 channel 加权均值。奖励、终止和观测按解析构造。WM 单 minibatch 做一次更新，范数裁剪 1.0。 [WM cfg L24–43][wmcfg] · [WM update、时域、损失 L103–191][wmloss] · [状态块 L553–562][wmlossstate] | 原样。 | config horizon 与论文名义一致，监督预测转移深度有计数差异。论文 Fig. 3(c) 在线 8-step 预测误差是另一个统计量，不能用 R0 WM loss 代入。 |
| Actor/critic 想象时域和更新 | §3.3 / Eq. 2–3，`H=32`，γ .99、λ .95、4096 条想象；critic 5 epoch × 4 minibatch。 [§3.3][paper5] · [Table A.5][paper16] | 1 个 batch，4096 条从 replay 开始、每条 32 控制步。WM 冻结权重但保留动作梯度路径。Actor 步使用返传与 bootstrap，梯度先全局 1.0 后按元素裁剪 0.1；Critic 拟合按最大回报上限钳位的固定 GAE 目标，单次 permutation 复用五个 epoch，每 epoch 四批，梯度范数 1.0。Actor/critic 各执行 1/20 次 minibatch 更新。 [策略 cfg L21–36][policycfg] · [Actor L83–126][policyact] · [Critic L149–202][critic] | 原样。 | 保留公开实现的核心 BPTT 计算负载。H 与 WM 监督时域不同。论文描述 shuffled minibatches，未说明是否每 epoch 重新洗牌。 |
| 网络与输出 | Table A.4，动力学 2048×3，motion encoder 和共享 decoder `(2048,1024,512,256)`，tanh latent 32，critic `(256,128)`。 [Table A.4][paper15] | 对应层宽，hidden block `Linear + LayerNorm + GELU`。`gencoord` full/rep/pred = `71/68/35`；动力学输入为表示、变换后的动作、sim context，输出根 lin/ang 和关节速度增量，半隐式解析积分与 FK。Actor 两 encoder 均构造，默认 motion:velocity = 1:0，velocity 无采样，latent BC 虽配置 0.1 但无非 anchor 槽可更新。Critic 读 68+670+33=771 维得标量。 [Runner L50–79、L174–193、L426–446][rdefaults] · [MLP/WM L31–98 与 Actor L123–216][models] · [GenCoord L453–575][repmodel] · [Critic 输入 L125–130][wmobs] | 原样。 | 宽度相符，actor 输入和 WM 输出参数化应按锁定代码解读。 |
| 优化器、学习率与精度 | Table A.5 Adam，单 GPU 基准 `2e-4`，Actor β `(0.9,.95)`，余弦调度见下。§4.2 的前向对照描述 TF32。 [Table A.5][paper16] · [§4.2][paper8] | 中间 Linear 的矩阵权重用 Muon（`match_rms_adamw`），其它参数用 fused capturable Adam，WM/critic β `(0.9,.999)`，Actor Adam `(0.9,.95)`，各 `2e-4`，无公开 Runner LR schedule。CUDA `torch.compile`。CUDA 动力学和想象 Actor 前向 BF16 autocast 后回到 FP32，真环境 Actor 收集调用常规 forward，训练入口允许 TF32；WM/策略更新各先 eager 三次再 capture/replay，图重放后同步。 [优化器及 CUDA Graph L13–57、L86–136][optimizer] · [BF16 提交][bfcommit] · [动力学 L86–98][models] · [Torch 后端 L5–35][torchbackends] · [想象 Actor L99–120][policyact] · [Runner L450–471、L583–627][rloop] | 原样。是否完成编译及 CUDA Graph replay 以运行证据为准。 | 优化器、LR 曲线和精度是训练行为与吞吐差异，不能直接把本机耗时按 H100 比例换算。 |
| 更新节拍 | Algorithm A.1 每个算法迭代含采集/WM/策略，Table A.5 列 UTD 0.4、每次 WM 配一对策略更新。 [Appendix D][paper15] · [Table A.5][paper16] | `replay_ratio=16`，外层一次真实仿真步，预算率 `N_env×16/(10×2048×8) = N_env/10240` 对每 runner iteration。`Ratio` 整数化，第一次请求在 step 0，缓存不足 8 个时刻则跳过。64 env 约每 160 环一对，4,096 env 每环平均 0.4 对。每对仍是 10 个 WM、1 个 Actor、20 个 Critic minibatch。 [Ratio L205–221][ratio] · [Runner L583–627][rloop] | 原样按实际交互步和更新计数回报。 | 4,096 时数值 0.4 相合，公开代码的配对更新/外层步与论文 UTD 的分母缺少可追溯对应。低档位应比较相同真实步数，单独记录首次不足和整数边界。 |
| 预算、种子、日志、保存 | Fig. 4(a) 的 1.2 h 数据点和 BONES-SEED 的 320,000 iterations 分别见上。论文多种子观察稳定，曲线没有报告种子变异。 [§4][paper6] · [Fig. 4][paper7] · [Table A.5][paper16] | 入口默认 4,096 并行、环境 `seed=None`（构造时不显式设种），Runner 上限 `1_000_000`，记录每 10 外步，保存每 1000 步（含第 0 步）并覆盖固定文件名，无额外结束保存。训练配置进 W&B，logger 的 `Train/mean_reward` 是近期累计块的原始总奖励均值。它在硬终止或 logger 达到 500 步时结算，可能越过仅报告为 timeout 的 clip 结束。 [训练 L23–39][train] · [env seed][seed] · [Runner L50–86、L395–424][rdefaults] · [训练 L600–680][save] · [logger L25–66、L146–180][logger] | R0 固定 seed 0。64 env 单条冒烟，默认全链路容量档位随前一档通过后推进。运行上限、日志/保存间隔、数据路径及档位见运行配置。W&B 离线。 | R0 短测验收更新与保存；迭代上限、采样规模和评估数量不同，短测回报无论文性能含义。 |
| 数据和 checkpoint 评估 | Fig. 4(a) 40 条 LAFAN1，每 checkpoint 评遍 40，Appendix F 的细节只给 BONES-SEED。 [§4.1][paper6] · [Fig. 4][paper7] · [Appendix F][paper17] | 训练默认请求 W&B 单条 `lafan_run1_subject5:latest`。`play.py` 为有界面查看器，可给本地 motion，依赖 W&B run 的 runner config 及 model artifact；`benchmark.py` 依赖相同 run 和关联 motion，才测物理与 WM 前向吞吐，没有本地 checkpoint CLI 或逐条归一化评估。 [训练 L28–31、L61–74][train] · [默认 registry 解析 L14–34][trainutils] · [回放 L34–99][play] · [微基准 L27–85、L148–185][bench] | 公共固定 revision 的 G1 retarget 单条及完整 40 条，逐条 hash 见数据清单。独立脚本以锁定物理和 Actor 计算本地评估，固定输入数据、临界条件和完整分母，另存逐条结果。 | 对动作数量与时间的核对可重做。作者文件级身份、checkpoint 对应数据和 LAFAN1 完整协议仍缺口。 |

**判定**　锁定版本可用于公开工程流程复现。Fig. 4(a) 的 0.82 是后续对照目标，需保留输入、噪声、优化器、数据及评估细则的差异。论文比较的 run 配方和历史快照仍需作者证据。

## 作者配置与权重溯源

- `origin/main` 的公开 Git 历史可定位 `proprio` 开关和历史支持、CUDA Graph、Muon、取消采集噪声、BF16 和最后的速度重锚变更。锁定 README 的训练、回放命令只给任务与 `<RUN_PATH>` 占位。`git log --all` 和 GitHub Releases / Tags 公开 API 未返回与 Fig. 4 对应的 run/配置。历史 `deab63f` 的 demo 模式调用 mjlab 的 `ensure_default_checkpoint()`，这个入口早于论文，未提供 Fig. 4 SuperMimic lineage。 [README L24–43][readme] · [proprio 历史提交][histcommit] · [CUDA Graph 提交][graphcommit] · [Muon 提交][muoncommit] · [采集噪声提交][noisecommit] · [BF16 提交][bfcommit] · [速度提交][velcommit] · [旧 mjlab demo 提交][olddemo] · [Releases API][releases] · [Tags API][tags]
- 训练入口默认的 registry alias 是 `supermimic/wandb-registry-motions/lafan_run1_subject5:latest`。匿名 GraphQL 对 `organization(name: "supermimic")` 的请求返回 HTTP 403，响应及 HTTP headers 保存在 `evidence/sources/wandb-registry-anonymous.*`。Issue #28 有外部帐号组织解析失败记录，回复给出 G1 `run1_subject5.csv` 的 30→50 Hz 本地转换替代。未取得可固定的作者 artifact 版本或 digest。Issue #29 提议评估脚本并提及独立复现权重，公开讨论中无作者 run 或作者附件。 [训练默认 L28–31][train] · [默认 alias L23–31][trainutils] · [Issue #28][motionissue] · [转换回复][motioncomment] · [Issue #29][evalissue]
- 作者项目页公开浏览器演示，HTTP 可取得 `demo/weights.bin`，文件 33,014,908 bytes，SHA-256 `f1d923a3084955869c75f5bc06fc25e64d854dbeecd33d139b689eb62f73d87f`，ETag `"6b10c3ae-1f7c47c"`，Last-Modified `2026-12-03 01:19:42 UTC`。worker 把它作为 `loading world model` 的输入传给 WASM 运行时，`constants.json` 列出 36 条 demo motion 和 0.02 s 控制周期。作者未标注训练 run、代码提交、序列化模型架构或绑定数据版本；这个包无法作为当前官方 CLI 要求的 `actor.pt`/`world_model.pt` 使用。文件与 HTTP headers 留在 `evidence/sources/`。 [项目页][project] · [浏览器演示][demo] · [演示 worker][demoworker] · [演示元数据][demometa] · [官方回放依赖 L54–99][play]
- **S3 N/A（公开训练 checkpoint）**。未发现有作者 provenance、可用官方入口加载的 `.pt` 或 W&B run。以本地短训 checkpoint 验证本项目的复现链路。第三方权重明确是独立训练，适用其配套代码及数据。 [第三方 HF 模型卡][thirdparty] · [公开评估入口 Issue #29][evalissue]

## 入口与保存的运行核对点

- `play.py` 必填 `--wandb-path`，从 run rebuild runner config，允许 `--motion-file`，否则取 `motions` artifact，权重需要 `world_model.pt` 与 `actor.pt`。`benchmark.py` 同样必填 run，通过 run 的首个 `motions` artifact 建物理环境，无 `--motion-file` 参数。默认 500 步，含模拟器 + Actor 和独立 WM 前向，不运行 learner。二者取模型 artifact 的 `latest` alias，作者确切 artifact 无法访问时仅核对 CLI 及源码先决条件。 [play L34–99][play] · [benchmark L27–85、L148–185][bench] · [artifact L49–57][artifacts]
- 单次 checkpoint 写出 `world_model.pt`（dynamics、sim context）、`actor.pt`、有值函数时的 `critic.pt`。模型状态字典含归一化 buffers，runner config 写在 W&B config。`--runner.wandb-run-path` warm-start 只加载 `world_model.pt`，没有现成完整恢复路径。保存中无 optimizer、replay、RNG、回报采样器或下一步索引。默认 `rep_state` 不走小数据的 proprio ONNX 出口。 [bundle L89–109、L196–202][bundle] · [配置 L395–407][logcfg] · [保存 L650–680][save]
- 两个 CUDA 更新图各有三次 eager warmup，第 4 次成功调用进行 capture 后 replay。`Ratio` 已发出的请求次数、成功进入 learner 的成对次数，以及每次实际 WM/Actor/Critic minibatch 次数分别记录。训练日志区分 W&B log row 与 runner step，`Policy/reward` 来自想象轨迹并按时域和 dt 缩放，`Train/mean_reward` 是真实训练环境的近期回合累计原始奖励。 [捕获 L96–136][optimizer] · [调度及记录 L583–648][rloop] · [policy L90–97][policyact] · [logger L25–66、L146–180][logger]

本地论文 PDF SHA-256 `a9786a045ba2d0b102f68b7d8095666ce96e2daaf84aa81206fbf92afa82f0d0`。`evidence/sources/` 保存 PDF、检索响应及浏览器模型包校验材料。Graphify AST 核对训练源码 31 文件，666 节点、1,335 边，使用零语义模型 token，配置解释回查下面的固定版本原始代码。

[paper4]: https://arxiv.org/pdf/2610.28480v3#page=4
[paper5]: https://arxiv.org/pdf/2610.28480v3#page=5
[paper6]: https://arxiv.org/pdf/2610.28480v3#page=6
[paper7]: https://arxiv.org/pdf/2610.28480v3#page=7
[paper8]: https://arxiv.org/pdf/2610.28480v3#page=8
[paper13]: https://arxiv.org/pdf/2610.28480v3#page=13
[paper14]: https://arxiv.org/pdf/2610.28480v3#page=14
[paper15]: https://arxiv.org/pdf/2610.28480v3#page=15
[paper16]: https://arxiv.org/pdf/2610.28480v3#page=16
[paper17]: https://arxiv.org/pdf/2610.28480v3#page=17
[paper18]: https://arxiv.org/pdf/2610.28480v3#page=18
[task]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/tasks/__init__.py#L7-L16
[train]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/scripts/train.py#L23-L94
[env]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/tasks/env_cfgs.py#L162-L200
[g1env]: https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/tasks/tracking/config/g1/env_cfgs.py#L15-L62
[pyproject]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/pyproject.toml#L9-L20
[g1asset]: https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/asset_zoo/robots/unitree_g1/g1_constants.py#L20-L27
[xml]: https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml#L1-L15
[envstate]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/tasks/env_cfgs.py#L26-L44
[gencoord]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/utils/gencoord_helpers.py#L67-L115
[g1motors]: https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/asset_zoo/robots/unitree_g1/g1_constants.py#L91-L178
[g1pose]: https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/asset_zoo/robots/unitree_g1/g1_constants.py#L198-L226
[g1scale]: https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/asset_zoo/robots/unitree_g1/g1_constants.py#L253-L288
[g1action]: https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/envs/mdp/actions/actions.py#L212-L224
[simcfg]: https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/tasks/tracking/tracking_env_cfg.py#L288-L315
[mgrclock]: https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/envs/manager_based_rl_env.py#L264-L286
[rdefaults]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/runners/supermimic_runner.py#L50-L86
[runnerobs]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/runners/supermimic_runner.py#L473-L493
[sensorobs]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/tasks/env_cfgs.py#L125-L142
[sensorpath]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/representations.py#L341-L378
[wmobs]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/envs/world_model_env.py#L114-L130
[goalconst]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/representations.py#L95-L120
[goalwindow]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/representations.py#L157-L234
[goaltask]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/tasks/task_spec.py#L80-L96
[rewcfg]: https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/tasks/tracking/tracking_env_cfg.py#L209-L250
[envov]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/tasks/env_cfgs.py#L187-L198
[mjreward]: https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/tasks/tracking/mdp/rewards.py#L26-L113
[smreward]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/utils/tracking_reward.py#L17-L86
[rewscale]: https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/managers/reward_manager.py#L122-L143
[termcfg]: https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/tasks/tracking/tracking_env_cfg.py#L257-L282
[mjterm]: https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/tasks/tracking/mdp/terminations.py#L27-L92
[wmframes]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/envs/world_model_env.py#L84-L160
[mjframes]: https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/envs/manager_based_rl_env.py#L438-L489
[eventcfg]: https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/tasks/tracking/tracking_env_cfg.py#L165-L203
[g1dr]: https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/tasks/tracking/config/g1/env_cfgs.py#L59-L62
[context]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/sim_context.py#L58-L191
[resetdep]: https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/tasks/tracking/mdp/commands.py#L197-L527
[resetcfg]: https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/tasks/tracking/tracking_env_cfg.py#L30-L154
[returnsampler]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/runners/reset_sampling.py#L17-L153
[collect]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/runners/supermimic_runner.py#L519-L547
[replayschema]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/runners/supermimic_runner.py#L314-L371
[buffer]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/replay_buffer.py#L16-L121
[wmstart]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/envs/world_model_env.py#L186-L194
[wmcfg]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/learners/wm_learner.py#L24-L43
[wmloss]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/learners/wm_learner.py#L103-L191
[wmlossstate]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/representations.py#L553-L562
[policycfg]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/learners/policy_learner.py#L21-L36
[policyact]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/learners/policy_learner.py#L83-L126
[critic]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/learners/policy_learner.py#L149-L202
[models]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/models.py#L31-L216
[repmodel]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/representations.py#L453-L575
[optimizer]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/learners/learner_utils.py#L13-L136
[rloop]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/runners/supermimic_runner.py#L583-L648
[ratio]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/runners/supermimic_runner.py#L205-L221
[seed]: https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/envs/manager_based_rl_env.py#L94-L96
[save]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/runners/supermimic_runner.py#L600-L680
[logger]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/utils/logger.py#L25-L180
[trainutils]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/scripts/train_utils.py#L14-L34
[play]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/scripts/play.py#L34-L99
[bench]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/scripts/benchmark.py#L27-L185
[readme]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/README.md#L24-L43
[artifacts]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/utils/wandb_artifacts.py#L49-L57
[bundle]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/runners/supermimic_runner.py#L89-L202
[logcfg]: https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/runners/supermimic_runner.py#L395-L407
[project]: https://supermimic.github.io/
[demo]: https://supermimic.github.io/demo/
[demoworker]: https://supermimic.github.io/demo/worker.mjs
[demometa]: https://supermimic.github.io/demo/constants.json
[thirdparty]: https://huggingface.co/pantelismanouselis/g1-supermimic-lafan1
[releases]: https://api.github.com/repos/HybridRobotics/supermimic/releases
[tags]: https://api.github.com/repos/HybridRobotics/supermimic/tags
[motionissue]: https://github.com/HybridRobotics/supermimic/issues/28
[evalissue]: https://github.com/HybridRobotics/supermimic/issues/29
[motioncomment]: https://github.com/HybridRobotics/supermimic/issues/28#issuecomment-7135455938
[histcommit]: https://github.com/HybridRobotics/supermimic/commit/2b12fd2d22999b384f08823e315a99b27e957c95
[graphcommit]: https://github.com/HybridRobotics/supermimic/commit/d49ef2d842c4a62a02d125adae18643245a57405
[muoncommit]: https://github.com/HybridRobotics/supermimic/commit/0e5ff6bb00166fdbdb308ce23583f55948504fac
[noisecommit]: https://github.com/HybridRobotics/supermimic/commit/7e94b073940b7a19b9a82ff01e191cfb35c4ba91
[bfcommit]: https://github.com/HybridRobotics/supermimic/commit/d88804a872c94ac50031f98de4434d1684ec0ae4
[velcommit]: https://github.com/HybridRobotics/supermimic/commit/5fb92297ab4fe3d86629d9f0c635334791bb0d5f
[olddemo]: https://github.com/HybridRobotics/supermimic/commit/deab63f0327726024ce75cae7741c1b4f149eed9
[actionclip]: https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/managers/action_manager.py#L19-L32
[wrapperclip]: https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/rl/vecenv_wrapper.py#L12-L24
[retargetphysics]: https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/tasks/tracking/mdp/commands.py#L550-L596
[jointpenalty]: https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/envs/mdp/rewards.py#L81-L96
[torchbackends]: https://github.com/HybridRobotics/mjlab_research/blob/379c55e88b1dec73f93943e524a879b2ebbf45c5/src/mjlab/utils/torch.py#L5-L35
