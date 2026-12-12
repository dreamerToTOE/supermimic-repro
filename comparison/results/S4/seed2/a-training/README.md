# r1-s4-a-seed2 训练与本机验收

RTX 4090，训练 seed 2，256 个环境，40 条动作。Python 于 12-12 18:57:04 KST 启动，12-12 20:57:04 退出。入口至退出 7,200.131 秒，独立训练进程墙钟 7,203.00 秒。12-12 20:57:22 完成云端原生检查。最后一个合法存档为 `step-236928`，共 **60,653,568 真实步**，触发项为 `wall_interval + wall_limit`。

执行 `bash comparison/run_formal.sh A 2 240000 r1-s4-a-seed2`。启动器保留默认种子参数，后面的参数覆盖前值。生效配置及训练事件均为 seed 2，与同方法 S3 配置的实验差异只有训练种子和运行名。回执中的清单哈希对应本机原始接收字节，仓内清单只规范了末尾空行，已核对所有字段。原生文件逐个验 SHA-256，共 **71 项，1,207,327,979 B**，含 12 个存档的 60 项载荷。本机原件在 `evidence/r1-s4/seed2/remote-runs/r1-s4-a-seed2/`。

策略更新 7,404 轮，WM／Actor／Critic 各优化 0／118,464／118,464 次。想象控制步 0，WM 监督预测转移约定按优化次数 × 2,048 × 7 计，共 0。设备／进程峰值抽样 1,448／1,438 MiB。权重和 7,404 条训练指标记录通过有限值检查。

[运行参数](command-recorded.redacted.txt) · [生效配置](effective-config.redacted.json) · [训练证明](training-validation.json) · [更新指标](learner-metrics.csv) · [边界](checkpoint-boundaries.csv) · [权重校验和](checkpoint-sha256.txt) · [原始清单](native-inventory.json) · [验收回执](mirror-verified.json)

## 固定协议 CPU 评分

本组完成 4/12 个点，160 条独立记录，合计执行 210,295 步。各进程墙钟相加 2,912.59 秒，含并发重叠。[各点结果](../evidence/verified-scores/eval-checkpoints.csv) · [逐动作分数](../evidence/verified-scores/eval-per-clip.csv) · [主评输出哈希](../evidence/score-proofs.csv)

## 连接恢复

19:10:49 KST 起，本机读取计算实例清单时连接中断。19:12:32 已核对同一队列和同一 GPU 进程，A 持续采集至 7,430,144 步。19:12:55 seed 2 自动预取恢复，19:13:02 对上一个种子的清单复查也成功。其后对已全部接收的种子在本机查验三组镜像回执及清单哈希，确认齐备即跳过多余云端请求。该调整仅减少重复读取，训练、评分与误差测量协议不变。
