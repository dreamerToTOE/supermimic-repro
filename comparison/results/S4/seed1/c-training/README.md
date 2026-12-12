# r1-s4-c-seed1 训练与本机验收

RTX 4090，训练 seed 1，256 个环境，40 条动作。Python 于 12-12 16:45:39 KST 启动，12-12 18:45:39 退出。入口至退出 7,200.108 秒，独立训练进程墙钟 7,204.00 秒。12-12 18:45:55 完成云端原生检查。最后一个合法存档为 `step-228913`，共 **58,601,728 真实步**，触发项为 `wall_interval + wall_limit`。

执行 `bash comparison/run_formal.sh C 1 240000 r1-s4-c-seed1`。启动器保留默认种子参数，后面的参数覆盖前值。生效配置及训练事件均为 seed 1，与同方法 S3 配置的实验差异只有训练种子和运行名。回执中的清单哈希对应本机原始接收字节，仓内清单只规范了末尾空行，已核对所有字段。原生文件逐个验 SHA-256，共 **71 项，1,051,544,068 B**，含 12 个存档的 60 项载荷。本机原件在 `evidence/r1-s4/seed1/remote-runs/r1-s4-c-seed1/`。

策略更新 5,722 轮，WM／Actor／Critic 各优化 57,220／5,722／114,440 次。想象控制步 749,993,984，WM 监督预测转移约定按优化次数 × 2,048 × 7 计，共 820,305,920。设备／进程峰值抽样 10,466／10,456 MiB。权重和 11,444 条训练指标记录通过有限值检查。

[运行参数](command-recorded.redacted.txt) · [生效配置](effective-config.redacted.json) · [训练证明](training-validation.json) · [更新指标](learner-metrics.csv) · [边界](checkpoint-boundaries.csv) · [权重校验和](checkpoint-sha256.txt) · [原始清单](native-inventory.json) · [验收回执](mirror-verified.json)

## 固定协议 CPU 评分

本组完成 4/12 个点，160 条独立记录，合计执行 1,069,659 步。各进程墙钟相加 15,492.99 秒，含并发重叠。[各点结果](../evidence/verified-scores/eval-checkpoints.csv) · [逐动作分数](../evidence/verified-scores/eval-per-clip.csv) · [主评输出哈希](../evidence/score-proofs.csv)

## 训练与接收

两类图各重放 5,719 次（含首放）。独立的采集、世界模型和策略学习阶段宿主计时合计分别为 5,431.10、657.78 和 958.29 秒。20 分钟点采集 8,916,992 步，独立回报 0.465673、完成 24 条，10,240,256 步点为 0.423787、完成 23 条。保留两个真实坐标。

18:45:55 KST 原生三组队列退出 0。只读网关出现菜单或开始标记超时，重新读取同一份清单，核对完成标记和末点后续传。18:56:30 本机镜像接收完成，随后复算全部文件。未重启训练。额外日志和重复模型另行验证，见[补充存档](../../backup/README.md)。
