# S3 生效配置与命令

| 方法 | 生效配置 | 原执行参数 | 已验证终点 |
| --- | --- | --- | --- |
| A PPO-Sim | [JSON](a-training/effective-config.redacted.json) | [argv](a-training/command-recorded.redacted.txt) | `step-239616` |
| B PPO-WM-online | [JSON](b-training/effective-config.redacted.json) | [argv](b-training/command-recorded.redacted.txt) | `step-156201` |
| C SuperMimic-online | [JSON](c-training/effective-config.redacted.json) | [argv](c-training/command-recorded.redacted.txt) | `step-219287` |

三组原始配置均通过镜像清单的 SHA-256 核验，且各组运行目录配置与该组终点 checkpoint 配置逐字节相同。发布版每组移除 41 处 Python 对象表示中的进程地址，并用 `$R0_ROOT` 替换动作路径的原仓库前缀。所有 `runner_cfg` 值完整保留。原执行参数每组保留 26 个 argv 元素，包括两次相同的 `--env.seed 0` 和单个动作 glob。仓库路径前缀改为 `$R0_ROOT`，由 shell 表示的引号和行末格式也做了统一。原件与发布件各有独立的 SHA-256 及字节数。 [原件与发布件校验清单](source-and-evidence-sha256.csv)

从锁定复现仓根目录使用重跑命令。实际 GPU 队列按 A、B、C 串行，在每组之前检查可用磁盘、剩余时间及运行目录，每组完成后验证原 checkpoint 清单。训练入口使用 GPU 锁，设置 1,200 秒存盘节拍和 7,200 秒预算，以及从第 1,000 次迭代起每 400 次采样一个稳态窗口。公共 CLI 上限是 240,000，入口对 B/C 传入 240,001 以对齐计划的采集预算。实测终点以相应 checkpoint 边界为准。认证或重评分使用保留的原始配置和完整原运行目录，重跑会自行生成实际路径下的生效配置。 [重跑与评分命令](commands.txt)

C 在第 40 次迭代的首次 WM 与 Actor BPTT 更新分别占用主机墙钟 3.955 秒和 291.094 秒，日志窗口涵盖首次执行及触发的编译和预热，编译单项耗时未知。A 和 B 已先在同一缓存目录运行。第 160 次迭代中两类图完成捕获和首次重放，随后两个各 102,400 真实控制步的稳态窗口均记录两类图各重放 10 次。总进程墙钟为 2 小时 6 秒。 [C 组阶段事件摘录](c-training/c-startup-timing.json)
