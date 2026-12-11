# R1 G0，RTX 4090 预检

状态 **PASS**，2026-12-11 23:11:00 KST 验收。2026-12-11 22:33:50 KST 在已租用实例的授权 SSH 会话验收硬件。只看到一张 RTX 4090 24 GB，compute capability 8.9，功耗上限 450 W，驱动 580.105.08。样本时 GPU 利用率 0%、空闲 24,080 MiB、可见计算进程 0 个。NVIDIA 驱动报 CUDA 13.0，锁定 Torch 为 2.15.0+cu132，CUDA runtime 13.2，Warp 1.19.0。容器内 Intel Xeon Platinum 8352V 有 16 个可用逻辑 CPU、90 GiB 容器内存上限、30G 系统盘和 50G 持久盘。GPU 可见性与进程列表检验了当时的设备形态和占用。 [资源采样](resource-inventory.tsv)

实例实际计费 SKU、单价、剩余租期和已授权金额均为 **UNKNOWN**。平台 4090 24G 的一个公示按量档为 1.24 元／卡时，采用开机秒级计费。本实例费用须从订单核对。 [平台公开价格](https://suanjiayun.com/news/6b16285c93c87166c0afca35)

云实例从原 PyPI 文件地址获取锁定 wheel 时，实测单流约 37–48 KiB/s。将本机原锁定 uv 缓存压缩为 3,534,943,170 字节，经 SSH 串行传输 27 段并逐段校验，总用时 780.53 秒，约 4.32 MiB/s。安装前校验完整归档 SHA-256。 [传输摘要](transfer-sha256.txt) · [27 段摘要](cache-parts-sha256.txt)

## 锁定安装与实测探针

首次离线安装缺少 NVIDIA 索引对应的 Warp wheel 缓存元数据。使用首次在线安装从原 NVIDIA 索引下载的同一锁定 wheel 缓存后，离线检查解析 143 个锁定条目并安装 141 项，两个锁文件 SHA-256 与源版本一致。最小镜像的默认 EGL 导入报错，物理探针与后续无渲染训练使用 MuJoCo 的 `MUJOCO_GL=disable`。GCC/G++ 11.4.0 与 GNU ld 2.38 的编译链接测试、`flock` 和 SHA 工具通过。补齐 Ubuntu Jammy 的 GNU Time 1.9-0.1build2，并实际验证 `/usr/bin/time -v`。 [安装和首错摘要](locked-install-summary.log) · [工具链日志](toolchain.log)

| 探针 | 结果 | 进程墙钟（秒） |
| --- | --- | ---: |
| 包导入、Torch CUDA、BF16、Warp | 全部通过 | 7.861／2.444／2.356／2.109 |
| 冷 Inductor | 通过 | 16.584 |
| CUDA Graph 捕获和两次重放 | 通过 | 2.182 |
| G1 reset 和 3 个有限控制步 | 64 环境、29 个动作自由度、20 ms 控制周期 | 273.887 |
| 独立 CPU Actor 评分 | 对应历史 R0 的早停步与终止标签 | 59.762 |

GPU 测试前无可见计算进程，最后 GPU 利用率为 0%、空闲 24,080 MiB。G1 冷启动包含 Warp 物理 kernel 编译，日志记录了 line-search 迭代告警，探针的有限值检查通过。独立 CPU 加载同一 Actor 后执行 43／11,891 步，`anchor_pos` 于第 43 步终止，回报为 **0.001368028812029596**。相对 4080 主机的 CPU 回报差为 **2.39×10⁻¹⁰**，属于单动作单权重的跨主机核对。CPU 外部进程墙钟 59.762 s，评分器内部 48.936 s，其中建模与加载资产 47.276 s。整套通过探针从 23:04:53 至 23:11:00 KST，约 6 分 07 秒。硬件首次采样至 G0 结束约 37 分 10 秒，含传输和恢复。两段时间采用执行记录，租赁计费起点待核对。 [逐探针墙钟](probe-times.tsv) · [阶段日志](probe-sequence.log) · [CPU 逐动作](cpu-eval.csv) · [CPU 汇总](cpu-eval-summary.json)

## 可复跑入口

从指定 R1 分支 `5f095569359e4fb250a0a968f2f5a9efa66d2a3b` 的仓根出发，按 [固定环境说明](../../../../README.md#锁定环境) 准备 SuperMimic `5fb92297ab4fe3d86629d9f0c635334791bb0d5f` 与 mjlab `379c55e88b1dec73f93943e524a879b2ebbf45c5` 两个同级 checkout。GitHub 的 mjlab 指定提交拉取在首次等待窗口内未完成，改用本机该公开提交的 Git bundle 并验证实际 HEAD。最小镜像缺少 uv 与 Python，使用 R0 的介质安装 uv 0.12.17 和 CPython 3.13.15。保留两份原始锁与原始索引。以下同步命令使用已校验的缓存。CSV 和 NPZ 复用本机冻结的 40 条资产副本，逐条校验两套摘要。 [传输介质摘要](transfer-sha256.txt) · [40 条资产清单](../../../../data-manifest.csv) · [环境锁](../../../../versions.md)

```bash
source scripts/environment.sh
cd upstream/supermimic
uv lock --check --python 3.13.15
uv sync --locked --offline --python 3.13.15
cd "$R0_ROOT"
export MUJOCO_GL=disable
bash comparison/results/S0/4090-preflight/run-probes.sh \
  evidence/r1-g0-probes "$R0_PROBE_ACTOR" "$R0_PROBE_EFFECTIVE_CONFIG"
```

`R0_PROBE_ACTOR` 与 `R0_PROBE_EFFECTIVE_CONFIG` 指向冻结 R0 的 RTX 4080 八环境短测 `step-006400`。Actor SHA-256 `33b9bf4b761da446a1810f45f133ecdc5526e12e475a9462cc182c74ec6ec8eb`，配置 SHA-256 `5bb2bb25747d4454cd0f2280c1b093204d940f7d0de3d39fe1296bb655c91bff`。历史独立 CPU 单动作结果为 43／11,891 步、`anchor_pos` 早停、回报 0.0013680286，本次用于跨 CPU 主机初步复核。 [R0 单动作记录](../../../../archive/hardware/README.md)
