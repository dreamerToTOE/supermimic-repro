# 环境与资产核验

复现脚本的起点为 `64780e768d92468bf29523f9357cad859abe3261`。SuperMimic 与 mjlab 的 detached HEAD 及各自 `uv.lock` SHA-256 见 checkout 记录。两个上游需要同级目录。实际环境是 Python 3.13.15、Torch 2.15.0（CUDA 13.2）、Warp 1.19.0 和 MuJoCo Warp 4.0.1，GPU 驱动版本为 580.196.07。 [版本及系统表](../../versions.md) · [两个 checkout 与锁](checkouts.txt) · [锁检查](uv-lock-check.log) · [安装摘要](uv-sync-summary.log) · [导入版本](package-imports.log)

| 实测 | 选录 |
| --- | --- |
| RTX 3070 Torch 矩阵乘、Warp kernel、Inductor、CUDA Graph | [退出码](probe-exit.txt) · [Torch](probe-torch.log) · [Warp](probe-warp.log) · [Inductor](probe-inductor.log) · [Graph](probe-graph.log) |
| RTX 3070 G1 物理与 29 动作 | [阶段日志摘录](probe-g1-extract.log) · [外部墙钟](probe-g1-wall.txt) |
| 生效配置与全库诊断窗口 | [64 环境场景参数对照](config-verification.txt) · [CUDA Events 分项](r0-cuda-phases.csv) |
| 公开 40 条 G1 动作与官方模型 | [Manifest 与执行器文件摘要](asset-manifest-sha256.txt) · [编译资产检查摘要](asset-check-extract.log) |
| 官方 step 0 的 CPU 全库评分 | [校验摘录](step-000000-validation.txt) · [逐动作 CSV](../hardware/eval/3070-step-000000-full/eval.csv) |

日志保留运行和错误定位所需字段，个人路径、整机进程列表和完整缓存保留在本地。纸面命令和实际环境不同的地方，以各次运行的生效配置及结构化证据为准。 [安装及探针命令](../../README.md#锁定环境) · [RTX 4080 短测证据](../hardware/README.md)

从仓库根目录校验归档的清单和执行器表。实际动作载荷可按资产说明准备，再用硬件归档中的 NPZ 哈希清单核验。

```bash
sha256sum -c archive/environment/asset-manifest-sha256.txt
```
