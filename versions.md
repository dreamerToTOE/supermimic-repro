# R0 版本与环境清单

| 对象 | 固定版本或主机观测 |
| --- | --- |
| 论文 | 2026-11-19 修订的 [arXiv:2610.28480v3](https://arxiv.org/abs/2610.28480v3) |
| SuperMimic | `5fb92297ab4fe3d86629d9f0c635334791bb0d5f`，`origin=https://github.com/HybridRobotics/supermimic.git`。[固定提交](https://github.com/HybridRobotics/supermimic/commit/5fb92297ab4fe3d86629d9f0c635334791bb0d5f) |
| mjlab_research | `379c55e88b1dec73f93943e524a879b2ebbf45c5`，`origin=https://github.com/HybridRobotics/mjlab_research.git`。[固定提交](https://github.com/HybridRobotics/mjlab_research/commit/379c55e88b1dec73f93943e524a879b2ebbf45c5) |
| SuperMimic `uv.lock` SHA-256 | `3621f95eedb4328adbe1a2481e0cd5ef2e744bca61d31f6d285aa5e0e28de2f2` |
| mjlab_research `uv.lock` SHA-256 | `d8e5209f9218ea13e04f6b471cc28de055f86cd0e728b33f8c1afb963285e015` |
| OS 与内核 | Ubuntu 22.04.5 LTS，Linux 6.8.0-149-generic，x86_64 |
| CPU 与 RAM | Intel Core i7-10700F 8 核 16 线程，46 GiB RAM，2 GiB swap |
| GPU | GPU 0，RTX 3070 8,192 MiB，compute capability 8.6，NVIDIA 580.196.07，`nvidia-smi` 报告 CUDA 13.0 |
| uv 与 Python | uv 0.12.17，CPython 3.13.15 |
| 关键锁定包 | Torch 2.15.0，Triton 3.9.0，MuJoCo Core 4.0.1，MuJoCo Warp 4.0.1，Warp 1.19.0，mjlab 1.6.0，W&B 0.24.2。Linux 使用 CUDA 13.2 系列 runtime。 |

两个 Git checkout 位于 `upstream/`，在固定 SHA 的 detached HEAD。SuperMimic 公开 HEAD 使用 `git ls-remote` 核验。实际状态、remote 和哈希见 [checkouts.txt](evidence/setup/checkouts.txt)，安装锁检查见 [uv-lock-check.log](evidence/setup/uv-lock-check.log)，主机与启动前进程见 [host.txt](evidence/setup/host.txt)。包导入绝对路径和 CUDA 相关实际包版本见 [imports.log](evidence/setup/imports.log)。复跑命令集中于 [README.md](README.md)。

Torch Inductor、Triton、Warp、CUDA、uv、Python、W&B 配置及日志采用独立 R0 目录。每次训练使用独立的运行目录和 W&B local run。设备侧的自由显存包含驱动保留空间，直接从采样获取。
