# SuperMimic R0 与 R1 复现汇报

[可编辑 PowerPoint](SuperMimic-R0-R1.pptx) · [三页 PDF 预览](SuperMimic-R0-R1.pdf) · [R1 完整实验报告](../results/S5/FINAL_REPORT.md) · [学习交接](../results/S5/LEARNING_HANDOFF.md)

PowerPoint 的“备注”区包含每页中文讲稿及对应证据。训练框图使用可编辑的原生形状与连接线。学习曲线和开环误差图各自内嵌一份 Excel 工作簿，可通过“编辑数据”查看。每份工作簿的“来源”工作表列出实验提交和字段。PDF 只展示投影画面。

## 如何读图

- **训练闭环与 R0**　截图取自 R0 首轮训练的 `jumps1_subject5` 参考帧 167，种子 0，步数为 10,240,256。左侧为参考动作，右侧为独立物理回放。图下的 0.797678 与 37/40 来自[另一次种子 1 的 R0 训练](../../archive/training/README.md)，预算为 61,440,256 个控制步。原始图像来自本地归档 `evidence/r0-formal-4080/demo/video/decoded-jump.png`，副本为 [assets/r0-jump.png](assets/r0-jump.png)。仅用 PowerPoint 的图片裁剪显示机器人区域，保留完整原图。
- **在线对照**　按每 20 分钟的共同时间点计算种子 0、1、2 的均值，保留真实波动。3,072 万步档位对应 PPO-Sim 的 30,720,000 和另两组的 30,720,256 个物理控制步。每条动作的累计奖励除以完整参考长度的 0.1 倍，再对 40 条动作等权平均。两小时完整跟踪率的分母为 120。最佳点单列。[独立评分协议](../../eval-protocol.md)与[前向基准](../results/S2/M/README.md)各自定义不同的比较条件。
- **冻结模型对照**　表格与计时采用种子 0，同一行横向比较。3.94 倍取第 5 至 1,000 轮 PPO 和 BPTT 的策略更新耗时中位数之比。右图采用[种子 2 物理窗口](../results/S4/d-seed2/wm-prediction-error.csv)，在 1、7、32 步分别计算走、跑、冲刺三条动作的平均归一化状态 MSE。横轴为三个离散预测时域，纵轴为以 10 为底的对数轴。该图描述误差积累，无法单独确定策略退化的原因。

## 重新生成

脚本只读取版本 `d197204cf3a09620a0fc2f587b8ad321ddc10f24` 的 Git 对象和随附的 R0 截图。请确保本地 Git 历史包含该提交。构建不需要模型权重、GPU 或网络。

本次使用 Linux、Codex 桌面版的 presentations 技能（26.1213.12000）、Node 24、`@oai/artifact-tool` 2.8.250、Python 3.12、lxml、openpyxl、LibreOffice Impress 7.3、系统 Poppler 工具和 Noto Sans CJK SC。建议在编辑电脑上安装同一中文字体。无需构建环境即可打开已归档的 PPTX 和 PDF。

从本目录运行下列命令。若本机 Codex 安装位置不同，可设置 `RUNTIME` 指向含 `node/` 和 `python/` 的依赖目录，设置 `SKILL_DIR` 指向含 `container_tools/` 的 presentations 技能目录。

```bash
python3 evidence.py
./build.sh
```

- [evidence.py](evidence.py) 从 103 份存档的 4,120 条原始逐动作记录复算在线评分，交叉核对预算汇总、端点、冻结模型和前向吞吐记录。此步骤仅需要 Python 标准库和 Git。
- [build.mjs](build.mjs) 生成可编辑对象、中文讲稿与数据表。[chart_axis.py](chart_axis.py) 设置对数轴、数据标签和工作簿内的来源说明，保持原始数值精度。
- [build.sh](build.sh) 每次使用新建的临时目录，依次执行结构校验、导出 PDF、渲染三张预览图及[数值与格式检查](verify.py)。成品位于输出目录的 `out/`。检查三张预览图后再归档，以免覆盖现有成果。
- 单独复核已归档的成品时，可以在装有 lxml、openpyxl 和系统 Poppler 的环境中运行 `python3 verify.py`。校验覆盖图表内嵌数值、两张表格、讲稿和来源段落、16:9 画幅、三页 PDF 的关键数字与文本边界。
