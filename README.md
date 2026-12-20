# VFM Game Agent

**Pixel-to-Action Game Control with Frozen Vision Foundation Models**

基于视觉基础模型的纯视觉游戏 Agent：只看屏幕画面、只用键盘鼠标操作的游戏 Agent。第一个任务是《星布谷地》自动钓鱼：沿海岸绕岛、发现鱼、走到岸边、拖动瞄准圈抛竿、起竿、拉鱼，全程无人操作。

- 感知：两个冻结的自监督视觉基础模型（Vision Foundation Model），DINOv2-small 看空间、V-JEPA 2 ViT-L 看时序，上面挂 14 个小任务头
- 控制：5 Hz 显式状态机（巡岛 → 贴岸对准 → 抛竿瞄准 → 拉鱼），对话框、没体力、卡住、失焦可随时中断
- 数据：约 15 小时游戏录像（画面 + 键鼠事件），标签大多由程序自动生成

**技术报告**：[docs/tech_report/index.html](docs/tech_report/index.html)（单文件，下载后用浏览器打开）

## 当前效果（2026-12-21）

| 指标 | 数值 |
|---|---|
| 每 10 分钟钓上 | 19.8 条（32 分钟实跑，67 竿 64 条） |
| 钓上率 | 96% |
| 最长连续运行 | 4.4 小时，404 条 |
| 步间隔中位数 | 200 ms（5 Hz） |

## 目录

```
agent/        Agent：主循环与状态机（auto_fish.py）、编码器封装、各任务头及训练脚本
recorder/     录制器：DXGI 截屏 + Raw Input 键鼠，输出 video.mp4 / frames.csv / input.jsonl
dataset/      录像 → 训练样本（帧 + 动作）
tools/        数据检查、离线评估、本地控制面板（tools/panel）
docs/         技术报告、交接文档（HANDOFF.md）、操作流程、研究计划
```

模型权重（`models/`）、录像（`data/`）和运行日志（`logs/`）体积大，不放进仓库。

## 环境

- Windows 10/11，NVIDIA 显卡（开发用 RTX 3090 24 GB）
- 游戏用窗口化或无边框窗口，放在主显示器上（DXGI 截屏不支持独占全屏）
- 游戏以管理员权限运行时，Agent 和录制器也要在管理员终端里运行

```
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt -r requirements-agent.txt
```

pip 遇到 GBK 解码错误时，先 `set PYTHONUTF8=1`。首次运行会把 DINOv2 和 V-JEPA 2 权重下载到 `models/`。

## 使用

**控制面板（推荐）**：双击 `start_panel.bat`，在浏览器里启动自动钓鱼和录像。面板显示加载进度，就绪后切回游戏按 F8 开始 / 暂停。

**命令行**：

```
python -m agent.auto_fish --window "星布谷地"
```

完整参数（各任务头路径、阈值开关）见 `python -m agent.auto_fish -h` 和 `tools/panel/server.py` 中面板使用的默认组合。

**录制示范**：

```
python -m recorder.record --list-windows
python -m recorder.record --window "星布谷地" --task fishing
```

F9 开始 / 停止一段，F10 标记当前时刻（用于事后复查），Ctrl+C 退出。输出在 `data/recordings/<task>/<时间>/`。

检查录像与键鼠是否同步：

```
python tools/check_sync.py data/recordings/<task>/<时间> --overlay 10 20
```

## 文档

- [docs/tech_report/index.html](docs/tech_report/index.html)：技术报告（架构、模型、数据、实验结果）。改了数据后用 `python docs/tech_report/build.py` 重新生成。
- [docs/HANDOFF.md](docs/HANDOFF.md)：开发日志与交接（每次改动、备份、实跑结论）
- [docs/操作流程.md](docs/操作流程.md)：一步步的操作说明
- [docs/research-plan.md](docs/research-plan.md)：最初的研究计划

## 说明

本项目是个人研究，只通过屏幕画面和标准键鼠输入与游戏交互，不读取或修改游戏内存与文件。
