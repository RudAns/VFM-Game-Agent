<div align="center">

# VFM Game Agent

### 只看画面、只用键鼠的游戏 Agent · 《星布谷地》自动钓鱼实践

**Pixel-to-Action Game Control with Frozen Vision Foundation Models**

冻结的视觉基础模型当「眼睛」，十几个轻量任务头做判断，不到 1 小时人类示范起步，<br>在《星布谷地》里无人值守地巡岛、找鱼、抛竿、拉鱼。

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)
![DINOv2](https://img.shields.io/badge/Encoder-DINOv2--small-257de0)
![V-JEPA 2](https://img.shields.io/badge/Encoder-V--JEPA%202%20ViT--L-257de0)
![Platform](https://img.shields.io/badge/Platform-Windows-0078D6?logo=windows&logoColor=white)

<img src="docs/assets/demo.gif" width="640" alt="一次完整的钓鱼循环：巡岛、贴岸对准、抛竿瞄准、拉鱼">

<sub>一次完整循环（2 倍速）：巡岛发现鱼 → 走到岸边 → 拖动瞄准圈抛竿 → 起竿拉鱼 → 继续巡岛。橙圈 = 检测到的鱼，绿圈 = 瞄准圈。</sub>

<br><br>

<a href="https://github.com/RudAns/vfm-game-agent/releases/latest/download/VFM-Game-Agent-Technical-Report.html"><img src="https://img.shields.io/badge/%E6%8A%80%E6%9C%AF%E6%8A%A5%E5%91%8A-%E7%82%B9%E5%87%BB%E4%B8%8B%E8%BD%BD%20HTML-257de0?style=for-the-badge" alt="技术报告：点击下载 HTML"></a>

<sub>GitHub 不能直接显示 HTML 页面，点击后会下载报告，用浏览器打开即可（单文件，图片已内嵌）。</sub>

</div>

---

## 简介

第一个任务是《星布谷地》自动钓鱼：Agent 沿海岸绕岛，发现鱼影后走到岸边，按住左键拖动瞄准圈抛竿，咬钩时起竿，鱼线变红时连点，钓上后继续巡岛，全程无人操作。

| | |
|---|---|
| 🎮 **输入** | 只有游戏窗口画面（DXGI 截屏），不读内存、不读游戏数据 |
| 🖱️ **输出** | 只有键盘鼠标（Windows SendInput），和真人设备一样 |
| 👁️ **感知** | 两个冻结的自监督视觉基础模型：DINOv2-small（空间）+ V-JEPA 2 ViT-L（时序），上挂 14 个轻量任务头 |
| 🧭 **控制** | 5 Hz 显式状态机，对话框、没体力、卡住、失焦可随时中断 |
| 📼 **数据** | 训练用的人类示范不到 1 小时（第一版可跑的 Agent 只用了约 20 分钟），标签大多由程序从键鼠操作自动生成；另有约 14 小时 Agent 实跑录像用于调试 |

## 效果

| 每 10 分钟钓上 | 钓上率 | 最长连续运行 | 决策频率 |
|:---:|:---:|:---:|:---:|
| **19.8 条** | **96%**（67 竿 64 条） | **4.4 小时**，404 条 | **5 Hz**（步间隔中位数 200 ms） |

<img src="docs/assets/results.svg" alt="各局每 10 分钟钓上条数">

<sub>各局实跑的每 10 分钟钓上条数（只计有效运行时间）。蓝色为当前版本，浅灰为已回退的实验。当前版本数据来自 2026-12-21 的 32 分钟实跑，最长连续运行为 2026-12-19。</sub>

## 系统架构

<img src="docs/assets/architecture.svg" alt="系统架构">

每一步：截屏后整帧上传显卡，一次完成 5 种裁剪缩放；DINOv2 每步计算一次特征格，供所有空间类任务头共享；V-JEPA 2 只在拉鱼阶段运行，看最近 16 帧。任务头输出概率、坐标或转向量，由状态机组合成键鼠动作。

### 感知：编码器 + 任务头

| 模型 | 输入 | 作用 |
|---|---|---|
| **DINOv2-small**（冻结） | 单帧 | 空间特征：东西在哪 |
| **V-JEPA 2 ViT-L**（冻结） | 16 帧视频 | 时序特征：动作与变化 |
| 找鱼 `fish_head_hr_v5` | DINOv2 896×504 | 巡岛找鱼、瞄准阶段跟踪游动的鱼 |
| 巡岛 `patrol_head v12` / 俯仰 `pitch_head v1` | DINOv2 224×168 | 沿海岸绕岛、保持视角 |
| 瞄准圈 `aim_head` | DINOv2 448×336 | 闭环把瞄准圈拖到鱼上 |
| 咬钩 / 竿状态 / 红线 | DINOv2 896×504 | 起竿时机、该等还是该拉、红线连点 |
| 计数 / 没体力 / 对话框 | DINOv2 | 统计钓上、按 Z 吃东西、关闭弹窗 |
| 拉鱼策略 / 钓上判定 | V-JEPA 2 | 拉鱼时的按键、判断是否钓上 |

<sub>任务头都是 1–3 层卷积或 MLP，单次推理约 1 ms。完整清单（14 个头的训练数据与标签）见技术报告。</sub>

### 控制：状态机

<img src="docs/assets/control.svg" alt="控制状态机">

## 截图

<table>
<tr>
<td><img src="docs/tech_report/img/patrol.jpg" alt="巡岛找鱼"><br><sub><b>巡岛</b>：在远处水面发现鱼影（橙圈）</sub></td>
<td><img src="docs/tech_report/img/aim.jpg" alt="抛竿瞄准"><br><sub><b>抛竿瞄准</b>：瞄准圈（绿）闭环拖向跟踪中的鱼（橙）</sub></td>
</tr>
<tr>
<td><img src="docs/tech_report/img/line.jpg" alt="红线连点"><br><sub><b>拉鱼</b>：鱼线变红，红线头触发连点</sub></td>
<td><img src="docs/tech_report/img/dialog.jpg" alt="对话框"><br><sub><b>中断</b>：稀有鱼对话框，识别后单击关闭</sub></td>
</tr>
</table>

## 数据与训练

- **训练录像（人类示范）**：不到 1 小时，包括人手钓鱼 28 分钟、沿岸行走约 2 分钟、约 34 段 10–30 秒的纠正示范；第一版能巡岛、自动钓鱼的 Agent 只用了约 20 分钟
- **调试录像（Agent 实跑）**：约 14 小时，Agent 运行时同步录制，用来找失败、定位问题和做考卷
- **录像格式**：每段同时记录视频（2560×1600，30 fps）、每帧时间戳和每个键鼠事件
- **从操作反推标签**：人类起竿前 3 步 = 咬钩；拉鱼时是否连点 = 红线；按键节奏 = 竿状态
- **前瞻标签**：巡岛转向取未来 1.6 秒鼠标位移的均值，消除示范前导帧的偏差
- **伪标签与自训练**：找鱼头用旧模型的高置信轨迹作标签，再对弱轨迹人工核对真鱼与难负例
- **合成数据**：对话框头把截下的对话框贴到 2913 张真实画面上训练
- **纠正示范**：Agent 实跑出错的地方，由人类录一段正确操作补进训练集

编码器权重全程冻结，只训练任务头；每次改动先做离线考卷，再实跑对照，变差就回退。

## 快速开始

**环境**：Windows 10/11，NVIDIA 显卡（开发用 RTX 3090 24 GB）。游戏用窗口化或无边框窗口，放在主显示器上；游戏以管理员权限运行时，Agent 也要在管理员终端里运行。

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt -r requirements-agent.txt
```

> pip 遇到 GBK 解码错误时，先 `set PYTHONUTF8=1`。首次运行会把 DINOv2 和 V-JEPA 2 权重下载到 `models/`；任务头权重不在仓库中。

**控制面板（推荐）**：双击 `start_panel.bat`，在浏览器里启动自动钓鱼和录像。面板显示加载进度，就绪后切回游戏按 **F8** 开始 / 暂停。

**命令行**：

```bash
python -m agent.auto_fish --window "星布谷地"     # 参数见 -h，面板使用的默认组合见 tools/panel/server.py
```

**录制示范**：

```bash
python -m recorder.record --window "星布谷地" --task fishing     # F9 开始/停止，F10 标记，Ctrl+C 退出
python tools/check_sync.py data/recordings/<task>/<时间> --overlay 10 20   # 检查画面与键鼠是否同步
```

## 目录结构

```
agent/          主循环与状态机（auto_fish.py）、编码器封装、各任务头及训练脚本
recorder/       录制器：DXGI 截屏 + Raw Input 键鼠
dataset/        录像 → 训练样本（帧 + 动作）
tools/          数据检查、离线评估、本地控制面板（tools/panel）
docs/           技术报告、开发日志、操作流程
```

模型权重（`models/`）、录像（`data/`）和运行日志（`logs/`）体积大，不在仓库中。

## 文档

| 文档 | 内容 |
|---|---|
| [技术报告（点击下载）](https://github.com/RudAns/vfm-game-agent/releases/latest/download/VFM-Game-Agent-Technical-Report.html) | 架构、每个模型的数据与考卷、训练数据可视化、实验结果、失败案例，以及迁移到其他游戏的方法指南和开发新玩法的学习流程（单文件 HTML，用浏览器打开；源文件 [docs/tech_report/index.html](docs/tech_report/index.html)） |
| [开发日志](docs/HANDOFF.md) | 每次改动、备份、实跑结论 |
| [操作流程](docs/操作流程.md) | 一步步的操作说明 |
| [研究计划](docs/research-plan.md) | 最初的研究计划 |

## 说明

个人研究项目。Agent 只通过屏幕画面和标准键鼠输入与游戏交互，不读取或修改游戏的内存与文件。
