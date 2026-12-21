<div align="center">

# VFM Game Agent

### 只看画面、只用键鼠的游戏 Agent · 《星布谷地》自动钓鱼实践

**Pixel-to-Action Game Control with Frozen Vision Foundation Models**

冻结的视觉基础模型当「眼睛」，14 个轻量任务头做判断，不到 1 小时人类示范起步，<br>在《星布谷地》里无人值守地巡岛、找鱼、抛竿、拉鱼。

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)
![DINOv2](https://img.shields.io/badge/Encoder-DINOv2--small-257de0)
![V-JEPA 2](https://img.shields.io/badge/Encoder-V--JEPA%202%20ViT--L-257de0)
![Platform](https://img.shields.io/badge/Platform-Windows-0078D6?logo=windows&logoColor=white)
[![License](https://img.shields.io/badge/License-PolyForm%20Noncommercial-orange)](LICENSE)

<br>

<a href="https://github.com/RudAns/VFM-Game-Agent/releases/latest/download/VFM-Game-Agent-Technical-Report.html"><img src="docs/assets/report_banner.png" width="860" alt="完整技术报告：16 章、28 张图、实跑标注视频，点击下载"></a>

<sub>📥 点击上图下载完整技术报告（单文件 HTML，约 18 MB，图片和视频已内嵌）。GitHub 不能直接显示 HTML 页面，下载后双击用浏览器打开即可。</sub>

<br><br>

<img src="docs/assets/demo.gif" width="640" alt="一次完整的钓鱼循环：巡岛、贴岸对准、抛竿瞄准、拉鱼">

<sub>一次完整循环（2 倍速）：巡岛发现鱼 → 走到岸边 → 拖动瞄准圈抛竿 → 起竿拉鱼 → 继续巡岛。橙圈 = 检测到的鱼，绿圈 = 瞄准圈。</sub>

</div>

---

## 简介

第一个任务是《星布谷地》自动钓鱼：Agent 沿海岸绕岛，发现鱼影后走到岸边，按住左键拖动瞄准圈抛竿，咬钩时起竿，鱼线变红时连点，钓上后继续巡岛，全程无人操作。

<table>
<tr><th width="120" align="left">维度</th><th align="left">说明</th></tr>
<tr><td><b>🎮&nbsp;输入</b></td><td>只有游戏窗口画面（DXGI 截屏），不读内存、不读游戏数据</td></tr>
<tr><td><b>🖱️&nbsp;输出</b></td><td>只有键盘鼠标（Windows SendInput），和真人设备一样</td></tr>
<tr><td><b>👁️&nbsp;感知</b></td><td>两个冻结的自监督视觉基础模型：DINOv2-small（空间）+ V-JEPA 2 ViT-L（时序），上挂 14 个轻量任务头</td></tr>
<tr><td><b>🧭&nbsp;控制</b></td><td>5 Hz 显式状态机，对话框、没体力、卡住、失焦可随时中断</td></tr>
<tr><td><b>📼&nbsp;数据</b></td><td>训练用的人类示范不到 1 小时（第一版可跑的 Agent 只用了约 20 分钟），标签大多由程序从键鼠操作自动生成；另有约 14 小时 Agent 实跑录像用于调试</td></tr>
</table>

## 🙏 站在巨人的肩膀上

这个项目能成立，全靠 Meta AI 开源的两个自监督视觉基础模型。我们没有改动、也没有微调它们的任何一个参数，只是在它们输出的特征上接了几个小网络。**向 DINOv2 和 V-JEPA 2 的作者团队致敬。**

<table>
<tr>
<td width="50%" valign="top">

### 🦖 DINOv2

**Meta AI · 图像自监督视觉基础模型**

[![Paper](https://img.shields.io/badge/arXiv-2304.07193-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2304.07193)
[![GitHub](https://img.shields.io/badge/GitHub-facebookresearch%2Fdinov2-181717?logo=github)](https://github.com/facebookresearch/dinov2)
[![HF](https://img.shields.io/badge/%F0%9F%A4%97-dinov2--small-ffcc4d)](https://huggingface.co/facebook/dinov2-small)

- 本项目使用：`facebook/dinov2-small`（ViT-S/14，约 2200 万参数，冻结）
- 担任：**空间之眼**。每 14×14 像素一个 384 维特征，11 个空间任务头共享
- 关键作用：白天、黄昏、夜里、雪夜的画面在它的特征里几乎一样，所以几百个样本就能训出稳定的找鱼、咬钩、红线判断

</td>
<td width="50%" valign="top">

### 🎬 V-JEPA 2

**Meta FAIR · 视频自监督视觉基础模型（JEPA）**

[![Paper](https://img.shields.io/badge/arXiv-2506.09985-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2506.09985)
[![GitHub](https://img.shields.io/badge/GitHub-facebookresearch%2Fvjepa2-181717?logo=github)](https://github.com/facebookresearch/vjepa2)
[![HF](https://img.shields.io/badge/%F0%9F%A4%97-vjepa2--vitl--fpc64--256-ffcc4d)](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256)

- 本项目使用：`facebook/vjepa2-vitl-fpc64-256`（ViT-L，约 3 亿参数，冻结）
- 担任：**时序之眼**。看最近 16 帧视频，理解动作与变化
- 关键作用：拉鱼阶段的节奏判断和钓上判定，靠它看懂「鱼在挣扎、线在变化」这类单帧看不出的信息

</td>
</tr>
</table>

## 效果

| 每 10 分钟钓上 | 钓上率 | 最长连续运行 | 决策频率 |
|:---:|:---:|:---:|:---:|
| **19.8 条** | **96%**（67 竿 64 条） | **4.4 小时**，404 条 | **5 Hz**（步间隔中位数 200 ms） |

<img src="docs/assets/results.svg" alt="各局每 10 分钟钓上条数">

<sub>各局实跑的每 10 分钟钓上条数（只计有效运行时间）。蓝色为当前版本，浅灰为已回退的实验。当前版本数据来自 2026-12-21 的 32 分钟实跑，最长连续运行为 2026-12-19。</sub>

## 📘 技术报告

**这个仓库最重要的文档是技术报告。** README 只是概览；每个模型怎么训练、数据怎么来、踩过哪些坑，以及怎样把这套方法用到别的游戏、别的玩法上，都在报告里。

<table>
<tr>
<td width="50%"><img src="docs/assets/report_vfm.jpg" alt="模型眼里的画面"><br><sub><b>第 4 节 视觉基础模型</b>：DINOv2 特征在四种天气下几乎不变，任务头只需学「哪种特征是鱼」</sub></td>
<td width="50%"><img src="docs/assets/report_data.jpg" alt="训练数据可视化"><br><sub><b>第 7 节 数据与标签</b>：人类键鼠操作如何自动变成训练标签</sub></td>
</tr>
<tr>
<td><img src="docs/assets/report_guide.jpg" alt="迁移到新游戏"><br><sub><b>第 12 节 迁移到新游戏</b>：8 步流程、选型卡片、数据量参考、复用对照表</sub></td>
<td><img src="docs/assets/report_stages.jpg" alt="开发新玩法"><br><sub><b>第 13 节 开发新玩法</b>：五个阶段、拆解工作表、录制计划、数据飞轮</sub></td>
</tr>
</table>

| 部分 | 章节 | 内容 |
|---|---|---|
| 系统 | 1–4 | 背景与约束、系统总览、输入输出与节拍、两个视觉基础模型 |
| 模块 | 5–6 | 8 类感知模块逐一拆解（输入、标签、训练、考卷、前后对比）；控制状态机与关键参数 |
| 数据 | 7 | 录像格式、训练示范与调试录像的规模、6 种标签方法、训练数据可视化、评估方法 |
| 结果 | 8–11 | 实跑标注视频、各局成绩、关键改动对照、实时性能、失败案例分析 |
| 方法 | 12–13 | **迁移到新游戏的方法指南**、**开发新玩法的学习流程** |
| 其他 | 14–16 | 局限与讨论、代码与复现、附录（术语表） |

<p align="center"><a href="https://github.com/RudAns/VFM-Game-Agent/releases/latest/download/VFM-Game-Agent-Technical-Report.html"><img src="https://img.shields.io/badge/%E2%AC%87%20%E4%B8%8B%E8%BD%BD%E5%AE%8C%E6%95%B4%E6%8A%80%E6%9C%AF%E6%8A%A5%E5%91%8A-HTML%20%C2%B7%2018%20MB-ffb020?style=for-the-badge" height="48" alt="下载完整技术报告"></a></p>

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

> pip 遇到 GBK 解码错误时，先 `set PYTHONUTF8=1`。首次运行会把 DINOv2 和 V-JEPA 2 权重下载到 `models/`；任务头权重不在仓库中，自己训练见 [从零训练指南](docs/从零训练指南.md)。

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
docs/           技术报告、操作流程、从零训练指南
```

模型权重（`models/`）、录像（`data/`）和运行日志（`logs/`）体积大，不在仓库中。

## 文档

<table>
<tr><th width="150" align="left">文档</th><th align="left">内容</th></tr>
<tr><td><a href="https://github.com/RudAns/VFM-Game-Agent/releases/latest/download/VFM-Game-Agent-Technical-Report.html"><b>技术报告</b></a><br><sub>点击下载</sub></td><td>架构、每个模型的数据与考卷、训练数据可视化、实验结果、失败案例，以及迁移到其他游戏的方法指南和开发新玩法的学习流程（单文件 HTML，用浏览器打开；源文件 <a href="docs/tech_report/index.html">docs/tech_report/index.html</a>）</td></tr>
<tr><td><a href="docs/操作流程.md">操作流程</a></td><td>一步步的操作说明</td></tr>
<tr><td><a href="docs/从零训练指南.md">从零训练指南</a></td><td>不用现成权重，从录像开始训练出全部模型</td></tr>
<tr><td><a href="docs/research-plan.md">研究计划</a></td><td>项目启动时的初始研究方案（历史记录）</td></tr>
</table>

## 许可证

- 代码与模型：[PolyForm Noncommercial License 1.0.0](LICENSE)——允许学习、研究、个人使用与修改，**禁止商业用途**。
- 研究报告与文档：[CC BY-NC 4.0](docs/LICENSE-docs.md)。
- 第三方模型 DINOv2、V-JEPA 2 遵循其各自的原始许可证。

> [!WARNING]
> 游戏用户协议禁止第三方自动化工具。本项目仅供学习研究，请使用小号，自行承担账号风险。

## 说明

个人研究项目。Agent 只通过屏幕画面和标准键鼠输入与游戏交互，不读取或修改游戏的内存与文件。

## 致谢与引用

本项目的感知能力完全来自 [DINOv2](https://github.com/facebookresearch/dinov2) 与 [V-JEPA 2](https://github.com/facebookresearch/vjepa2)。感谢 Meta AI / FAIR 团队开源模型、代码与论文。如果这个项目对你有帮助，请引用他们的工作：

<details>
<summary>BibTeX</summary>

```bibtex
@article{oquab2023dinov2,
  title   = {DINOv2: Learning Robust Visual Features without Supervision},
  author  = {Oquab, Maxime and Darcet, Timoth{\'e}e and Moutakanni, Th{\'e}o and others},
  journal = {Transactions on Machine Learning Research},
  year    = {2024}
}

@article{assran2025vjepa2,
  title   = {V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning},
  author  = {Assran, Mido and Bardes, Adrien and Fan, David and others},
  journal = {arXiv preprint arXiv:2506.09985},
  year    = {2025}
}
```

</details>
