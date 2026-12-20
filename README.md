# jepa-game-agent

用「人类的视觉、人类的操作」自动玩游戏的研究项目：Agent 只看游戏窗口画面，只通过键盘鼠标操作，反应速度和操作频率不超过人类。

完整方案：docs/research-plan.md（在线文档：https://claude.ai/artifact/QfPRBejuuqPrPMNvJF9HMK）

## 路线（JEPA）

- 感知：冻结的 V-JEPA 2 编码器（ViT-L，256px 短视频，5–10 Hz）+ 局部高清裁图 + 固定 UI 区域识别
- 决策：小策略网络（MLP / GRU），用自己录制的游玩数据做行为克隆
- 执行：人类化执行层（延迟 ≥150 ms、APM 上限、平滑鼠标轨迹）
- 阶段 2：在 JEPA 潜空间训练动作条件预测器，用来做规划
- 对照组：同数据训练的小 CNN

## 近期计划

换电脑继续开发：先看 docs/HANDOFF.md（环境、完整命令、已知问题）。一步步操作见 docs/操作流程.md。

现状（2026-12-17）：`agent/auto_fish.py` 已能全自动绕岛钓鱼（短测 4/4、5/5），但整体流程（巡岛→对准→抛竿→拉鱼）是手写状态机，模型只负责感知和拉鱼。
方向（用户 2026-12-17 决定）：回到 JEPA 研究主线，用学出来的策略替换手写流程。auto_fish 只当「自动产数据的老师」。

第 3 阶段：用 auto_fish 自动产数据
- [ ] 实测 auto_fish 5–10 分钟，验证落水防误收、红线后镜头压平
- [ ] auto_fish 运行时同时开录制器（Raw Input 能收到 SendInput 注入的键鼠），自动攒「Agent 示范」录像；只保留裁判确认上鱼的回合
- [ ] 目标：人类 + 自动示范合计 1–2 小时钓鱼数据

第 4 阶段：端到端 JEPA 策略替换状态机
- [ ] 单一策略：V-JEPA 2 特征（全图 + 局部）+ 短期记忆（GRU），输出全部动作（WASD、Shift、左键、连点、鼠标、Z），不再有 mode 和阈值逻辑
- [ ] 行为克隆：人类录像 + auto_fish 录像
- [ ] 闭环评测：10 分钟上鱼数、卡住次数，和 auto_fish 对照
- [ ] 不足时：让端到端策略自己玩，失败处人类接管录纠正数据（DAgger）

第 5 阶段：JEPA 潜空间世界模型（原阶段 2）
- [ ] 用全部录像训练动作条件预测器：当前特征 + 动作序列 → 未来特征
- [ ] 用它做短时规划（例如抛竿瞄准、巡岛避障），对比纯模仿

## 录制用法（Windows）

```
pip install -r requirements.txt
python -m recorder.record --list-windows             # 看游戏窗口标题
python -m recorder.record --window "标题的一部分" --task walk_a_to_b --mouse-sensitivity 5 --quality 中
```

- 游戏用窗口化或无边框窗口，放在主显示器上（DXGI 截屏不支持独占全屏）
- 游戏以管理员权限运行时，录制器也要在管理员终端里运行，否则收不到游戏里的按键
- pip 安装时如遇 GBK 解码错误，先 `set PYTHONUTF8=1`
- F9 开始 / 停止一段，F10 把当前段标记为失败，控制台 Ctrl+C 退出；这两个热键不会写进数据
- 输出在 `data/recordings/<task>/<时间>/`：`video.mp4`、`frames.csv`（每帧真实时间）、`input.jsonl`（每个键鼠事件）、`meta.json`
- 有 NVIDIA 显卡时自动用 NVENC 编码，否则用 CPU 的 libx264

检查一段录制：

```
python tools/check_sync.py data/recordings/walk_a_to_b/<时间>
python tools/check_sync.py data/recordings/walk_a_to_b/<时间> --overlay 10 20
```

叠加视频里按下 W 后一两帧内角色应开始移动，鼠标右移时镜头应同时右转。

## 训练和试玩（Windows，管理员终端）

```
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-agent.txt
python -m dataset.build data/recordings/test/<时间>               # 录像 → 256px 5 Hz 帧 + 动作
python -m agent.extract data/recordings/test/<时间>/processed_5hz_256   # 首次会下载 V-JEPA 2 权重到 models/
python -m agent.train data/recordings/*/*/processed_5hz_256
python -m agent.play --window "星布谷地"
```

试玩时默认暂停：点回游戏按 F8 开始/暂停，暂停或切出游戏会松开所有按键。默认限制：每 200 ms 决策一次，反应延迟 ≥150 ms，APM ≤300，Win 键 / Esc / F8–F10 永远不按。

## 目录

- recorder/  录制器（rawinput.py 键鼠，window.py 窗口，record.py 主程序）
- tools/     数据检查工具
- dataset/   录制段 → 训练步（帧 + 动作）
- agent/     V-JEPA 2 编码器、策略网络、训练、试玩执行器
- models/    权重和训练好的策略（不进版本库）
- docs/      研究方案与笔记
- data/      录制数据（不进版本库）
