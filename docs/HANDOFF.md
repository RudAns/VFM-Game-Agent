# 项目交接文档：星布谷地纯视觉全自动钓鱼 Agent

> 面向下一位接手的人 / AI。**第 0.0 节是 2026-12-17 夜（家里 3090）的更新，接着看第 0 节**；第 1 节以后是当天早些时候的原版交接（auto_fish 原版架构），仍然有效。

---

## 2026-12-20 稳定版备份 + git + 远处的鱼原地等
- 稳定版（巡岛 v12、俯仰 v1、找鱼 hr v5、对话框 v1）整份备份在 `backups/20261220_stable_v12/`（models + agent + tools + recorder + dataset + docs）。
- 建了本地 git 仓库（只管代码和文档；models/data/logs/backups 不进库）。第一个提交 = 稳定版。
- 实跑 163220（2.5 h，212 竿 180 条）：对准后又因「鱼太远」放弃有 879 次，占 21% 时间。4 局统计：放弃后 12 s 内又回来对准是常态，最后 243 次钓上（从第一次放弃算起中位 4 s、90% 在 15 s 内）。所以改成到岸边鱼还稍远时原地面向它等，最多 `--far-wait-steps`（默认 75 步 = 15 s），游进范围就抛竿；`0` = 旧行为。备份 `auto_fish.py.bak_hold`。
- **实跑 213702 失败，已退回（默认 `--far-wait-steps 0`）**：57 分钟只钓 49 条（每 10 分钟 8.6，上局 12.2）；等了 114 次，只有 14 次鱼游近，99 次等满 15 s，对准占了 59% 时间。说明以前「放弃后又回来钓上」靠的是人沿岸走动换了位置，不是鱼自己游近。
- 盲抛（抛竿时鱼 <0.4）：163220 里 167/212 竿都是，钓上率 83% vs 91%；超过 10 s 没咬钩的只有约 6%，且已有约 10 s 的超时。负样本太少（约 18 个），暂不训「圈下有没有鱼」模型。

## 2026-12-20 对话框检测 dialog_head_v1（auto_fish 默认 `--dialog-head`）
- 昨晚实跑 080420：前 2.5 h 抛 259 竿、钓上 235 条；第 235 条是新鱼种，弹出图鉴剧情和米色对话框，按键全被拦住，之后 5.5 h 一直在「卡住 → 后退左绕」循环（diff≈3）。
- 不能靠 diff 判断：真卡悬崖时 diff 也有 3～5。所以训了一个对话框检测头：`agent/dialog_head.py`（DialogHead：巡岛 DINO 网格，1×1 卷积 + max/mean 池化）、`agent/train_dialog.py`。训练数据：主人截图里的对话框（`data/dialog/newfish_screenshot.png`）随机贴到 2913 张普通画面上当正样本，原画面当负样本。
- 考卷：人录的 fishing/20261216_225724 里真实的新鱼对话框帧 153～162 全部 ≥0.97，前后无框帧 ≤0.06；两段长录像 3598 帧误报 0（最高 0.03）。
- 运行：任何模式每 3 步检查一次，连续 2 次 ≥0.5 → 松开所有键、左键点一下、等 0.8 s；多页对话会继续点。日志事件 `"ev": "dialog"`。关闭：`--dialog-head ""`；备份 `auto_fish.py.bak_dialog`。

## 2026-12-19 实跑 014710 + 巡岛 v12（auto_fish 默认）
- 18.5 分钟 38 竿 35 条；录像 = 日志 + 3.2 s；F10 在 0:31（近处小鱼 conf 0.07～0.14 漏掉）、16:25（盲抛）、17:28（快鱼连取消 3 次）、18:17（跑内陆）。
- 跑内陆：钓完第 35 条做 post_fish_turn 后海在人的左边（蘑菇浅滩旁的窄沙嘴），巡岛连续右转进内陆。v9/v10/v11 重放都右转，属于没学过的地形。
- 主人录了 3 段「跑偏后转身」示范 022645/022713/022728（转向帧算行走，原文件 actions_orig.npz），按 `"ahead"` ×2 加进训练（train_v15.py，留出 022728）。
- `train_patrol_head` 改成按出现次数加权抽样，每段只读、只编码一次（以前每重复一次就复制一份，训练时把 32 GB 内存吃满）；备份 `vision_nav.py.bak_dedup`。
- v12 = v15h。重放跑内陆前 3 s（1063～1066）：v11 平均 +64 → v12 +4。沙嘴尖 −56 → −58；直海滩 −78 → −70；内陆 +30 → +41；海岸 −37 → −42；留出段同号率 0.88 → 1.00。同配方再训一次（v15h2）内陆只有 +14，三个权重平均（soup）+26，训练波动大，选了最好的一次。
- 退回：auto_fish `--patrol-head models/patrol_head_dino_v11.pt`（备份 `.bak_v12`）。

## 2026-12-19 俯仰角模型 pitch_head_v1（auto_fish 默认 `--pitch-head`）
- 示范 autobase/20261219_012118/012141/012159/012216/012243/012306：先把镜头弄太平或太陡，再调回主人喜欢的角度。处理：所有帧都算巡岛帧（有的段没按 W，vocab 补了 W 列；原文件存 `actions_orig.npz`/`vocab_orig.json`），标签用 `"ahead"`（接下来 1.6 s 的意图；`"ahead"` 现在同时管 dx 和 dy）。
- 和巡岛合在一个头里训（train_v14.py，俯仰示范 ×6）：俯仰学会了，但内陆转回海边从 +30 掉到 +5，所以拆开。转向仍用 v11，dy 改由独立的 `models/pitch_head_v1.pt` 给（= 合训的 v14，只取 dy）。
- 俯仰均值（正 = 往下压，动作门槛 |dy|≥18）：太平示范开头 v11 +18 → v1 +66；太陡示范开头 −8 → −42；示范结尾（主人满意的角度）+4 / −1；自动跑时常见的视角（002545 300–310 s）−14 → −39，会把镜头抬平一点到主人习惯的角度；005355 直海滩开头 +15 → +17（30% 的步数会往下压）。
- 退回：`--pitch-head ""`；auto_fish 备份 `.bak_pitch`。

## 2026-12-19 实跑 011752：盲抛修复退回
- `--cover-d 0.10` 让抛竿进入死循环：5 次连续「鱼游走了 → 取消」。其中 3 次进入抛竿姿势后瞄准圈一出现就压在目标上，鱼在圈下面，一帧都没被单独看到（live_aim_d 一直是 9），被当成游走；另 2 次是圈正朝鱼移动时鱼被圈盖住。
- 默认改回 `--cover-d 9`（旧行为）。盲抛（16 竿中 9）比死循环好。要根治得能分辨「圈下有鱼」和「鱼游到别处」，比如训一个看瞄准圈内部的头，暂未做。

## 2026-12-19 巡岛 v11（auto_fish 默认）
- 实跑 005355：直海滩正对大海时 v10 只转 −30（v9 在同样画面是 −111），靠卡住检测退两次、约 17 s 才转过来。
- 原因：转向示范开头人正对大海按着 W、还没开始转（如 004020 前 9 帧 dx≈0），这些帧把「对着海直走」教给了模型。
- 改法：`train_patrol_head` 的 seg_specs 可写第三项 `"ahead"`：该段每帧标签 = 人接下来 1.6 s 的平均转向（意图），且不做逐段中值去偏。备份 `vision_nav.py.bak_debias`。另加 3 段直海滩示范 005628/005640/005651。v11 = 9 段转向示范全部 ×2 + `"ahead"`（脚本 scratchpad train_v13.py）。
- 结果（负 = 左转）：沙嘴尖 v9 −19 / v10 −45 / v11 −56；直海滩 −111 / −30 / −78；内陆 +32 / +25 / +30；海岸 −30 / −34 / −37。同配方重训一次沙嘴尖只有 −30，训练波动不小。
- 退回：`--patrol-head models/patrol_head_dino_v9.pt`（或 v10），auto_fish 备份 `.bak_v11`。

## 2026-12-19 巡岛 v10（补「正对大海 → 左转沿岸」示范，auto_fish 默认）
- 新示范 autobase/20261219_004020/004043/004102/004122。人原地转镜头时没按 W，原训练只取按 W 的帧会丢掉转向；这 4 段把 |鼠标 dx|>20 的帧也算作行走帧（`actions.npz` 已改，原文件存为 `actions_orig.npz`）。
- 考卷：002545 卡在沙嘴尖正对大海的 25 s（日志 330～355 s，`dataset.build --no-crop` 建了 processed）；内陆卡悬崖；正常海岸。
- 结果（巡岛转向均值，负 = 左转）：沙嘴尖 v9 −19 → v10 −45（< −60 的比例 14% → 34%）；内陆 v9 +32 → v10 +25（v8 +25）；正常海岸 −30 → −34（v8 −37）。v10 = 配方 train_v10.py，新 3 段 ×3、留出 004102。用 4 段全训的版本（`_all4`）沙嘴尖 −54 但内陆掉到 +10，2 倍权重版内陆 +3，都不用——加入 004102（原地转向最多）内陆就变差。
- 退回：auto_fish `--patrol-head` 默认改回 v9（备份 `.bak_v10`）。

## 2026-12-19 实跑 002545（6 分钟，11 竿 10 条；F10 标记 1:06、1:42、5:53）
- 录像 = 日志 + 3.1 s。F10 标记现在在 input.jsonl（type mark）。
- **盲抛**（标记 1、2）：抛竿时鱼在瞄准圈还没到之前就游开/看不见了，原逻辑「鱼 <0.40 且瞄准圈离目标 ≤0.08 就当作被瞄准圈盖住」照旧位置放竿。三局（212858/235550/002545）里这种竿 16 竿钓上 9（56%），其余 37 竿钓上 34（92%）。修法：只有最后一次看到鱼时瞄准圈已在鱼 `--cover-d`(0.10) 以内，才算被盖住；否则按游走处理（0.8 s 不见就取消、等线落水收回）。备份 `auto_fish.py.bak_blind`，退回 `--cover-d 9`。
- **沙嘴尖正对大海卡住**（标记 3，5:33 起约 25 s）：沙嘴尽头人正对外海一直按 W，巡岛头 dx 只有 −30～+40 不转弯；sim 0.70～0.80（浪花一直变）没到 0.80，没触发脱困。根治需要「正对大海 → 向左转沿岸走」的人手示范，已请用户录。

## 2026-12-19 巡岛 v9（补 6 段码头示范，auto_fish 默认）
- 新示范：autobase/20261219_001321/001346/001410（绕过码头）、001430/001446/001500（走上码头后下来）。配方 = v8（v5 起步，旧海岸 3 段 + 内陆/码头 12 段 ×3）+ 新 6 段 ×1（×3 时内陆卡悬崖画面平均转向 +25 → −14，会往内陆走，不采用）。脚本 scratchpad `train_v9b.py <out> <留出> 1`。
- 留出考卷（v9h1，留 001346/001446）：corr v8 0.61 → 0.71、0.82 → 0.91，方向一致 0.88 → 0.90/1.00；内陆卡悬崖平均 +24.7 → +22.0；正常海岸平均 −36.5 → −34.3。最终 v9（6 段全用）：内陆 +32.4，海岸 −30.5。
- 退回：auto_fish.py `--patrol-head` 默认改回 v8（备份 `.bak_v9`）。

## 2026-12-19 凌晨 实跑 235550（3 分钟，6 竿 5 条）
- 录像 = 日志 + 2.25 s。**录制器两个 bug 已修**（备份 `record.py.bak_mark`）：① F10 只改 meta 的 success，不记时间 → 现在 input.jsonl 写 `{"type":"mark","key":"F10","t":...}`；② 显卡直通录像每帧 pts 都是 0（ddagrab 帧带自己的 time_base），按时间 seek 会失效、只能按帧号解码（分析脚本按 frames.csv 帧号取帧）→ 现在帧 time_base 设为 1/fps，自测 60 帧时间 0～1.967 s 正确。
- **漏鱼根因：冷却期**。收竿/跳过远鱼/取消后 patrol_cool 6～18 步内所有找鱼结果都被丢掉；本局 4 条 0.76～0.81 的近鱼（y 0.25～0.39）就这样走过去；212858 有 25 次、023623 有 7 次、005756 有 13 次（抽看 16 张全是真鱼）。修法：冷却期内 conf≥0.65、y≥`--cool-near-y`(0.22) 且离刚「太远跳过」的鱼 >0.12 的照样锁定，远处的仍被冷却挡住。退回：`--cool-near-y 1`。备份 `auto_fish.py.bak_cool`。
- 抛竿偏差：本局第 3 竿瞄准圈落在鱼左侧约 0.05～0.08（放竿门槛 0.05）。历史全部日志按放竿误差分组的钓上率没有规律（<0.02 32%，0.02～0.035 19%，0.035～0.05 27%，≥0.05 39%），所以没改门槛。
- 码头：卡住检测没触发是对的（人一直在动，sim 0.55～0.75），是贴着码头侧面/坡道慢慢蹭过去（约 10 s），收鱼后左转又回到码头边蹭了约 6 s。属巡岛头对码头的走法，根治要再补码头绕行示范。

## 2026-12-18 晚 实跑 212858（40 分钟、36 竿、弹窗计 28 条）分析与修复

录像 `autobase/20261218_212858`，日志 `autofish_20261218_212825`，录像时间 = 日志时间 − 28.10 s。
- **卡在码头侧面 20 分钟（日志 523～1733 s 一竿没抛）**：角色顶着码头侧面一直按 W，原「整帧 2 s 平均像素差 < 9.5」从未触发（海浪/NPC 让差值保持在 11～18）。修法：巡岛每步已算的 DINOv2 巡岛格（224×168，与巡岛头同一份特征）存 11 步，`2 s 前后逐格余弦相似度均值 ≥ --stuck-sim (0.80)` 也算「没动」，与像素差取或，其余（连续 10 步、pdx 选右转/左绕）不变。三局整局重放：本局卡住段开始后 26 s 触发；三局正常巡岛 0 次误触发（触发的都是真的不动：码头上、或拉鱼结束判定后人还在收鱼）。日志新增 `sim`。退回：`--stuck-sim 0`。
- **结尾对空水抛竿**：「抛竿期间鱼游走了 / 瞄准圈够不到 / 瞄准超时」三处取消抛竿都是「松开左键（= 甩竿）→ 0.45 s 后点一下收线」；录像实测松手后约 1.4 s 线才落水，飞行中的点击无效，本局 4 次取消线全部留在水里，之后巡岛按 W 走不动又触发十几次脱困。修法：`--cancel-land-s 1.8`（等线落水再点收线）。竿状态头在线留在水里时仍判 retracted（221/221 步），不能用来兜底。
- **漏看小鱼**：巡岛时 0.2～0.52 的弱峰里有真鱼（0.37～0.50）也有界面/海胆误报，不能调阈值。用 v4 热力图在本局做跟踪，「最高没到 0.8 的轨迹」149 条逐条看图核对：真鱼 107 → 整条轨迹作正例（+411 鱼点），海胆/螃蟹/界面/浮漂/空水 22 → 难负例（75 帧，`fishhr_labels.json` 新键 `hard`，`select_steps` 必选），其余 20 条（被拉出水的鱼等）忽略。自动标签原样保存在 `fishhr_labels_auto.json`。`fish_hr.py` 备份 `.bak_v5`。训练：v4 起步，`fish_hr images` 重建 25 段训练图后 `fish_hr train <.dirs_fishhr> <205733> <212858> --aug --epochs 6 --init models/fish_head_hr_v4.pt --lr 3e-4 --aug-p 0.6 --out models/fish_head_hr_v5.pt`（13196 帧，约 12 分钟）。考卷（48 条）：0.3 档 v4 45 fp2 → v5 48 fp2；0.45 档 45 fp0 → 47 fp1（雪夜 1 处）；0.65 档 40 → 43 fp0（雪夜 8 → 12，黄昏 6 → 5）。未参与训练的 023623 整局 1117 个巡岛步：v5 ≥0.65 新增 3 处（放大看都是远处淡鱼影），v4 ≥0.65 而 v5 <0.45 的 0 处。**面板已换 v5**（server.py 备份 `.bak_v5`；退回改回 `fish_head_hr_v4.pt`）。
- 录制器：第 2 段起 ddagrab 启动失败退回 dxcam（ArgumentError 22），原因是上一段的 filter graph 没释放；`GpuCapture.close()` 现在一并释放 graph 并 gc，同进程连录 3 段都走显卡直通。
- auto_fish.py 备份：`.bak_cancel`（取消抛竿改前）、`.bak_stuck`（卡住检测改前）。

## 2026-12-18 夜间改动（先读；均有备份，可一键退回）

- **计数 = 鱼名弹窗头 `models/catch_head.pt`（面板默认 `--catch-head`）**。钓上时画面左侧必弹「图标 + 鱼名」（图标底色随稀有度变：米色/灰/紫/蓝）。标注：三局实跑录像（005756/015928/023623）拉鱼段 + 结束后 4 s，按「白字像素 (min RGB>215, 行 820:960 列 120:520) >300 连续 4～6 步、且图标圈非纯背景」取候选，逐个看缩略图核对（人物白衬衫/鱼线的白色误报都是 1～2 步或 7～12 步，被排除，作难负例），得 35/14/21 个弹窗 → `catch_lab.npy`（1 弹窗 / 0 无 / −1 弹窗前后 1 步不确定）。`train_line --task catch`（DINOv2 高清格，同 eat 头）。留出 023623：21/21 个弹窗检出、0 误报；按日志重放计数逻辑三局都与人工完全一致（35/14/21）。接法只改**计数**、不改动作：CatchJudge 仍决定「钓上→左转回海岸」；弹窗头在拉鱼 ≥4 步后以及离开拉鱼 4 s 内每步看，连续 2 步 ≥0.5 记 1 条，每竿最多 1 条。日志新增 `p_pop`、`casts`、`catches`。退回：去掉面板里的 `--catch-head`。
- **面板重构**（`tools/panel/index.html`，备份 `.bak_ui`；server.py 备份 `.bak_ui`）：顶部两块大状态（自动钓鱼 运行中/已暂停/未启动；录像 录制中/待命/未启动），本局统计（钓上、抛竿、成功率、每 10 分钟、运行时间不含 F8 暂停、最近 12 竿、各模式时间占比、脱困/红线连点次数、步间隔），历史各局表。去掉了日志区、控制台输出和端到端 play 卡片（play 仍在 server.py 里，`--dev` 才显示）。统计来自 auto_fish 日志新增的 casts/catches 字段，所以旧日志不进历史表。
- **auto_fish 显卡预处理（默认 `--gpu-prep`，`--no-gpu-prep` 退回 CPU）**：`agent/gpu_prep.py`。整帧每步只上传一次显卡，256 全局/256 裁剪/896×504 高清/448×336 找鱼/224×168 巡岛 五种缩放、红线颜色通道都在显卡上算，V-JEPA 16 帧缓存留在显卡、特征不再拷回内存。**与 cv2 逐像素一致**：INTER_AREA 的 float32 权重直接从 cv2 读出（单位矩阵 resize），按 cv2 相同顺序累加（先每行横向、再纵向）、同样四舍六入五成双，40 帧×6 种缩放 0 个像素不同；颜色通道整数运算，完全一致。预处理每步 CPU 约 36 ms → 显卡约 14 ms（含上传）。**整链复核**：023623 实跑录像 800 步（巡岛/对准/抛竿/拉鱼都有），新旧两条路径跑全部模型（高清找鱼、旧找鱼、瞄准圈、巡岛转向、没体力、咬钩、竿状态头、红线、V-JEPA 拉鱼策略/裁判/竿状态），所有输出差值 0.0000、阈值翻转 0、峰值位置移动 0。备份：auto_fish.py.bak_gpu、encoder.py.bak_gpu、vision_nav.py.bak_gpu（encoder/vision_nav 只是多接受 torch 张量输入，numpy 输入行为不变）。
- **录制器显卡直通（默认 `--capture gpu`，`--capture dxcam` 退回）**：`recorder/record.py` 新 `GpuCapture`：ffmpeg ddagrab（D3D11 桌面复制）直接把显卡纹理交给 h264_nvenc，颜色转换也在 NVENC 里做，画面不经过内存。实测 2560×1600@30：录制进程 CPU 177%（1.8 个核）→ 6%；帧数 300 vs 299/10 s；解码后平均颜色差 <0.5；与 dxcam 截图逐像素对齐（偏移 0,0）；与另一个进程（auto_fish）的 dxcam 同时运行没问题。注意：同一进程里不能同时开 dxcam 和 ddagrab（录制器只在 ddagrab 启动失败时才建 dxcam）。帧时间戳仍是「收到帧那一刻」的 perf_counter_ns；ddagrab 自身的帧间隔不如 dxcam 均匀（中位 31 ms，p95 47 ms），按 frames.csv 真实时间对齐不受影响。meta.json 新字段 `capture`。备份 record.py.bak_gpu。面板里退回：server.py `RECORDER_CAPTURE = "dxcam"`。
- **V-JEPA 2 加速 = CUDA Graph（默认 `--cuda-graph`，`--no-cuda-graph` 退回；需 `--gpu-prep`）**：`Encoder.cuda_graph`，把 ViT 前向录成一张 CUDA 图重放，内核和原来完全一样，只省掉 CPU 逐个发内核的开销（原 158 ms 里 GPU 只算了 75 ms）。启动时先录（约 1 s）。实跑录像 800 步：拉鱼策略/裁判/竿状态所有输出差值 0；每步 168 → 78 ms。
- **TensorRT 试过、不用**：已装 torch-tensorrt 2.11.0+cu128 / TensorRT 10.15（torch 仍是 2.11.0+cu128，未变）。SDPA 注意力转不了，改 eager 后能编：38～58 ms，但三种编法（FP16、FP32 累加、LayerNorm 走 FP32）整模型输出都偏约 10%（单层只差 0.2%，24 层累积），800 步里长按判断改了 10 次、裁判 1 次、竿状态 7 次 → 不满足「结果不变」。引擎文件已删；脚本思路：torch_tensorrt.compile(ir="dynamo", use_explicit_typing=True)，模型需 set_attn_implementation("eager")。

## 2026-12-18 实跑发现（先读）

- **计数**：竿收回后原来 0.4 s 就判没钓到走人；已改为真拉过鱼后停手最多 12 步等裁判（`--settle-steps`）。
- **裁判仍漏一半**：30 分钟局 38 竿程序计 17 条，按画面左侧弹出的鱼名提示逐竿核对，实际约 35 条（只有第 5、27、31 竿确定没钓上）。CatchJudge 漏看，计数偏低但行为不受影响（两条路径都转回海岸）。根治方向：用「鱼名弹窗」做标签重训裁判（弹窗在画面 x 0–0.2、y 0.5–0.6）。
- **红线头 col13（已接入面板，需重开面板黑窗口）**：015928 第 10 竿大鱼把镜头拉成海平线视角，粉红细线 327.6 s 变红、328.3 s 断线，col12 只给 0.07→0.44→0.59，晚 2～3 步。颜色通道其实很清楚（红 ≥150，背景/橙线 ≤135）。实跑录像的点击不是真值，所以给 autobase/20261218_005756 的拉鱼步按颜色通道打标签（`line_label.npy`：1 红 / 0 非红，抽帧肉眼核对过；`train_line.load_set` 遇到此文件就用它），加进原 14 段（`logs/.dirs_line`）重训 12 轮取最后一轮 → `models/line_head_col13.pt`。验收：人手验证集 召回 77→76/81、误连点 21→16；留出实跑 015928 召回 30→33/34、误报 1/348 不变，第 10 竿首个红线步 0.14→0.55、之后 0.97；220139 失败段 0.77～0.84→0.98～0.99。退回：server.py `LINE_MODEL` 改回 col12（备份 server.py.bak_col12、train_line.py.bak_v2）。
- **码头**：015928 最后走上码头斜坡、被栏杆挡住，在码头上来回「后退左绕」卡死。已请用户补录码头绕行 / 从码头下来的示范，用于巡岛 v8。
- **巡岛 v8（默认，待实跑）**：v7 数据 + 5 段码头示范（021616/021644/021706 绕码头，021727/021752 从码头下来），同样从 v5 微调。卡码头考卷（015928 日志 486～523 s，92 帧）：v5/v7 在码头上大多往右顶栏杆（右转>60 占 53%/66%），v8 平均 −40、右转 1%，往回走向斜坡。留出码头示范 corr：021644 0.53/0.61→0.64，021752 0.55/0.60→0.73。内陆卡悬崖画面与 v7 相同（平均 +25）。**风险**：正常海岸画面平均转向 v5 −20 / v7 −25 / v8 −37，更偏左（离海）；实跑若更常走进内陆就退回 v7（改 auto_fish `--patrol-head` 默认）。
- 录像↔日志对齐：用 input.jsonl 左键按下与日志 buttons 起点对齐，本局 video = log + 15.25 s。

## 0.0 2026-12-17 夜（家里 RTX 3090）更新
- **用户偏好（家里 3090）：训练 / 提特征等 GPU 任务直接跑，不用等游戏关掉，不影响他玩。**
- 环境：.venv 重建（Python 3.11，torch 2.11+cu128，RTX 3090 可用）。
- **高清竿状态头 `models/rod_head.pt` 已训完并接入**：auto_fish 新参数 `--rod-head`（需同时给 `--rod-model`，只替换竿状态输出，咬钩仍走 `--bite-head`），面板默认版已加上。离线验证（均未参与训练）：夜里 `autobase/20261217_185212` 两竿浮漂在水里的 36 步，新 35 判「等待」、0 判收回（旧 bite_rod 29 步、2 步判收回，且第 1 竿中途 4 步误判「拉鱼」）；白天 4 局（182218/183243/174529/173012）合计：在水里却判收回 49/1179（旧 61），拉鱼漏判 54/603（旧 56），收回却判在水里 232（旧 240）。新模型更常把「收回」判成「瞄准」，auto_fish 里两者等价，无影响。
- **找鱼头第二版 `models/fish_head_hr_v2.pt` 已接入面板默认**（v1 `fish_head_hr.pt` 保留）。做法（改标签，不改阈值）：训练集加傍晚人手示范 `autobase/20261217_183822`；标签改为「旧找鱼头轨迹 ∪ v1 高清找鱼头轨迹」（新子命令 `python -m agent.fish_hr heat <dirs> --model models/fish_head_hr.pt` 生成 `fishhr_heat.npy`，`labels` 自动合并）——v1 在角色旁边/半挡住的近处鱼上虽然只有 0.2～0.45，但能连进高置信度轨迹，于是这些点成了正例，而不再被当成背景。考卷（`data/fish_eval_set.json`，不参与训练）：

  | 阈值 | 旧找鱼头 | v1 | v2 |
  |---|---|---|---|
  | 0.3 | 14/23（近 4/8 中 7/11 远 3/4） | 21/23（近 6/8 中 11/11 远 4/4） | **22/23（近 7/8 中 11/11 远 4/4）** |
  | 0.45 | 14/23 | 19/23（近 4/8） | **20/23（近 5/8）** |
  | 0.65 | 12/23 | 18/23（近 4/8 远 3/4） | **20/23（近 5/8 远 4/4）** |
  误报全为 0。近处 8 条鱼的置信度：0.45→0.67、0.23→0.43、0.71→0.90、0.15→0.25 等，多数明显上升；仍最难的是被角色身体挡住大半的鱼（183243 第 361 帧 0.25）。
- 抛竿点做标签的想法试过后放弃：瞄准时镜头会切换到抛竿视角，瞄准圈坐标对不上巡岛画面，只对瞄准阶段有用。
- `tools/eval_fishfinder.py` 现在自动从录像解出考卷图片到 `data/fish_eval_cache/`，不用再改路径。
- `agent/auto_fish.py --help` 原来因帮助文字里的 `%` 崩溃，已修。
- 训练缓存 `fishhr_grid.npy`（13 GB）与 `rod_grid.npy`（13 GB）已删，可按下方命令重建。
- 3090 实测单步延迟：DINOv2 高清 896×504 + 找鱼头 + 竿状态头 18 ms；旧 448×336 DINOv2 18 ms；V-JEPA 2 双流 1 个片段 147 ms（拉鱼阶段 5 Hz 预算 200 ms 内）。提特征时 GPU 占用约 28%，瓶颈是视频解码，加大 batch 没有用。
- 面板默认命令（等价）：
```
.\.venv\Scripts\python -m agent.auto_fish --window "星布谷地" --rod-model models\bite_rod.pt --line-model models\line_head.pt --min-fish-y 0.31 --release-dist 0.05 --bite-head models\bite_head.pt --rod-head models\rod_head.pt --eat-head models\eat_head.pt --fish-hr models\fish_head_hr_v2.pt --aim-gain-x 2400 --aim-gain-y 2300 --aim-cap-x 650 --aim-cap-y 500 --release-steps 2
```
- **待用户实跑**：新竿状态头 + 找鱼 v2 只做了离线验证，实跑钓上数不低于之前（最好一局 13.3 条/10 分钟）才算数；变差就在 `tools/panel/server.py` 去掉 `--rod-head` / 把 `fish_head_hr_v2.pt` 改回 `fish_head_hr.pt`。

### 0.0.1 雪夜天气（沐雪季）找鱼：v3 试验，未接入
- 实跑录像 `autobase/20261217_205518`：夜里蓝调光 + 飘雪，鱼影与深蓝海水对比度很低，角色旁的近处鱼漏得最多。
- 考卷扩充为 4 类（`data/fish_eval_set.json` 加了 `cond` 字段，原版备份 `fish_eval_set_v1_backup.json`）：day 17 条鱼、dusk 6、night 8（185212，不参与训练）、snow_night 15（205518，整段留作考卷，不参与训练）。`tools/eval_fishfinder.py --new A --new B ...` 按类别 × 近中远输出。
- 新训练方式：`python -m agent.fish_hr images <dirs>`（缓存 896×504 原图，约 12 GB，用完已删，4 分钟可重建）+ `train --aug`（每步随机改亮度/对比度/伽马/色调/饱和度/色相/雾/雪点/噪点/模糊，见 `agent/photo_aug.py`，再在线过 DINOv2）。`--init` 可从旧头微调。
- 结果（命中/鱼数，误报处数）：

  | 阈值 | v2（现役） | v3（从头+增强） | v3b（v2 微调+增强） |
  |---|---|---|---|
  | 0.3 | 40/46，雪夜 10/15，fp1 | 43/46，雪夜 12/15，fp3 | 43/46，雪夜 12/15，fp1 |
  | 0.45 | 37/46，雪夜 9/15，fp1 | 41/46，雪夜 10/15，fp1 | 40/46，雪夜 9/15，fp1 |
  | 0.65 | 34/46，雪夜 6/15 | 31/46，雪夜 2/15 | 32/46，雪夜 4/15 |
  v3b 在 0.3/0.45 各类都不比 v2 差、误报不增，但 0.65 档雪夜变差（置信度被增强压低），不满足「每类都更好」，**未接入**，权重保留。
- 根本办法是补数据：需要雪天（及其他天气）的人手钓鱼示范录像，加进训练（标签自动生成），雪夜考卷继续只用 205518。
- 其他高清头若加同样增强需注意：红线头（`line_head`）和咬钩头（`bite_head`）靠颜色（红线 / 黄色音符）判断，色相/色调增强会抹掉判断依据，只能用亮度/雾/噪点；没力气提示（`eat_head`）是文字，全套增强都安全；竿状态头（`rod_head`）看浮漂形状，可以用。

### 0.0.3 红线连点：加细线颜色输入（line_head_col12.pt，已接入面板）
- 问题：雪天实跑 220139 第 2 条鱼，红线出现后学习版连点头只给 0.40～0.44（<0.50 开始连点线），第 3 步才连点，鱼跑了。只加雪夜/黄昏数据重训（line_head_v2.pt）无改善 → 不采用。
- 根因：DINOv2 训练时用了颜色扰动，补丁特征对颜色不敏感；远处 1 px 细红线几乎不改变特征。
- 修法：`agent/train_line.py color_grid()`：896×504 ROI 上 红度 R-max(G,B)、黄度 min(R,G)-B，各做 5×5 白顶帽（留细线、去头发这种大块），按 14 px 补丁取最大 → [2,36,64]，作为 LineHead 额外输入（`col=2`）。extract 同时写 `line_col.npy`；`train --color [--last]`；auto_fish 的 `hr_col()` 自动给带颜色的头。实测红线 ≥136，白/黄线 ≤64。CPU 5 ms/帧。
- 训练：dirs16 + 183822 + 205733，12 轮取最后一轮。
- 对比（验证段 436 步/81 连点；失败段 220139 步 210～213 红线）：旧 line_head 召回 77、误连点 13（离人连点 >2 步的 5）、失败段 0.40～0.44；col12 召回 77、误连点 21（远的 7，多出的是橙黄线时）、失败段 0.77～0.84，白线帧 0.01～0.04；红线出现后反应步数 13 次中 12 次当步、1 次晚 1 步。
- 退回：`tools/panel/server.py` 的 `LINE_MODEL` 改回 `line_head.pt`。代码改动前备份：`agent/train_line.py.bak_v1`、`agent/auto_fish.py.bak_line`（新代码对旧模型兼容）。

### 0.0.2 找鱼 v4（加雪夜人手示范 205733）：待用户决定是否实跑
- 训练：v2 + 光照增强微调 6 轮，训练集加 `autobase/20261217_205733`（雪夜人手钓鱼 190 s，10 竿；标签用 v2 热力图自训练，143 帧有鱼，3 倍采样）。命令见 `C:` 临时脚本等价：`fish_hr images <dirs>` → `fish_hr train <dirs> <205733 ×2> --aug --epochs 6 --init models/fish_head_hr_v2.pt --lr 3e-4 --aug-p 0.6`。
- 考卷修正：夜里 185212 第 0、8 步其实各有一条远处的鱼（原先标成无鱼/忽略），已改正，夜里现为 10 条鱼。
- 结果（命中/48 条，误报）：0.3：v2 42 fp0 / v4 45 fp2；0.45：v2 39 / v4 45，fp 都 0；0.65：v2 34 / v4 40，fp 都 0。四类天气在 0.45、0.65 两档 v4 都 ≥ v2（雪夜 0.45：9→12，0.65：6→8）。唯一退步：0.3 档黄昏有 2 处误报在角色头发上（0.32、0.34），只会触发巡岛「刹车确认」，到不了锁定（锁定要 ≥0.65 或两帧 ≥0.36 且最高 ≥0.45）。
- 注意：雪夜考卷 205518 与训练用 205733 同一晚、紧挨着录，雪夜成绩偏乐观；需要另一天的雪天录像做考卷。
- 状态：`models/fish_head_hr_v4.pt` 已存，**用户 2026-12-17 选择换 v4 实跑，面板已改为 v4**（v2 文件保留，退回只需改回）（改 `tools/panel/server.py` 里 `fish_head_hr_v2.pt` → `fish_head_hr_v4.pt`）。

## 0. 2026-12-17 晚：最新状态（从 auto_fish 逐块替换为学习模型）

### 0.1 路线与规矩（用户定的）
- 端到端策略（`agent/train_seq.py` → `models/policy_e2e*.pt`）一条鱼没钓上过，**已搁置**。现在的路线是：**以能钓上鱼的 auto_fish 为起点，每次只把一块手写逻辑换成学出来的模型，换完必须用户实跑、钓上数不低于原版才算数；比原版差就退回。**
- **不靠调阈值修问题**，要改模型本身（数据 / 输入分辨率 / 结构）；只有真正的逻辑漏洞才改代码。
- 每次改动都先离线验证（用没参与训练的录像），再请用户实跑；实跑后对照日志 + 录像逐帧找原因。

### 0.2 一键使用：控制面板（推荐）
- 双击项目根目录 `start_panel.bat` → 一次 UAC → 浏览器打开 http://127.0.0.1:8790（代码在 `tools/panel/`）。
- auto_fish 卡片「版本」三选一：**学习版咬钩 + 红线连点（默认，最新）** / 学习版咬钩 / 原版。卡片标题处大字显示实际运行的版本，下方灰字是完整命令。
- 「录制 + auto_fish」一键同时启动；游戏里 F9 录制开始/停止、F8 auto_fish 开始/暂停；「全部停止并释放显存」会结束整个进程树并确认显存释放。改了代码 / 模型后点「启动」即热更新（卡片提示「代码已更新，需重启」）。**改了 `tools/panel/server.py` 本身则要关掉面板黑窗口重开。**
- 录制任务名：auto_fish 测试用 `autobase`（默认）；人手示范用 `fishing`；沿海岸走用 `coast`。
- 手动命令（等价于面板默认的学习版）：
```
.\.venv\Scripts\python -m agent.auto_fish --window "星布谷地" --rod-model models\bite_rod.pt --line-model models\line_head.pt --min-fish-y 0.31 --release-dist 0.05 --bite-head models\bite_head.pt --eat-head models\eat_head.pt --fish-hr models\fish_head_hr.pt --aim-gain-x 2400 --aim-gain-y 2300 --aim-cap-x 650 --aim-cap-y 500 --release-steps 2
```
（不加这些参数 = 原版行为，完全不变，方便 A/B。）

### 0.3 学习版各块（auto_fish 的哪一块 → 用什么模型 / 参数 → 依据）
多数新头共用同一份「高清整屏」输入：整帧裁掉底部 HUD（ROI 0,0,1,0.86）缩到 896×504 → 冻结 DINOv2-small → 64×36 patch 网格；auto_fish 每步只算一次（`hr_grid()` 缓存），各头共享。训练/提特征脚本统一在 `agent/train_line.py`（`--task line|bite|eat|rod`）。

| 块 | 学习版 | 文件 / 参数 | 依据与成绩 |
|---|---|---|---|
| 找鱼（巡岛/贴岸） | 高清整屏找鱼头 | `agent/fish_hr.py`，`models/fish_head_hr.pt`，`--fish-hr` | 考卷 23 条鱼：旧 14/23（近 4/8）→ 新 21/23（近 6/8、中 11/11、远 4/4），误报 0。标签 = 旧找鱼头高置信度锁定的鱼沿时间追踪补全（22 段录像约 7.5k 帧）。 |
| 咬钩起竿 | 高清咬钩头 | `models/bite_head.pt`，`--bite-head`（需同时给 `--rod-model`），门槛 0.9 | 看得到黄色音符 / 按钮变黄。浅滩录像：真咬钩 1.00，轻碰 0.39～0.46，原版 3 次误起竿处 0.1～0.6。 |
| 竿状态（等待/拉鱼/已收回/瞄准） | V-JEPA 竿状态模型 | `agent/train_bite.py`，`models/bite_rod.pt`，`--rod-model` | 竿收回（或瞄准圈出现）3 步里 2 步 → 停止乱点、交回巡岛；真拉鱼后交回时先转回海岸（修过的漏洞）。**夜里会把「等待」误认成「已收回」**，见 0.5。 |
| 拉鱼：连点 vs 长按 | 高清红线头 + 竿状态 | `models/line_head.pt`，`--line-model`（开始 0.5 / 停止 0.4） | 拉鱼中（竿状态=拉鱼）非红线一律长按，红线连点；大鱼上限 60 s。离线：4 次红线 15 步认出 14，白线 0 误报。 |
| 瞄准拖动 | 拟合用户 111 次抛竿 | `--aim-gain-x 2400 --aim-gain-y 2300 --aim-cap-x 650 --aim-cap-y 500 --release-steps 2 --release-dist 0.05` | 原版增益 5800/4800 是用户的 2～2.4 倍，会过冲；瞄准圈盖住鱼时视为「被挡住」不取消。 |
| 鱼太远 | 用户抛竿统计 | `--min-fish-y 0.31` | 用户 111 次抛竿里鱼的 y 从没小于 0.31（瞄准圈最远 y≈0.31）。 |
| 没体力 → 按 Z | 高清「没力气」提示头 | `models/eat_head.pt`，`--eat-head` | 认屏幕上方「没有力气时无法使用工具…」提示；测试段 28/28，空帧 0 误报。贴岸/抛竿时每步查，其余每 5 步查。 |
| 巡岛转向 | PatrolHead v7（2026-12-18 上线待实跑） | `models/patrol_head_dino_v7.pt`（v5 = `patrol_head_dino.pt` 保留） | 2026-12-18 30 分钟实跑第 20.5 分钟在宽沙嘴连续左转走上草地，之后 9.5 分钟顶悬崖（v5 在内陆输出≈0）。补 7 段人手「内陆/悬崖→回海边」示范（autobase/20261218_0134xx、014326、014353；014258 视频尾缺帧未用），从 v5 微调（新数据×3 权重）。离线：留出示范 corr 0.73/0.21→0.80/0.78，方向一致 0.82/0.48→0.95/0.94；卡悬崖画面平均转向 +6→+25；正常海岸画面 −20→−25（v6 是 +20，已淘汰）。实跑变差就把 `--patrol-head` 默认改回 v5。脚本：scratchpad train_v7.py / eval_patrol.py / coast_eval.py 的逻辑同 `tools/finetune_patrol.py`。 |
| 钓上判定 | 仍用原版 CatchJudge | — | 傍晚 / 新海岸常认不出（统计会少算钓上的鱼，不影响钓鱼本身）。 |

### 0.4 评测工具
- `tools/eval_autofish.py [日志...]`：按 auto_fish 日志统计发现鱼 / 落竿 / 中止 / 咬钩 / 钓上 / 条每 10 分钟 / 卡住。
- `tools/eval_fishfinder.py [--new models/fish_head_hr.pt]`：在人工标注考卷 `data/fish_eval_set.json`（18:05 + 18:32 两局共 67 帧、23 条鱼，按近/中/远）上比较找鱼头。考卷图片缓存在临时目录，换电脑后需重新从录像解出（见脚本里的 meta：录像名 + 帧号）。
- 实跑日志 `logs/autofish_*.jsonl` 每步记录了 mode、fish_conf、p_bite、rod、p_line、p_eat、按键；录像与日志用左键按下时刻对齐（误差 <5 ms）。
- 今天最好的一局：`autofish_20261217_182212`，6 竿钓 5 条，13.3 条/10 分钟。

### 0.5 已知问题 & 下一步（按优先级）
1. **竿状态模型夜里认错**（`autofish_20261217_185205` 第 1 竿：浮漂在水里却判「已收回」，3 秒就放弃，之后真咬钩没人起竿）。正在做：竿状态改成高清整屏头 `models/rod_head.pt`（`agent/train_line.py --task rod`，训练数据加了傍晚手动录像 `autobase/20261217_183822`）。离线验证要求：185212 那一竿全程判「等待」，白天不变差；通过后在 auto_fish 里替换 `--rod-model` 的状态输出（尚未接入）。
2. **找鱼头第二版**：把傍晚手动钓鱼 `data/recordings/autobase/20261217_183822`（用户示范，不是 auto_fish 测试）加进训练；用户每次抛竿瞄准处可作可靠「有鱼」标签，重点补被角色挡住的近处鱼（现在近处 6/8）。训练完删掉 `fishhr_grid.npy` 缓存（约 11 GB）。
3. 红线第 1 帧偏慢（第 1 步概率常只有 0.3～0.45）：用今天几局人工逐帧标好的红/白线画面重训红线头。
4. 钓上判定 CatchJudge 换高清版（傍晚 / 新海岸认不出）。
5. 巡岛：需要更多海岸录像，重做后先离线比转向偏差再实跑。
6. 「这里能不能抛到这条鱼」：用抛竿后瞄准圈是否出现做自动标签。
7. 取消抛竿时补点的左键偶尔会变成一次误抛，待观察。

### 0.6 换电脑：环境与需要重新生成的东西
- 重装环境（Python 3.11，NVIDIA 显卡）：
```
cd <项目目录>
py -3.11 -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\pip install -r requirements-agent.txt
.\.venv\Scripts\python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```
  首次运行会自动从 Hugging Face 下载 V-JEPA 2 ViT-L 和 DINOv2-small 权重到 `models/`（压缩包里已带 models，一般不用再下）。
- 压缩包不含训练缓存（全部可由录像重建），只有重训时才需要：
  - 5 Hz 步与动作：`python -m dataset.build <录像目录> --hz 5 --size 256`（加 `--no-frames` 只算动作）
  - V-JEPA 特征：`python -m agent.extract <processed> --grid 8 --dual`（竿状态 / 旧端到端用）
  - 旧找鱼头热力图：`python -m agent.extract_fish <processed...>`
  - 高清头特征：`python -m agent.train_line extract <processed...> --task line|bite|eat|rod`；新找鱼头：`python -m agent.fish_hr labels|extract|train <processed...>`
  - 训练用的 16 段人手录像列表：`logs/.dirs16`；找鱼头训练列表：`logs/.dirs_fishhr`；竿状态：`logs/.dirs_rod`。
- **回家后先做的两件事（命令，项目根目录、管理员 PowerShell，设好 `$env:PYTHONUTF8=1`）**：
  1. 高清竿状态头（今天训练中途为了打包停掉了，尚未训完、未接入）：
```
# 准备 5 Hz 动作（每段录像一次）
foreach ($d in Get-Content logs\.dirs_rod) { .\.venv\Scripts\python -m dataset.build ($d -replace '\\processed_5hz_256$','' -replace '/processed_5hz_256$','') --hz 5 --size 256 --no-frames }
.\.venv\Scripts\python -m agent.train_line extract (Get-Content logs\.dirs_rod) --task rod
.\.venv\Scripts\python -m agent.train_line train (Get-Content logs\.dirs_rod) --task rod --epochs 20 --out models\rod_head.pt
```
     验证：用 `autobase/20261217_185212`（夜里，第 1 竿浮漂在水里约 3 秒）必须全程判「waiting」，再用白天几局确认不变差；通过后在 `agent/auto_fish.py` 里加一个 `--rod-head`，用它的 4 类输出替换 `rod_state`（共享 `hr_grid()`）。
  2. 找鱼头第二版：在 `logs\.dirs_fishhr` 里加上 `data/recordings/autobase/20261217_183822/processed_5hz_256`（傍晚人手示范），再
```
.\.venv\Scripts\python -m agent.extract_fish (Get-Content logs\.dirs_fishhr)
.\.venv\Scripts\python -m agent.fish_hr labels (Get-Content logs\.dirs_fishhr)
.\.venv\Scripts\python -m agent.fish_hr extract (Get-Content logs\.dirs_fishhr)
.\.venv\Scripts\python -m agent.fish_hr train (Get-Content logs\.dirs_fishhr) --out models\fish_head_hr_v2.pt
.\.venv\Scripts\python tools\eval_fishfinder.py --new models\fish_head_hr_v2.pt
```
     （`eval_fishfinder.py` 的考卷图片原本缓存在本机临时目录，换电脑需按 `data/fish_eval_set.json` 里的录像名 + 帧号从 video.mp4 重新解出，并把脚本里的 `S` 路径改到新位置。）比 v1（21/23，误报 0）更好再换进面板。
- 录像画质：录制器已从 cq 19 改为 cq 23（`recorder/record.py`），新录像约小 40%。
- 归档：`test/` 和上午 5 段旧 auto_fish 测试录像在 `E:\GithubSpace\jepa-game-agent_archive\`（不在压缩包里）。

---

---

## 1. 当前进度总览（已经跑通什么）

项目已经从「单点试玩 1 条鱼」推进到 **「逆时针绕岛巡航 → 宽视野发现真鱼 → 贴岸停稳 → 闭环拖动白色瞄准圈压鱼抛竿 → V-JEPA 2 等咬钩 + 白线长按 / 红线连点拉鱼 → 裁判确认上鱼 → 视角自动修平并继续巡岛」** 的完整闭环。

- **主入口**：`python -m agent.auto_fish --window "星布谷地"`（必须在**管理员 PowerShell** 运行）。
- **最近实测成绩**：
  - `logs/autofish_20261217_023053.jsonl`：2 分钟内 **4 竿 4 中，连续全自动钓上 4 条鱼**（含多段红线连点大鱼）。
  - `logs/autofish_20261217_025224.jsonl`：**5 竿 5 中精准压中游动鱼影**，成功绕过码头且未进岛/未下海，完整钓起 2 段红线大鱼。
- **今日最后两项已写完并离线验证通过、尚未做下一轮真机实测的升级**：
  1. **防落水误收 + 轻咬双帧提竿**（`agent/auto_fish.py`）：落水屏蔽期从 `0.8s` 延到 `2.0s`（10 步），彻底清空 V-JEPA 2 1.6s 缓存里的抛竿帧，解决落水 1 秒后误点左键把浮漂拽回来的问题；初始咬钩改为「单帧 `>= 0.70` 或连续 2 帧 `>= 0.38`」，无咬钩超时放宽到 `11s`。
  2. **红线钓完后自动压平镜头 + 巡岛垂直俯仰闭环**（`models/patrol_head_dino.pt` v5 + `agent/auto_fish.py`）：`PatrolHead` 新增零额外耗时的第 3 输出 `p_dy`（垂直俯仰相关性 `corr_y = 0.973`），正常海平线 `dy ≈ -1.5`（不抖动），视角被红线拉高时 `dy = -136.9` 自动压回海平线，且红线收尾瞬间立即先补发一次 `-460` 视角回正。

### 核心设计原则（用户明确要求，务必遵守）
1. **纯视觉、模型驱动，不写硬编码游戏规则 / 不读内存**：感知、巡航、瞄准、拉鱼、裁判全部由神经网络模型完成（DINOv2-small + V-JEPA 2 + CropCNN）。
2. **自主推进**：用户明确授权技术方案、重训、离线审计可直接执行，无需每步征求同意；每次改动代码或模型权重后，提醒用户 `Ctrl+C` 关掉旧终端再重开。
3. **Windows UAC 限制**：《星布谷地》以管理员权限运行（`elevated: True`），非管理员终端无法收发键鼠输入，因此录制（`recorder.record`）和实机运行（`agent.auto_fish` / `agent.play` / `agent.selfplay`）必须由用户在**管理员 PowerShell** 启动；AI 负责开发、训练、离线审计和日志分析。

---

## 2. 当前架构与 5 个现役核心模型

| 阶段 | 模型 / 权重文件 | 骨干与输入 | 作用与实测指标 |
|---|---|---|---|
| **巡岛 + 视角修平** | `models/patrol_head_dino.pt`（v5） | 冻结 DINOv2-small（`224×168`，top `0.09` / bot `0.88` 遮罩） | 输出 `(dx, p_a, dy)`，~30ms/步：`shifted_corr_x=0.866`, `corr_y=0.973`；逆时针贴岸中位数 `-7.6`，正对深海 `-131.7`，码头左绕 `-125.6 + A`，内陆树木 `+120..+145`，红线拉高视角 `-136.9`。 |
| **找鱼 + 抛竿实时追鱼** | `models/fish_head_dino.pt`（v4） | 冻结 DINOv2-small（`448×336` `32×24` 热力图） | 巡岛用宽视野 `(0.04, 0.12, 0.98, 0.72)`，`≥0.65` 立刻锁定、`≥0.30` 刹车歪头确认；抛竿用 `(0.10, 0.12, 0.90, 0.72)` 局部+全局实时追踪游动鱼影。验证集 `F1=0.929`，30 张空瞄准圈 0 误报，空海浪 `0.03~0.04`，真实瞄准圈+鱼影盲测 `0.72~0.99`。 |
| **白色瞄准圈定位** | `models/aim_head_dino.pt` | 与 `FishHead` 共享同一次 DINOv2 特征图（0ms 额外主干开销） | 检测白色瞄准圈 `(aim_conf, ax, ay)`，召回 `19/19 (100%)`、定位 `100%`，366 张海浪/巡岛/浮漂负样本 0 误报（`max=0.078`）。既用来判断「是否离岸太远无法抛竿」，也用来闭环拖动鼠标压中鱼影。 |
| **咬钩 + 红白线拉鱼** | `models/policy_fish_hybrid_g8.pt` | 冻结 V-JEPA 2 双流（全图 + `CROP_BOX` 8×8 `temporal="last"`）+ 可训练 256px 2帧 `CropCNN` | 负责等咬钩、提竿、白线长按 / 红线连点切换、吃体力 `Z`。实测白线 `p_rapid` 最大 `0.20`（0/166 误点），红线 `0.30~1.00`，阈值 `0.30` 触发 / `0.21` 保持；配合 `Tapper.stop_and_wait()` 消除连点与长按竞态。 |
| **上鱼裁判** | `models/catch_judge.pt` | 冻结 V-JEPA 2 双流特征 | 判断是否真正钓起鱼（验证集 **F1 = 1.000**，88/88，0 误报；`auto_fish.py` 里额外门控 `reel_act_steps >= 6` 且连续 2 帧 `> 0.75`）。 |

> 注：`models/` 目录里其他 `.pt`（如 `policy.pt`、`policy_fish.pt`、`policy_ccw_*.pt`、`fish_gate.pt`、`fish_detector.pt`、`patrol_net.pt`）均为早期迭代遗留文件，现役 `auto_fish.py` 只依赖上述 **5 个核心模型**。

---

## 3. 压缩包说明与新环境部署

本次打包提供两个压缩包（均在项目根目录下）：
1. **`jepa-game-agent_handoff_20261217.zip`**（完整交接包，约 3.6 GB）：包含全部源码、文档、标注 `data/labels/`、5 个现役 `.pt` 模型、全部 `logs/`，以及 **6 段有效原始录像**（`video.mp4`、`frames.csv`、`input.jsonl`、`meta.json`）。
2. **`jepa-game-agent_code_models_only_20261217.zip`**（轻量包，约 17 MB）：仅含全部源码、文档、标注 `data/labels/`、5 个现役 `.pt` 模型与 `logs/`，适合同机交接或快速传输。

**未打入压缩包（可自动下载或重新生成）**：
- `.venv/`（4.8 GB，新机按下方命令重建）
- `models/models--facebook--vjepa2-vitl-fpc64-256/`（6.1 GB）与 `models/models--facebook--dinov2-small/`（84 MB）：首次运行自动从 Hugging Face 下载
- `data/recordings/*/*/processed_5hz_256/`（5.9 GB）：可用 `dataset.build` + `agent.extract` 重建
- 无效旧试录 `test/20261216_202035`（空）和 `test/20261216_202111`（录到了终端窗口），**不要用于训练**

### 环境安装（Windows + Python 3.11 + NVIDIA GPU）

```powershell
cd <项目目录>
py -3.11 -m venv .venv
$env:PYTHONUTF8=1
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\pip install -r requirements-agent.txt
.venv\Scripts\python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

如需加速 Hugging Face 下载：`$env:HF_ENDPOINT='https://hf-mirror.com'`。

---

## 4. 常用命令（管理员 PowerShell）

每次打开新终端建议先设 UTF-8：
```powershell
chcp 65001 > $null; [Console]::OutputEncoding=[Text.Encoding]::UTF8; $OutputEncoding=[Text.Encoding]::UTF8
$env:PYTHONUTF8=1; $env:PYTHONIOENCODING='utf-8'
```

### 4.1 一键启动全自动绕岛钓鱼（最常用）
```powershell
cd I:\GithubSpace\jepa-game-agent
.\.venv\Scripts\python -m agent.auto_fish --window "星布谷地"
```
- 启动后默认暂停，切回游戏按 **F8** 开始/暂停，终端按 **Ctrl+C** 安全退出并松开所有键。
- 逐步日志自动写入 `logs/autofish_<时间戳>.jsonl`（含 `mode`、`fish_conf`、`fx/fy`、`tx/ty`、`aim_conf`、`ax/ay`、`p_btn`、`p_rapid`、`rapid`、`p_catch`、`keys`、`buttons`、`dx/dy`）。

### 4.2 补录人类操作视频（管理员）
```powershell
.\.venv\Scripts\python -m recorder.record --window "星布谷地" --task fishing
```
- **F9** 开始/停止录制，**F10** 标记失败，**Ctrl+C** 退出。

### 4.3 重建预处理数据与特征（如需重训 V-JEPA 2 策略）
```powershell
# 1) 转换录像为 5Hz 帧 + 局部裁图 crops.npy + 动作 actions.npz（已开启 PyAV 多线程解码）
.\.venv\Scripts\python -m dataset.build data\recordings\fishing\<时间> --hz 5 --size 256

# 2) 提取 V-JEPA 2 双流 8x8 特征（temporal="last"，消除 1.6s 时序拖影）
.\.venv\Scripts\python -m agent.extract data\recordings\fishing\<时间>\processed_5hz_256 --grid 8 --dual --temporal last

# 3) 训练纯钓鱼策略（双流 V-JEPA 2 + 256px CropCNN + 左右镜像增强）
.\.venv\Scripts\python -m agent.train <所有有效钓鱼 processed_5hz_256 目录> --grid 8 --dual --crop-cnn --mirror --keys Z --buttons left --out models\policy_fish_hybrid_g8.pt
```

---

## 5. 有效录像与标注资产清单

| 路径 | 时长 / 步数 | 内容说明 | 用途 |
|---|---|---|---|
| `data/recordings/test/20261216_202523` | 342s / 1709 步 | 顺时针绕岛钓鱼，17 条鱼 | 钓鱼训练 + 水平翻转后用于逆时针巡岛 |
| `data/recordings/fishing/20261216_221805` | 348s / 1738 步 | 顺时针绕岛钓鱼，18 条鱼 | 钓鱼训练 + 水平翻转后用于逆时针巡岛 |
| `data/recordings/fishing/20261216_225724` | 367s / 1835 步 | 逆时针绕岛钓鱼，15 条鱼（含过码头、多段红线） | 钓鱼训练/验证 + 逆时针巡岛 |
| `data/recordings/fishing/20261216_232031` | 87s / 436 步 | 内陆回海恢复 + 逆时针钓鱼 | 钓鱼训练 + 内陆右转回海样本 |
| `data/recordings/fishing/20261216_234401` | 101s / 505 步 | 纯逆时针绕岛一周（0 抛竿，路过 4 条真鱼未钓） | **仅用于巡岛训练与鱼影盲测，切勿用于抛竿负样本** |
| `data/recordings/fishing/20261216_234626` | 21.5s / 107 步 | 空水面抛竿收回示范 | 空抛取消参考（起手抛竿帧已 `focused=False` 屏蔽） |
| `data/labels/fish_roi_labels.json` | 51 条人工核验标注 | `FISH_ROI` 内精确 `(rx, ry)` 鱼影中心坐标 | `FishHead` 核心正样本 |

---

## 6. 已摸清的关键游戏物理与踩坑记录

1. **抛竿物理**：
   - 角色必须**紧贴海岸水边**才允许抛竿；站远了按左键不会出现白色瞄准圈（游戏禁止抛竿）。
   - 按住左键进入抛竿态时，**镜头会先轻微切角**（所以 `auto_fish.py` 故意在瞄准圈出现第 1 帧先稳住不松手，等视角切换完再刷新新视角下的鱼影坐标）。
   - 抛竿按住左键期间**镜头不转、只移动白色瞄准圈**；实测闭环灵敏度约为 `aim_gain_x=5800`、`aim_gain_y=4800`（满屏宽/高对应 raw counts）；瞄准圈有最大抛竿上限（屏幕 `ay ≈ 0.35`），超距需先收竿再贴岸。
2. **红白线拉鱼与竞态坑**：
   - 人类红线连点实测节奏：`down ≈ 92ms / up ≈ 68ms`（约 6.3 次/秒）。
   - **已修严重坑**：`Tapper` 线程睡眠结束补发 `left UP` 曾与主线程切回白线长按 `Hands.apply({'left'})` 竞态导致松键跑鱼；现已通过 `Tapper.stop_and_wait()` 彻底修复。
   - 红线钓完后游戏会把镜头视角拉高，人类每次都会向上拖鼠标 `-340 ~ -970`（`dy < 0`）把海平线压回正常高度；现已由 `PatrolHead v5` 的 `p_dy` + 红线后自动回正解决。
3. **音频噪音坑**：
   - 用户使用 USB 独立声卡，早期 `dxcam` 后台 30fps 连续抓屏会导致音箱电流噪音；已全部改为 5Hz 按需单帧 `cam.grab(region=..., new_frame_only=False)`，大幅降低 PCIe 抖动与噪音。
4. **人物遮罩坑**：
   - `FishHead.detect_from_grid` 里人物帽子遮罩必须在 `ry >= 0.78`（最底边），切勿扩大到 `ry >= 0.50`（否则会抹盲正前方 `fy = 0.42..0.59` 的近岸鱼影）。

---

## 7. 下一步建议（按优先级）

1. **先实测最新 `auto_fish.py` + `PatrolHead v5`**：
   - 验证今天最后改完的两项：2.0s 落水防误收 + 红线后视角自动压平，观察连续跑 5~10 分钟绕岛的稳定性和上鱼率。
2. **接入无人值守自玩自训闭环（`agent/selfplay.py`）**：
   - 目前 `agent/selfplay.py` 还是旧版 V-JEPA 2 巡岛逻辑；可以把已经验证跑通的 `auto_fish.py`（DINOv2 巡岛/找鱼/瞄准圈闭环 + V-JEPA 2 拉鱼 + CatchJudge）移植进 `selfplay.py`，自动录制高置信度上鱼片段并定期微调 `FishHead` / `policy_fish_hybrid_g8.pt`。
3. **补强复杂地形（礁石 / 浅滩）**：
   - 如果长跑中在某些特定礁石或浅滩弯道仍有卡顿，可让用户专门录一段 2 分钟纯绕岛（不抛竿）视频，按 `agent/vision_nav.py` 的 `train_patrol_head` 加入训练即可。
4. **V-JEPA 2 阶段 2（研究方案）**：
   - 长期可按 `docs/research-plan.md` 探索潜空间动作条件预测器（Action-Conditioned World Model），用于前瞻性避障和更泛化的多任务控制。

---

## 8. 文件地图

| 路径 | 说明 |
|---|---|
| `agent/auto_fish.py` | **主程序**：DINOv2 巡岛/俯仰修平/找鱼/瞄准圈闭环 + V-JEPA 2 拉鱼 + 裁判 |
| `agent/vision_nav.py` | `DinoBackbone`、`FishHead`（含 `detect_near_from_grid`）、`AimHead`（复用 `FishHead`）、`PatrolHead`（yaw+A+pitch）及训练函数 |
| `agent/encoder.py` | V-JEPA 2 编码器（支持全图 + `CROP_BOX` 双流、`temporal="last"`） |
| `agent/policy.py` | 钓鱼策略网络（V-JEPA 2 特征 + 256px 2帧 `CropCNN`） |
| `agent/train.py` | 行为克隆训练脚本（支持 `--dual`、`--crop-cnn`、`--mirror`、`--flip-dirs` 等） |
| `agent/train_judge.py` | V-JEPA 2 上鱼裁判训练与加载 |
| `agent/play.py` | `Hands`、`Mover`、`Tapper`（含 `stop_and_wait()`）及单策略试玩入口 |
| `agent/selfplay.py` | 自玩自录自训框架（待移植 `auto_fish` 管线） |
| `agent/sendinput.py` | Windows SendInput 键鼠注入 |
| `dataset/build.py` | 录像转 5Hz 帧、高分辨率 `crops.npy` 与动作标签 |
| `recorder/` | Windows 原始键鼠 + DXCam 录制器（`record.py`、`rawinput.py`、`window.py`） |
| `tools/check_sync.py` | 音画/键鼠同步校验工具 |
| `docs/HANDOFF.md` | 本交接文档 |
| `docs/research-plan.md` | 长期研究方案 |

## 2026-12-20 瞄准时跟鱼换成高分辨率模型
- 抛竿瞄准阶段原来用老的低分辨率找鱼头跟鱼。163220 录像 489 帧瞄准画面：老头在目标 0.30 内找到鱼 41%，hr v5 95%；逐帧看 hr 跟的是浮漂旁的小鱼影；瞄准圈离鱼很远时 hr 在圈上 ≥0.4 仅 2%。改为优先用 hr（`--cast-track-hr 1`，0 = 旧）。备份 `auto_fish.py.bak_casthr`。
- 同时加了沿岸侧移（`--far-probe-steps 20`），远鱼时按 W+A/D 横走最多 4 s。均未实跑。

## 2026-12-21 对话框点到窗口外 + 瞄准圈误判
- 实跑 015933（26 min，31 竿 28 条）：钓到「焕彩个体」弹对话框，对话框会放出鼠标光标，之前的转镜头把光标推到屏幕边，左键点在屏幕 (181,0) 游戏窗口外 → 游戏失焦，agent 停了 10.7 分钟（frames.csv focused 列 891.7→1535.6 s 为 0）。对话框检测本身是对的（p=1.00）。改为先 SetCursorPos 到窗口内对话框位置（宽 50%、高 86%），且仍是前台才点。备份 `auto_fish.py.bak_dlgclick`。
- 第 31 竿空抛：瞄准时 hr 在瞄准圈上闪了一帧 0.42，立即判定压中鱼放竿。改为 hr 命中需连续两帧（相距 ≤0.08）才算。最初锁定的「鱼」其实是对话框后还留在水里的上一根浮漂（巡岛找鱼头 0.48），较少见，暂未处理。
