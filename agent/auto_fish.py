"""Unified Vision-Driven Island Fishing Agent (DINOv2-small + V-JEPA 2 + CropCNN):

  - PATROL (~8 ms/step): DINOv2-small PatrolHead follows the island coast CCW (turning right
    away from beach/trees) while DINOv2-small FishHead scans wide water (x: 0.10..0.90) for
    real fish shadows at exact (fx, fy) coordinates.
  - CAST: Smoothly centers spotted fish if needed, holds left button (~0.8s) while dragging
    the aiming circle toward (fx, fy), then releases onto the fish.
  - REEL (~155 ms/step): Frozen V-JEPA 2 dual-stream + trainable 256px CropCNN fishing policy
    waits for bite, hooks, and executes white-hold <-> red-rapid tension control until V-JEPA 2
    CatchJudge confirms the catch.

Usage (Administrator PowerShell):
    python -m agent.auto_fish --window "星布谷地"
"""
import argparse
import collections
import json
import os
import signal
import time
from datetime import datetime

import cv2
import numpy as np
import torch

from recorder import window
from recorder.rawinput import RawInputListener

from . import sendinput
from .encoder import CLIP, CROP_BOX, Encoder, crop_frame
from .play import BLOCKED, VK_F8, Hands, Mover, Tapper, _decode_mouse, window_key_names
from .policy import load as load_policy
from .train_judge import load_judge
from .vision_nav import (
    FISH_H, FISH_ROI, FISH_W, PATROL_H, PATROL_W,
    DinoBackbone, extract_fish_roi, load_aim_head, load_fish_head, load_patrol_head,
)


def main():
    ap = argparse.ArgumentParser(description="DINOv2 巡岛找鱼/贴岸瞄准抛竿 + V-JEPA 2 拉鱼全自动闭环")
    ap.add_argument("--window", required=True)
    ap.add_argument("--policy", default=os.path.join("models", "policy_fish_hybrid_g8.pt"))
    ap.add_argument("--fish-head", default=os.path.join("models", "fish_head_dino.pt"))
    ap.add_argument("--aim-head", default=os.path.join("models", "aim_head_dino.pt"))
    ap.add_argument("--patrol-head", default=os.path.join("models", "patrol_head_dino_v12.pt"))  # v12 = v11 + 2 turn-back demos (022645/022713, train_v15); v11 = 9 face-sea demos with look-ahead labels (train_v13); v10 = v9 + 3 face-sea-turn-left demos x3 (004020/004043/004122); v9 = v8 + 6 dock demos (2026-12-19, weight x1); v8 = v7 + 5 dock demos; v7 = inland/cliff; v5 = patrol_head_dino.pt (2026-12-18)
    ap.add_argument("--judge", default=os.path.join("models", "catch_judge.pt"))
    ap.add_argument("--cache-dir", default="models")
    ap.add_argument("--fish-threshold", type=float, default=0.52, help="DINOv2 鱼影检测置信度阈值")
    ap.add_argument("--aim-threshold", type=float, default=0.50, help="DINOv2 白色瞄准圈检测置信度阈值")
    ap.add_argument("--aim-gain-x", type=float, default=5800.0, help="瞄准圈水平闭环拖动增益（raw counts / 满屏宽）")
    ap.add_argument("--aim-gain-y", type=float, default=4800.0, help="瞄准圈垂直闭环拖动增益（raw counts / 满屏高）")
    ap.add_argument("--button-threshold", type=float, default=0.38)
    ap.add_argument("--rapid-threshold", type=float, default=0.30)
    ap.add_argument("--key-threshold", type=float, default=0.50)
    ap.add_argument("--judge-threshold", type=float, default=0.75)
    ap.add_argument("--reaction-ms", type=int, default=150)
    ap.add_argument("--apm", type=int, default=400)
    ap.add_argument("--mouse-mode", choices=["expected", "sample", "argmax"], default="expected")
    ap.add_argument("--mouse-deadzone", type=float, default=3.0)
    ap.add_argument("--mouse-temp", type=float, default=0.0)
    ap.add_argument("--mouse-temp-aim", type=float, default=0.7)
    ap.add_argument("--mouse-scale", type=float, default=1.0)
    ap.add_argument("--patrol-dx-scale", type=float, default=0.8)
    ap.add_argument("--stuck-sim", type=float, default=0.80, help="巡岛卡住：DINOv2 巡岛网格 2 s 前后余弦相似度 ≥ 此值也算「没动」（0 = 关，只用像素差）")
    ap.add_argument("--cool-near-y", type=float, default=0.22, help="冷却期内仍可锁定的近处鱼：conf≥0.65 且 y≥此值（远处刚放弃的鱼 y 小，仍被冷却挡住）；设 1 = 冷却期全部忽略（旧行为）")
    ap.add_argument("--pitch-head", default=os.path.join("models", "pitch_head_v1.pt"), help="俯仰角模型（只用它的 dy）；空字符串 = 用巡岛模型自己的 dy")
    ap.add_argument("--dialog-head", default=os.path.join("models", "dialog_head_v1.pt"), help="游戏对话框检测（新鱼图鉴等），看到就左键点掉；空 = 关")
    ap.add_argument("--cast-track-hr", type=int, default=1, help="瞄准时用高分辨率找鱼模型跟鱼（1）；0 = 旧的低分辨率模型")
    ap.add_argument("--far-probe-steps", type=int, default=20, help="鱼稍远够不着时沿岸侧移（A/D）找更近的位置，最多几步（5 步=1 秒）；0 = 旧行为")
    ap.add_argument("--far-wait-steps", type=int, default=0, help="鱼稍远够不着时站在岸边最多等几步（5 步=1 秒）；0 = 旧行为（立刻放弃回去巡岛）")
    ap.add_argument("--cover-d", type=float, default=9.0, help="抛竿：鱼消失时瞄准圈距鱼 ≤ 此值才当作「被瞄准圈盖住」继续抛；否则当作游走（9 = 旧行为）")
    ap.add_argument("--cancel-land-s", type=float, default=1.8, help="取消抛竿：松手（=甩线）后等线落水多少秒再点收线（录像实测松手后约 1.4 s 线才落水，0.45 s 时点击无效）")
    ap.add_argument("--no-bite-s", type=float, default=11.0, help="抛竿后多少秒无咬钩自动收竿继续巡岛")
    ap.add_argument("--rod-model", default="", help="学习版咬钩：models/bite_rod.pt（咬钩检测 + 竿状态）；不填 = 原版手写起竿规则")
    ap.add_argument("--bite-head", default="", help="高清整屏咬钩头 models/bite_head.pt（看得清黄色音符/按钮）；需同时给 --rod-model，替代其中的咬钩概率")
    ap.add_argument("--fish-hr", default="", help="高清整屏找鱼头 models/fish_head_hr.pt（巡岛/贴岸找鱼用它；不填 = 原找鱼头）")
    ap.add_argument("--rod-head", default="", help="高清整屏竿状态头 models/rod_head.pt（夜里也认得浮漂）；需同时给 --rod-model，替代其中的竿状态输出")
    ap.add_argument("--gpu-prep", action=argparse.BooleanOptionalAction, default=True,
                    help="整帧只上传一次显卡，缩放/裁剪/颜色通道/V-JEPA 片段都在显卡上（--no-gpu-prep = 旧的 CPU 路径）")
    ap.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=True,
                    help="V-JEPA 2 用 CUDA Graph 重放（同样的内核、输出逐位相同，拉鱼每步约 160→75 ms）；--no-cuda-graph 退回")
    ap.add_argument("--catch-head", default="", help="鱼名弹窗检测头 models/catch_head.pt：看到钓上时左侧弹出的鱼名才计数（替代 CatchJudge）；不填 = 用 CatchJudge")
    ap.add_argument("--eat-head", default="", help="「没体力」检测头 models/eat_head.pt：看到没力气提示就按 Z 吃食物；不填 = 不吃")
    ap.add_argument("--eat-threshold", type=float, default=0.8)
    ap.add_argument("--bite-threshold", type=float, default=0.9, help="学习版：咬钩概率超过它就起竿")
    ap.add_argument("--line-model", default="", help="学习版拉鱼连点：models/line_head.pt（高清整屏看线，决定连点还是长按）；不填 = 原版拉鱼策略的连点判断")
    ap.add_argument("--line-on", type=float, default=0.50, help="学习版：连点概率超过它就开始连点")
    ap.add_argument("--line-off", type=float, default=0.40, help="学习版：连点中，低于它才停止连点")
    ap.add_argument("--min-fish-y", type=float, default=0.0,
                    help="鱼在画面里的 y 小于它（太远，超出你录像里抛竿的范围）就不抛：先再靠近，不行就跳过；0 = 原版不限制")
    ap.add_argument("--release-dist", type=float, default=0.0,
                    help="瞄准圈离鱼小于它才松手（满屏归一化）；0 = 原版（0.05，拖 5 帧后放宽到 0.07）")
    ap.add_argument("--aim-cap-x", type=float, default=950.0, help="瞄准拖动每步最大水平移动（原版 950；你的抛竿 99%% 分位约 650）")
    ap.add_argument("--aim-cap-y", type=float, default=750.0, help="瞄准拖动每步最大垂直移动（原版 750；你的约 500）")
    ap.add_argument("--release-steps", type=int, default=1, help="瞄准圈连续几步压在鱼上才松手（原版 1）")
    ap.add_argument("--settle-steps", type=int, default=12, help="真拉过鱼后竿收回：停手再看几步（约 2.4s）等钓上判断，再回巡岛")
    ap.add_argument("--retract-steps", type=int, default=2, help="学习版：最近 3 步里有几步判定为「竿已收回/在瞄准」就交回巡岛/重新瞄准")
    a = ap.parse_args()

    hwnd, title = window.find_window(a.window)
    if window.window_is_elevated(hwnd) and not window.is_self_admin():
        raise SystemExit("游戏以管理员权限运行，本程序也必须以管理员权限运行。")
    l, t, r, b = window.client_rect(hwnd)
    if r - l <= 0 or b - t <= 0:
        print("游戏窗口是最小化的，请先还原……")
        while r - l <= 0 or b - t <= 0:
            time.sleep(0.5)
            l, t, r, b = window.client_rect(hwnd)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dino = DinoBackbone(cache_dir=a.cache_dir, device=dev)
    fish_head, ck_fh = load_fish_head(a.fish_head, dev)
    aim_head, _ = load_aim_head(a.aim_head, dev)
    patrol_head, _ = load_patrol_head(a.patrol_head, dev)
    # camera pitch from its own head (trained with the owner's pitch demos); its dx/A outputs are not used, so pitch
    # demos can't disturb steering. --pitch-head "" = use the patrol head's own dy (old behaviour)
    pitch_head = load_patrol_head(a.pitch_head, dev)[0] if a.pitch_head else None
    # game dialog box (new-species cutscene, NPC text): blocks every key until it is clicked away
    dialog_head = None
    if a.dialog_head:
        from agent.dialog_head import load_dialog_head
        dialog_head = load_dialog_head(a.dialog_head, dev)
    dialog_hits = 0; total_dialogs = 0
    far_probe = 0; probe_dir = 0x44; probe_y0 = 0.0   # side-step along the shore toward a just-out-of-reach fish
    hr_prev = None   # last high-res fish hit while aiming (needs 2 frames in a row)
    far_hold = 0   # steps spent standing at the shore waiting for a just-out-of-range fish to swim closer
    fish_roi = tuple(ck_fh.get("roi") or FISH_ROI)
    patrol_fish_roi = (0.04, 0.12, 0.98, 0.72)  # wide peripheral scan so far-right/left fish are never missed!

    fish_policy, ck_fish = load_policy(a.policy, dev)
    judge_model, _ = load_judge(a.judge, dev)
    fish_hr = None
    if a.fish_hr:
        from .fish_hr import load_fish_hr, detect as hr_detect
        fish_hr, _ = load_fish_hr(a.fish_hr, dev)
    catch_head = None
    if a.catch_head:
        from .train_line import line_roi, load_line_head
        catch_head, _ = load_line_head(a.catch_head, dev)
    eat_head = None
    if a.eat_head:
        from .train_line import line_roi, load_line_head
        eat_head, _ = load_line_head(a.eat_head, dev)
    bite_head = None
    if a.bite_head:
        from .train_line import line_roi, load_line_head
        bite_head, _ = load_line_head(a.bite_head, dev)
    rod_head = None
    if a.rod_head:
        from .train_line import line_roi, load_line_head
        rod_head, _ = load_line_head(a.rod_head, dev)
    line_head = None
    if a.line_model:
        from .train_line import line_roi, load_line_head
        line_head, _ = load_line_head(a.line_model, dev)
    rod_model = None
    if a.rod_model:
        from .train_bite import load_bite_rod
        rod_model, _ = load_bite_rod(a.rod_model, dev)
    crop_box = tuple(ck_fish.get("crop_box") or CROP_BOX)
    enc = Encoder(cache_dir=a.cache_dir, grid=ck_fish.get("grid", 8), temporal=ck_fish.get("temporal", "last"))
    enc.cuda_graph = bool(a.cuda_graph and a.gpu_prep and dev == "cuda")
    if enc.cuda_graph:   # capture now (about 1 s) instead of on the first reel step
        _z = torch.zeros((1, CLIP, 256, 256, 3), dtype=torch.uint8, device=dev)
        enc.encode_dual(_z, _z); del _z

    f_vks = ck_fish["vk"]; f_allowed = torch.tensor([vk not in BLOCKED for vk in f_vks], device=dev)
    f_btns = ck_fish.get("buttons", ["left"])
    f_mxc = torch.tensor(ck_fish["mx_centers"], device=dev); f_myc = torch.tensor(ck_fish["my_centers"], device=dev)
    f_use_cnn = bool(ck_fish.get("use_crop_cnn", False) or ck_fish.get("arch", {}).get("use_crop_cnn", False))

    step = 0.2  # 5 Hz
    print(f"窗口：{title}  {r - l}x{b - t}；DINOv2 巡岛/找鱼/瞄准圈闭环 + V-JEPA 2 拉鱼/裁判 已就绪（设备 {dev}）；"
          f"起竿：{('学习版 ' + (a.bite_head or a.rod_model)) if rod_model is not None else '原版手写规则'}；"
          f"红线连点：{'学习版 ' + a.line_model if line_head is not None else '原版拉鱼策略'}")

    import dxcam
    cam = dxcam.create(output_color="RGB")
    region = (l, t, r, b)
    if l < 0 or t < 0 or r > cam.width or b > cam.height:
        raise SystemExit(f"游戏窗口画面 {(l, t, r, b)} 超出了主显示器 {cam.width}x{cam.height} 的范围。"
                         "请把游戏窗口完整拖进主显示器（不要有一部分在屏幕外或副屏上），再重新运行。")
    last_frame = None
    # Preprocessing backend: GPU (default) or the original CPU/cv2 path. Same maths (agent.gpu_prep).
    if a.gpu_prep and dev == "cuda":
        from . import gpu_prep as G
        from .train_line import LINE_ROI, LINE_W, LINE_H
        P_up = lambda fr: G.to_gpu(fr, dev)
        P_rs = G.area_resize
        P_crop = lambda img, box, size: G.area_resize(G.crop_box(img, box), size)
        P_line = lambda img: G.area_resize(G.crop_box(img, LINE_ROI), (LINE_W, LINE_H))
        P_col = lambda r: G.color_grid_t(r)[None]
        P_stack = torch.stack
        P_diff = lambda x, y: float((x.float() - y.float()).abs().mean().item())
        P_pair = lambda c0, c1: torch.cat([c0, c1], -1).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        P_feats = lambda f: f
        print("预处理：显卡（--no-gpu-prep 可切回 CPU）")
    else:
        from .train_line import line_roi as _line_roi, color_grid as _color_grid
        P_up = lambda fr: fr
        P_rs = lambda img, size: cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        P_crop = lambda img, box, size: extract_fish_roi(img, box, size)
        P_line = _line_roi
        P_col = lambda r: torch.from_numpy(_color_grid(r)[None])
        P_stack = np.stack
        P_diff = lambda x, y: float(np.abs(x.astype(np.float32) - y.astype(np.float32)).mean())
        P_pair = lambda c0, c1: torch.from_numpy(np.concatenate([c0, c1], axis=-1)).to(dev).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        P_feats = lambda f: torch.from_numpy(f).to(dev)

    state = {"run": False}

    def on_event(ev):
        if ev["type"] == "key" and ev["vk"] == VK_F8 and ev["down"]:
            state["run"] = not state["run"]
            print("▶ Agent 开始" if state["run"] else "⏸ Agent 暂停")

    listener = RawInputListener(on_event)
    listener.start()
    hands, mover = Hands(a.apm), Mover(step)
    mover.start()
    tapper = Tapper(hands)
    tapper.start()
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))

    os.makedirs("logs", exist_ok=True)
    log = open(os.path.join("logs", f"autofish_{datetime.now():%Y%m%d_%H%M%S}.jsonl"), "w", encoding="utf-8")

    buf = collections.deque(maxlen=CLIP)
    crop_buf = collections.deque(maxlen=CLIP)
    hist_g = collections.deque(maxlen=15)
    hist_pg = collections.deque(maxlen=11)   # (loop step, patrol DINOv2 grid): "is the scene still the same 2 s later?"
    loop_i = 0; stuck_sim = -1.0
    live_aim_d = 9.0
    skip_xy = (-1.0, -1.0)   # where the last "too far" fish was (stays suppressed during the cooldown)

    mode = "patrol"  # patrol -> align -> cast -> reel -> patrol
    fish_win = collections.deque(maxlen=3)
    target_fx, target_fy = 0.5, 0.32
    align_steps = align_retry = approach_goal = shore_stall = align_lost = 0
    align_settling = False
    cast_steps = aim_seen = aim_miss = aim_stuck = last_live_fish_step = on_target = 0
    on_target = 0
    best_dist = 999.0
    reel_steps = reel_act_steps = reel_idle_steps = hook_hits = catch_hits = patrol_cool = 0
    rapid_active = had_red_line = False
    stuck_cnt = escape_left = escape_phase = post_fish_turn = 0
    retract_hist = collections.deque(maxlen=3)
    settle_steps = 0
    eat_cool = 0; total_eats = 0
    post_fish_dy = 0.0
    escape_kind = "right"  # "right" (inland->sea) or "detour_left" (pier/rock->back+left+around)
    total_casts = total_catches = 0
    prev_mode = "patrol"; pop_watch = pop_hits = 0; pop_cast = -1
    n = 0
    last_print = time.time()
    no_bite_steps = max(25, int(a.no_bite_s * 5))
    print("已就绪（暂停状态）。把角色放到海边，切回游戏按 F8 开始/暂停，Ctrl+C 退出。")

    try:
        next_t = time.perf_counter()
        while True:
            next_t += step; loop_i += 1
            t_cap = time.perf_counter()
            active = state["run"] and window.foreground() == hwnd
            if not active:
                tapper.on.clear()
                if hands.keys or hands.buttons:
                    hands.release_all()
                mover.clear()
                mode = "patrol"; fish_win.clear(); align_steps = align_retry = shore_stall = align_lost = 0
                align_settling = False; far_hold = 0; far_probe = 0
                cast_steps = aim_seen = aim_miss = aim_stuck = last_live_fish_step = on_target = 0; hr_prev = None
                best_dist = 999.0; rapid_active = had_red_line = False; post_fish_dy = 0.0
                reel_steps = reel_act_steps = reel_idle_steps = hook_hits = catch_hits = patrol_cool = stuck_cnt = escape_left = post_fish_turn = 0
            else:
                frame = cam.grab(region=region, new_frame_only=False)
                if frame is None:
                    frame = last_frame
                if frame is None:
                    continue
                last_frame = frame
                frame = P_up(frame)
                g_img = P_rs(frame, (256, 256))
                c_img = P_crop(frame, crop_box, (256, 256))
                buf.append(g_img); crop_buf.append(c_img); hist_g.append(g_img)

                want_k, want_b = set(), set()
                rapid = False; p_rapid = 0.0; p_btn = 0.0; p_catch = 0.0
                p_bite = -1.0; rod_state = ""; p_line = -1.0; p_eat = -1.0; p_pop = -1.0
                _hr = {}

                def hr_roi():
                    if "r" not in _hr:
                        _hr["r"] = P_line(frame)
                    return _hr["r"]

                def hr_grid():
                    if "g" not in _hr:
                        with torch.no_grad():
                            _hr["g"] = dino.patch_grid(hr_roi()[None])
                    return _hr["g"]

                def hr_col():   # thin-line colour cue for a colour-aware line head (agent.train_line.color_grid)
                    return P_col(hr_roi())
                # Learned "no stamina" check: the game's toast appears when a tool use fails for lack of
                # strength. Check every step while aligning/casting (that is when it appears), every 5th otherwise.
                if eat_head is not None and (mode in ("align", "cast") or n % 5 == 0):
                    with torch.no_grad():
                        p_eat = torch.sigmoid(eat_head(hr_grid())[0]).item()
                if eat_cool > 0:
                    eat_cool -= 1
                elif p_eat >= a.eat_threshold and mode != "reel":
                    total_eats += 1
                    print(f"🍙 没体力了（p={p_eat:.2f}）→ 按 Z 吃食物（第 {total_eats} 次）")
                    tapper.stop_and_wait(); hands.release_all(); mover.clear()
                    time.sleep(0.3)
                    sendinput.key(0x5A, True); time.sleep(0.12); sendinput.key(0x5A, False)
                    time.sleep(1.5)
                    eat_cool = 25
                    mode = "patrol"; patrol_cool = 0; fish_win.clear()
                # Learned dialog-box check every 3rd step (0.6 s), any mode; 2 hits in a row -> click it away
                if dialog_head is not None and n % 3 == 0:
                    dim_ = P_rs(frame, (PATROL_W, PATROL_H))
                    dim_[:int(PATROL_H * 0.09)] = 0; dim_[int(PATROL_H * 0.88):] = 0
                    with torch.no_grad():
                        p_dlg = torch.sigmoid(dialog_head(dino.patch_grid(dim_[None]))[0]).item()
                    dialog_hits = dialog_hits + 1 if p_dlg >= 0.5 else 0
                    if dialog_hits >= 2:
                        total_dialogs += 1; dialog_hits = 0
                        print(f"💬 游戏对话框（新鱼图鉴/剧情，p={p_dlg:.2f}）→ 左键点掉（第 {total_dialogs} 次）")
                        tapper.stop_and_wait(); hands.release_all(); mover.clear()
                        # The dialog frees the mouse cursor and our camera drags push it to the screen edge:
                        # run 20261221_015933 clicked at screen (181, 0), outside the game, and lost focus for 11 min.
                        # Put the cursor on the dialog box inside the game window first.
                        cl, ct, cr, cb = window.client_rect(hwnd)
                        sendinput.user32.SetCursorPos(int((cl + cr) / 2), int(ct + (cb - ct) * 0.86))
                        time.sleep(0.05)
                        if window.foreground() == hwnd:
                            sendinput.button("left", True); time.sleep(0.10); sendinput.button("left", False)
                        time.sleep(0.8)
                        stuck_cnt = 0; hist_g.clear(); hist_pg.clear(); next_t = time.perf_counter()
                        log.write(json.dumps({"t": time.time(), "ev": "dialog", "p": round(p_dlg, 3)}) + "\n")
                        continue
                fish_conf = 0.0; fx = fy = 0.5
                aim_conf = 0.0; ax = ay = 0.5
                dx = dy = 0.0

                if post_fish_turn > 0:
                    post_fish_turn -= 1
                    dx = -115.0  # after fishing (facing straight out to sea), pivot left back parallel to CCW shoreline!
                    dy = post_fish_dy  # if red-line pulled camera pitch high, immediately lower pitch back to horizon!
                    cur_mode = "patrol"
                elif escape_left > 0:
                    escape_left -= 1
                    escape_phase += 1
                    cur_mode = "escape"
                    if escape_kind == "right":
                        dx = 145.0  # facing inland/trees -> turn right back toward the ocean
                    else:
                        # Blocked by pier wall / rock / deep water -> back up + turn left + walk around on landward side!
                        if escape_phase <= 3:
                            want_k.add(0x53)  # S (back up 0.6s)
                            dx = -145.0
                        else:
                            want_k.add(0x57)  # W
                            want_k.add(0x41)  # A (strafe left around obstacle)
                            dx = -45.0 if escape_phase <= 6 else 0.0
                elif mode == "patrol":
                    cur_mode = "patrol"
                    # Fast DINOv2-small perception (~30 ms total!) with wide peripheral ROI (x: 0.04..0.98)
                    roi = P_crop(frame, patrol_fish_roi, (FISH_W, FISH_H))
                    pim = P_rs(frame, (PATROL_W, PATROL_H))
                    pim[:int(PATROL_H * 0.09)] = 0; pim[int(PATROL_H * 0.88):] = 0
                    with torch.no_grad():
                        if fish_hr is not None:
                            fish_conf, fx, fy = hr_detect(torch.sigmoid(fish_hr(hr_grid()))[0].cpu().numpy())
                        else:
                            fish_conf, fx, fy, _, _ = fish_head.detect_from_grid(dino.patch_grid(roi[None]), patrol_fish_roi)
                        pgrid = dino.patch_grid(pim[None])
                        pdx_t, pa_t, pdy_t = patrol_head(pgrid)
                        if pitch_head is not None:
                            pdy_t = pitch_head(pgrid)[2]
                        hist_pg.append((loop_i, pgrid[0]))
                        stuck_sim = (float(torch.nn.functional.cosine_similarity(hist_pg[0][1].float(), pgrid[0].float(), dim=0).mean())
                                     if a.stuck_sim > 0 and hist_pg[0][0] == loop_i - 10 else -1.0)
                        pdx = float(pdx_t[0].item())
                        p_a = float(torch.sigmoid(pa_t[0]).item())
                        pdy = float(pdy_t[0].item())

                    fish_glimpse = False
                    # cooldown after a cast / skip / catch only hides FAR fish (the one just given up on stays far);
                    # a clear near fish is real: two recorded runs had 30 such fish (0.66-0.84) walked past during cooldown
                    cool_ok = (fish_conf >= 0.65 and fy >= a.cool_near_y
                               and float(np.hypot(fx - skip_xy[0], fy - skip_xy[1])) > 0.12)   # not the fish just skipped as too far
                    if patrol_cool > 0 and not cool_ok:
                        patrol_cool -= 1
                        fish_win.clear()
                        if patrol_cool == 0:
                            skip_xy = (-1.0, -1.0)
                    else:
                        patrol_cool = 0; skip_xy = (-1.0, -1.0)
                        fish_win.append(fish_conf)
                        n_med = sum(c >= 0.36 for c in fish_win)
                        max_w = max(fish_win)
                        if fish_conf >= 0.65 or (n_med >= 2 and max_w >= 0.45):
                            target_fx, target_fy = fx, fy
                            mode = "align"; fish_win.clear(); far_hold = 0; far_probe = 0
                            align_steps = align_retry = shore_stall = align_lost = 0
                            approach_goal = 5; align_settling = False
                            print(f"🐟 发现真鱼！conf={fish_conf:.2f} 位置=({fx:.2f}, {fy:.2f}) → 贴近海边对准")
                        elif fish_conf >= 0.30:
                            # Possible fish glimpse (e.g. far-right edge or motion blur): brake & turn slightly to confirm!
                            fish_glimpse = True
                            target_fx, target_fy = fx, fy

                    if mode == "patrol":
                        if fish_glimpse:
                            # Pause W for 1 step and glance toward the possible fish so we don't run past it!
                            dx = float(np.clip((target_fx - 0.50) * 500.0, -180.0, 180.0))
                            dy = 0.0
                        else:
                            # Only pause W when strongly facing deep inland/trees (pdx >= 120); allow W+A across docks & rocks!
                            if pdx < 120.0:
                                want_k.add(0x57)  # W
                            if p_a > 0.50 and pdx < 90.0:
                                want_k.add(0x41)  # A (slide left around docks, rocks & curved shoreline)
                            dx = pdx * a.patrol_dx_scale
                            # Closed-loop camera pitch regulation: smoothly restore ideal ocean horizon height!
                            dy = (pdy * 0.75) if abs(pdy) >= 18.0 else 0.0
                        # Obstacle / stuck check when walking (catches rocks, pier walls, deep-water corners!)
                        if 0x57 in want_k and len(hist_g) >= 10:
                            diff = P_diff(g_img, hist_g[-10])
                            # pixels: whole-frame change; DINOv2: the scene's content 2 s apart (waves/NPCs barely move it,
                            # walking does) -> pressed against a pier side with waves rolling = still the same scene
                            stuck_cnt = stuck_cnt + 1 if (diff < 9.5 or stuck_sim >= a.stuck_sim > 0) else 0
                            if stuck_cnt >= 10:
                                stuck_cnt = 0; escape_phase = 0
                                if pdx > 70.0:
                                    escape_kind = "right"; escape_left = 7
                                    print(f"  🧭 检测到内陆卡住（diff={diff:.1f}, sim={stuck_sim:.2f}, pdx={pdx:+.0f}）→ 向右转向海面脱困")
                                else:
                                    escape_kind = "detour_left"; escape_left = 10
                                    print(f"  🧭 检测到码头/礁石阻挡（diff={diff:.1f}, sim={stuck_sim:.2f}, pdx={pdx:+.0f}）→ 后退左绕避开障碍")
                        else:
                            stuck_cnt = 0

                elif mode == "align":
                    cur_mode = "align"
                    align_steps += 1
                    roi = P_crop(frame, patrol_fish_roi, (FISH_W, FISH_H))
                    with torch.no_grad():
                        if fish_hr is not None:
                            fish_conf, fx, fy = hr_detect(torch.sigmoid(fish_hr(hr_grid()))[0].cpu().numpy())
                        else:
                            fish_conf, fx, fy, _, _ = fish_head.detect_from_grid(dino.patch_grid(roi[None]), patrol_fish_roi)
                    if fish_conf >= a.fish_threshold * 0.65:
                        target_fx, target_fy = fx, fy
                        align_lost = 0
                    else:
                        align_lost += 1

                    if align_settling:
                        # Stationary frame right at shoreline: lock exact fish coords and enter closed-loop cast!
                        if fish_conf >= 0.45:
                            target_fx, target_fy = fx, fy
                        mode = "cast"; align_settling = False; hr_prev = None
                        cast_steps = aim_seen = aim_miss = aim_stuck = last_live_fish_step = on_target = 0; live_aim_d = 9.0
                        best_dist = 999.0; rapid_active = had_red_line = False; post_fish_dy = 0.0
                        print(f"🎯 已贴岸停稳，锁定鱼影 ({target_fx:.2f}, {target_fy:.2f}) → 闭环拖动瞄准圈抛竿")
                    elif align_lost >= 6:
                        mode = "patrol"; patrol_cool = 6; far_hold = 0; far_probe = 0
                        print("👀 贴岸过程中鱼影消失 → 继续巡岛")
                    elif far_probe > 0:
                        # At the water's edge, fish just out of reach: side-step along the shore (facing the fish) to
                        # a spot nearer to it, like a person walks round the terrain; the drag-aim does the rest.
                        far_probe += 1
                        err_x = target_fx - 0.50
                        dx = float(np.clip(err_x * 600.0, -240.0, 240.0))
                        if target_fy >= a.min_fish_y and abs(err_x) <= 0.12:
                            far_probe = 0; align_settling = True
                            print(f"🐟 侧移后够得着了（y={target_fy:.2f}）→ 抛竿")
                        elif far_probe == 6 and target_fy <= probe_y0 + 0.005:
                            probe_dir = 0x41 if probe_dir == 0x44 else 0x44; probe_y0 = target_fy   # wrong way: try the other side
                            want_k.add(probe_dir); want_k.add(0x57)
                        elif far_probe > a.far_probe_steps:
                            far_probe = 0; mode = "patrol"; patrol_cool = 12; skip_xy = (target_fx, target_fy)
                            print(f"📏 侧移 {a.far_probe_steps / 5:.0f} 秒还是太远（y={target_fy:.2f}）→ 跳过，继续巡岛")
                        else:
                            want_k.add(probe_dir); want_k.add(0x57)   # W keeps us pressed to the edge, A/D slides along it
                    elif far_hold > 0:
                        # Standing at the water's edge, fish just out of reach: keep facing it, do NOT walk away.
                        # 4 runs: such fish were caught 243 times after leaving & coming back (median 4 s, 90% within 15 s)
                        far_hold += 1
                        err_x = target_fx - 0.50
                        dx = float(np.clip(err_x * 600.0, -240.0, 240.0))
                        if target_fy >= a.min_fish_y and abs(err_x) <= 0.12:
                            far_hold = 0; far_probe = 0; align_settling = True
                            print(f"🐟 鱼游近了（y={target_fy:.2f}）→ 抛竿")
                        elif far_hold > a.far_wait_steps:
                            far_hold = 0; far_probe = 0; mode = "patrol"; patrol_cool = 12; skip_xy = (target_fx, target_fy)
                            print(f"📏 等了 {a.far_wait_steps / 5:.0f} 秒鱼还是太远（y={target_fy:.2f}）→ 跳过，继续巡岛")
                    else:
                        err_x = target_fx - 0.50
                        # Real 3-step (0.6s) motion check: walking straight gives diff3 ~13..20, stopped at shoreline gives <8.5
                        if align_steps >= 4 and 0x57 in hands.keys and len(hist_g) >= 4:
                            diff3 = P_diff(g_img, hist_g[-4])
                            shore_stall = shore_stall + 1 if (abs(err_x) < 0.18 and diff3 < 8.5) else 0
                        else:
                            shore_stall = 0

                        # Aiming circle max reach is ay ~0.35; center tightly (err_x <= 0.09) AND walk to shoreline!
                        ready = (
                            align_steps >= 3
                            and abs(err_x) <= 0.09
                            and (
                                shore_stall >= 2
                                or target_fy >= 0.40
                                or align_steps >= approach_goal + 9
                            )
                        )
                        if ready and a.min_fish_y > 0 and target_fy < a.min_fish_y:
                            if align_steps < approach_goal + 9 and shore_stall < 2:
                                ready = False            # still walking: keep approaching the fish
                            elif a.far_probe_steps > 0:
                                ready = False; far_probe = 1; probe_y0 = target_fy
                                probe_dir = 0x44 if target_fx >= 0.5 else 0x41
                                print(f"↔ 鱼稍远（y={target_fy:.2f} < {a.min_fish_y:.2f}）→ 沿岸侧移靠近（最多 {a.far_probe_steps / 5:.0f} 秒）")
                            elif a.far_wait_steps > 0:
                                ready = False; far_hold = 1
                                print(f"⏳ 鱼稍远（y={target_fy:.2f} < {a.min_fish_y:.2f}）→ 站在岸边等它游近（最多 {a.far_wait_steps / 5:.0f} 秒）")
                            else:
                                mode = "patrol"; patrol_cool = 12; skip_xy = (target_fx, target_fy)
                                print(f"📏 鱼太远（y={target_fy:.2f} < {a.min_fish_y:.2f}，超出抛竿范围）→ 跳过，继续巡岛")
                        if mode != "align" or far_hold > 0 or far_probe > 0:
                            pass
                        elif ready:
                            align_settling = True  # 1 stationary step to stop walking & lock fish cleanly
                        else:
                            # Damp camera turn on motion-blurred dip frames so we never overshoot past the fish
                            turn_scale = 900.0 if align_lost == 0 else 250.0
                            dx = float(np.clip(err_x * turn_scale, -340.0, 340.0))
                            if abs(err_x) < 0.14:
                                want_k.add(0x57)  # face the fish first, then walk straight to the water's edge!

                elif mode == "cast":
                    cur_mode = "cast"
                    cast_steps += 1
                    roi = P_crop(frame, fish_roi, (FISH_W, FISH_H))
                    with torch.no_grad():
                        grid = dino.patch_grid(roi[None])
                        # Track THIS moving fish locally (radius 0.30); if it swam farther, re-acquire globally!
                        fish_conf, fx, fy, _, _ = fish_head.detect_near_from_grid(
                            grid, target_fx, target_fy, radius=0.30, box=fish_roi
                        )
                        if fish_hr is not None and a.cast_track_hr:
                            # high-res finder sees small / moving fish next to the bobber far better
                            # (163220 aiming frames: fish kept 95% vs 41% with the old head; fires on the circle itself 2%)
                            hm = torch.sigmoid(fish_hr(hr_grid()))[0]
                            Hh, Wh = hm.shape
                            ys_ = (torch.arange(Hh, device=hm.device) + 0.5) / Hh * 0.86
                            xs_ = (torch.arange(Wh, device=hm.device) + 0.5) / Wh
                            dd = torch.hypot(xs_[None, :] - target_fx, ys_[:, None] - target_fy)
                            loc = hm.masked_fill(dd > 0.30, 0.0)
                            hv, hi = loc.flatten().max(0)
                            if float(hv) >= 0.40:
                                iy, ix = divmod(int(hi), Wh)
                                hx, hy = float(xs_[ix]), float(ys_[iy])
                                # a real fish shows up on consecutive frames; a one-frame blip on the aiming circle /
                                # ripple does not (run 015933 cast #31 released on empty water after one 0.42 frame)
                                if hr_prev is not None and np.hypot(hx - hr_prev[0], hy - hr_prev[1]) <= 0.08:
                                    fish_conf, fx, fy = float(hv), hx, hy
                                hr_prev = (hx, hy)
                            else:
                                hr_prev = None
                        if fish_conf < 0.40:
                            gc, gfx, gfy, _, _ = fish_head.detect_from_grid(grid, fish_roi)
                            if gc >= 0.45:
                                fish_conf, fx, fy = gc, gfx, gfy
                        aim_conf, ax, ay, _, _ = aim_head.detect_from_grid(grid, fish_roi, mask_char=False)

                    # Live moving-fish update; on the first 2 aiming frames after camera tilts into cast stance,
                    # overwrite (target_fx, target_fy) 100% fresh so old pre-tilt coords are discarded!
                    if fish_conf >= 0.40:
                        if aim_seen <= 1:
                            target_fx, target_fy = fx, fy
                        else:
                            target_fx = 0.15 * target_fx + 0.85 * fx
                            target_fy = 0.15 * target_fy + 0.85 * fy
                        last_live_fish_step = cast_steps
                        # how far the aiming circle was from the fish the last time we really saw it
                        live_aim_d = float(np.hypot(fx - ax, fy - ay)) if aim_conf >= a.aim_threshold else 9.0

                    if aim_conf >= a.aim_threshold:
                        aim_seen += 1
                        aim_miss = 0

                        ex = target_fx - ax
                        ey = target_fy - ay
                        dist = float(np.hypot(ex, ey))
                        if a.release_steps > 1 and fish_conf < 0.40 and dist <= 0.08 and aim_seen >= 2 and live_aim_d <= a.cover_d:
                            # only if the circle was already ON the fish when it vanished; if it vanished while the circle
                            # was still far away it swam off (3 runs: such blind casts caught 9/16 vs 34/37)
                            # learned version: the fish is hidden UNDER the aiming circle, not gone -> keep its last
                            # position as live (otherwise we cancel exactly when we are on target)
                            last_live_fish_step = cast_steps
                        stale_steps = cast_steps - last_live_fish_step

                        if aim_seen == 1:
                            # Wait 1 frame (~0.2s) for casting-stance camera tilt to finish before dragging/releasing!
                            want_b.add("left")
                        elif stale_steps <= 3 and (on_target := (on_target + 1 if ((dist <= a.release_dist) if a.release_dist > 0 else (dist <= 0.050 or (dist <= 0.070 and aim_seen >= 5))) else 0)) >= a.release_steps:
                            # Bullseye right onto the live/just-covered fish AFTER camera settled!
                            total_casts += 1
                            mode = "reel"; reel_steps = 0; settle_steps = 0; reel_act_steps = 0; reel_idle_steps = 0; hook_hits = 0; catch_hits = 0; rapid_active = had_red_line = False
                            print(f"🪝 第 {total_casts} 竿精准落水！瞄准圈=({ax:.2f},{ay:.2f}) 鱼=({target_fx:.2f},{target_fy:.2f}) 误差={dist:.3f} → V-JEPA 2 拉鱼")
                        elif stale_steps >= 4:
                            # Fish hasn't been seen for 0.8s (swam away) -> NEVER deadlock or drop blind!
                            hands.release_all(); mover.clear()
                            time.sleep(a.cancel_land_s)   # releasing the button CASTS: wait for the line to land, else the reel-in click is ignored
                            sendinput.button("left", True); time.sleep(0.10); sendinput.button("left", False)
                            time.sleep(0.50)
                            mode = "patrol"; patrol_cool = 6
                            print(f"👀 抛竿期间鱼游走了（{stale_steps}步未见，conf={fish_conf:.2f}）→ 立刻取消，继续找鱼")
                        else:
                            if dist < best_dist - 0.015:
                                best_dist = dist
                                aim_stuck = 0
                            elif aim_seen >= 3 and dist > (max(a.release_dist, 0.03) + 0.025 if a.release_dist > 0 else 0.075):
                                aim_stuck += 1
                            else:
                                aim_stuck = 0

                            if aim_stuck >= 3:
                                # Aiming circle pinned at max cast boundary and still can't reach the fish!
                                hands.release_all(); mover.clear()
                                time.sleep(a.cancel_land_s)   # releasing the button CASTS: wait for the line to land, else the reel-in click is ignored
                                sendinput.button("left", True); time.sleep(0.10); sendinput.button("left", False)
                                time.sleep(0.50)
                                if align_retry < 2:
                                    align_retry += 1
                                    mode = "align"; align_steps = 0; approach_goal = 7; far_hold = 0; far_probe = 0
                                    align_settling = False; shore_stall = 0; align_lost = 0
                                    print(f"📏 瞄准圈已顶到最大半径仍够不到鱼（距鱼 {dist:.2f}）→ 收竿继续贴岸靠近（第 {align_retry} 次）")
                                else:
                                    mode = "patrol"; patrol_cool = 14
                                    print(f"📏 该鱼超出当前海岸最大抛竿范围（距鱼 {dist:.2f}）→ 跳过，继续巡岛找下一条")
                            elif cast_steps >= 14:
                                if stale_steps <= 3 and dist <= (a.release_dist + 0.02 if a.release_dist > 0 else 0.085):
                                    total_casts += 1
                                    mode = "reel"; reel_steps = 0; settle_steps = 0; reel_act_steps = 0; reel_idle_steps = 0; hook_hits = 0; catch_hits = 0; rapid_active = had_red_line = False
                                    print(f"🪝 第 {total_casts} 竿落水（误差={dist:.3f}）→ 交由 V-JEPA 2 等待咬钩")
                                else:
                                    hands.release_all(); mover.clear()
                                    time.sleep(a.cancel_land_s)   # releasing the button CASTS: wait for the line to land, else the reel-in click is ignored
                                    sendinput.button("left", True); time.sleep(0.10); sendinput.button("left", False)
                                    time.sleep(0.50)
                                    mode = "patrol"; patrol_cool = 10
                                    print(f"⏱️ 瞄准超时且未压中鱼（误差={dist:.2f}）→ 收竿继续巡岛")
                            else:
                                want_b.add("left")
                                ex_eff = 0.0 if abs(ex) < 0.022 else ex
                                ey_eff = 0.0 if abs(ey) < 0.022 else ey
                                dx = float(np.clip(ex_eff * a.aim_gain_x, -a.aim_cap_x, a.aim_cap_x))
                                dy = float(np.clip(ey_eff * a.aim_gain_y, -a.aim_cap_y, a.aim_cap_y))
                    else:
                        if cast_steps <= 2:
                            want_b.add("left")
                        else:
                            aim_miss += 1
                            if aim_seen == 0 and aim_miss >= 2:
                                # No aiming circle appeared -> character is too far from the water's edge!
                                if align_retry < 3:
                                    align_retry += 1
                                    mode = "align"; align_steps = 0; approach_goal = 5; far_hold = 0; far_probe = 0
                                    align_settling = False; shore_stall = 0; align_lost = 0
                                    print(f"🌊 未出现瞄准圈（离海边太远，aim={aim_conf:.2f}）→ 第 {align_retry} 次往前贴近海边重试")
                                else:
                                    mode = "patrol"; patrol_cool = 10
                                    print("🌊 多次贴岸仍无法抛竿 → 跳过该点，继续巡岛")
                            elif aim_seen > 0 and aim_miss >= 3:
                                mode = "patrol"; patrol_cool = 8
                            else:
                                want_b.add("left")

                else:  # mode == "reel" (V-JEPA 2 dual-stream + 256px CropCNN + CatchJudge)
                    cur_mode = "reel"
                    reel_steps += 1
                    clip = list(buf); clip = [clip[0]] * (CLIP - len(clip)) + clip
                    cclip = list(crop_buf); cclip = [cclip[0]] * (CLIP - len(cclip)) + cclip
                    feats = P_feats(enc.encode_dual(P_stack(clip)[None], P_stack(cclip)[None]))
                    crop_rgb = P_pair(cclip[-2], cclip[-1])
                    with torch.no_grad():
                        out = fish_policy(feats, crop_rgb) if f_use_cnn else fish_policy(feats)
                        p_catch = torch.sigmoid(judge_model(feats)[0]).item()
                        if rod_model is not None:
                            ls_rod, lb_rod = rod_model(feats)
                            p_bite = torch.sigmoid(lb_rod[0]).item()
                            rod_state = ("retracted", "aiming", "waiting", "fighting")[int(ls_rod[0].argmax())]
                            if rod_head is not None:   # high-res whole-frame rod state (sees the bobber at night)
                                rod_state = ("retracted", "aiming", "waiting", "fighting")[int(rod_head(hr_grid())[0].argmax())]

                    pk = torch.sigmoid(out["keys"][0])
                    want_k = {vk for vk, on in zip(f_vks, ((pk > a.key_threshold) & f_allowed).tolist()) if on}
                    pb = torch.sigmoid(out["buttons"][0])
                    p_btn = float(pb[0].item()) if len(pb) else 0.0
                    p_rapid = float(torch.sigmoid(out["rapid"][0, 0]).item())
                    # Guard first 2.0s (10 steps) so V-JEPA 2's 1.6s buffer clears cast-hold/splash frames
                    # and NEVER immediately clicks left to reel our fresh bobber back out!
                    if reel_steps <= 10:
                        want_b = set()
                        rapid = rapid_active = False
                        hook_hits = 0
                    else:
                        if reel_act_steps == 0:
                            # Waiting for bite: hook immediately on strong bite (>=0.70) OR 2 consecutive frames >=0.40
                            # (prevents 1-frame nibble ripples from pulling the bobber out early, while catching soft near-shore bites!)
                            if rod_model is not None:
                                if bite_head is not None:
                                    # high-res whole-frame bite head (sees the yellow note / glowing rod button)
                                    with torch.no_grad():
                                        p_bite = torch.sigmoid(bite_head(hr_grid())[0]).item()
                                # Learned bite detector replaces the hand-written hook rule
                                want_b = {"left"} if p_bite >= a.bite_threshold else set()
                            else:
                                hook_hits = hook_hits + 1 if p_btn >= a.button_threshold else 0
                                want_b = {"left"} if (p_btn >= 0.70 or hook_hits >= 2) else set()
                        else:
                            # Already fighting fish: hold hysteresis down to 0.30 so mid-pull dips never drop left
                            btn_th = max(0.28, a.button_threshold - 0.08) if ("left" in hands.buttons) else a.button_threshold
                            want_b = {f_btns[i] for i, on in enumerate((pb > btn_th).tolist()) if on}
                        # Calibrated on live fights: white-line max=0.20, red-line onset=0.30..1.00!
                        if line_head is not None and reel_act_steps >= 1:
                            # Learned red/white line head on the native-res whole frame replaces the policy's rapid output
                            with torch.no_grad():
                                p_line = torch.sigmoid(line_head(hr_grid(), hr_col() if line_head.col else None)[0]).item()
                            rapid = p_line >= (a.line_off if rapid_active else a.line_on)
                            # fish on the line (rod state "fighting") and the line is not red -> hold (white/yellow line),
                            # instead of the old fight policy's hold output that often dropped after a red phase
                            if not rapid and rod_state == "fighting":
                                want_b = {"left"}
                        else:
                            rapid_th = max(0.21, a.rapid_threshold - 0.09) if rapid_active else a.rapid_threshold
                            rapid = (p_rapid >= rapid_th) if reel_act_steps >= 1 else False
                        rapid_active = rapid
                    if rapid:
                        want_b.discard("left")
                        had_red_line = True
                    if rapid or "left" in want_b:
                        reel_act_steps += 1
                        reel_idle_steps = 0
                    elif reel_act_steps >= 4:
                        reel_idle_steps += 1

                    # Confirm catch ONLY after genuine reeling occurred (eliminates false tree/idle triggers!)
                    # (control flow unchanged: CatchJudge still decides "fish landed -> turn back to the coast";
                    #  with --catch-head the COUNT comes from the fish-name popup instead, see below)
                    if reel_act_steps >= 6 and p_catch > a.judge_threshold:
                        catch_hits += 1
                        if catch_hits >= 2:
                            if catch_head is None:
                                total_catches += 1
                            mode = "patrol"; patrol_cool = 18; post_fish_turn = 4
                            post_fish_dy = -115.0 if had_red_line else 0.0  # lower pulled-up camera after red-line catch!
                            want_b.clear(); rapid = rapid_active = had_red_line = False
                            print(f"🎉 [累计 {total_catches}/{total_casts} 竿] 判定钓上（CatchJudge）→ 左转回海岸并修正视角继续巡岛")
                    else:
                        catch_hits = 0

                    # Learned rod state: line already out of the water (false hook / fish escaped) ->
                    # stop clicking and hand back to patrol -> align -> aimed cast (never blind re-casts)
                    if rod_model is not None and mode == "reel" and reel_steps > 10:
                        # line not in the water: reeled in, or the aiming circle is up (a press after a missed hook)
                        retract_hist.append(rod_state in ("retracted", "aiming") and p_catch < 0.5)
                        if mode == "reel" and reel_act_steps >= 4 and settle_steps < a.settle_steps \
                                and (settle_steps > 0 or sum(retract_hist) >= a.retract_steps):
                            # A real fight just ended with the rod coming in: the catch animation needs ~0.5-1.5 s
                            # before the judge sees it. Stop clicking and keep watching instead of leaving at once
                            # (2026-12-18 run: 22/26 casts left after 0.4 s and uncounted fish were in the bag).
                            settle_steps += 1
                            want_b.clear(); rapid = rapid_active = False
                        elif settle_steps >= a.settle_steps or sum(retract_hist) >= a.retract_steps:
                            print("🎣 竿已收回（学习版竿状态）→ 停止点击，回到巡岛重新找鱼瞄准")
                            tapper.stop_and_wait(); hands.release_all(); mover.clear()
                            mode = "patrol"; patrol_cool = 3; retract_hist.clear(); settle_steps = 0
                            if reel_act_steps >= 4:
                                # a real fight just ended (caught, or escaped): the camera is facing the open sea,
                                # so do the same post-fight turn back to the coastline as the catch / fight-end paths
                                post_fish_turn = 4; patrol_cool = 10
                                post_fish_dy = -115.0 if had_red_line else 0.0
                            want_b.clear(); want_k.clear(); rapid = rapid_active = had_red_line = False
                    else:
                        retract_hist.clear()

                    # No bite timeout -> retrieve rod cleanly and resume patrolling
                    if mode == "reel" and reel_act_steps < 4 and reel_steps >= no_bite_steps:
                        print(f"⏱️ {a.no_bite_s:.0f}s 无咬钩 → 自动收竿，左转回海岸继续巡岛")
                        tapper.stop_and_wait(); hands.release_all(); mover.clear()
                        sendinput.button("left", True); time.sleep(0.12); sendinput.button("left", False)
                        time.sleep(0.35)
                        mode = "patrol"; patrol_cool = 12; post_fish_turn = 4
                        want_b.clear(); want_k.clear(); rapid = rapid_active = False
                    elif mode == "reel" and reel_act_steps >= 4 and reel_idle_steps >= 20:
                        # Fight ended (fish snapped/escaped or catch animation passed) -> resume patrol immediately!
                        print("🔄 拉鱼结束（4s 无拉扯动作）→ 左转回海岸继续巡岛")
                        mode = "patrol"; patrol_cool = 10; post_fish_turn = 4
                        post_fish_dy = -115.0 if had_red_line else 0.0
                        want_b.clear(); want_k.clear(); rapid = rapid_active = had_red_line = False
                    elif mode == "reel" and reel_steps >= (300 if line_head is not None and rod_state == "fighting" else 160):  # 32 s cap (60 s while a big fish is still on the line, learned version)
                        mode = "patrol"; patrol_cool = 12; post_fish_turn = 4
                        want_b.clear(); want_k.clear(); rapid = rapid_active = False

                # Catch COUNT from the game's own signal: the fish-name popup at the left. Watched while
                # fighting and for ~4 s after leaving reel (the popup can come after the rod is back);
                # counted once per cast, 2 consecutive steps >= 0.5 (held-out run: 21/21 popups, 0 false).
                if catch_head is not None:
                    if prev_mode == "reel" and mode != "reel":
                        pop_watch = 20
                    watch = (mode == "reel" and reel_act_steps >= 4) or pop_watch > 0
                    if pop_watch > 0:
                        pop_watch -= 1
                    if watch and pop_cast != total_casts:
                        with torch.no_grad():
                            p_pop = torch.sigmoid(catch_head(hr_grid())[0]).item()
                        pop_hits = pop_hits + 1 if p_pop >= 0.5 else 0
                        if pop_hits >= 2:
                            total_catches += 1; pop_cast = total_casts; pop_hits = 0
                            print(f"🐟 [累计 {total_catches}/{total_casts} 竿] 鱼名弹窗：钓上 1 条")
                    else:
                        pop_hits = 0
                prev_mode = mode

                if not rapid:
                    tapper.stop_and_wait()
                hands.apply(want_k, want_b)
                if rapid:
                    tapper.on.set()
                mover.set(dx, dy)

                n += 1
                log.write(json.dumps({
                    "t": time.time(), "mode": cur_mode, "fish_conf": round(fish_conf, 3),
                    "fx": round(fx, 3), "fy": round(fy, 3),
                    "tx": round(target_fx, 3), "ty": round(target_fy, 3),
                    "aim_conf": round(aim_conf, 3), "ax": round(ax, 3), "ay": round(ay, 3),
                    "p_btn": round(p_btn, 3),
                    "rapid": rapid, "p_rapid": round(p_rapid, 3), "p_catch": round(p_catch, 3),
                    "keys": sorted(want_k), "buttons": sorted(want_b), "dx": round(dx), "dy": round(dy),
                    "p_bite": round(p_bite, 3), "rod": rod_state, "p_line": round(p_line, 3), "p_eat": round(p_eat, 3),
                    "p_pop": round(p_pop, 3), "casts": total_casts, "catches": total_catches, "sim": round(stuck_sim, 3),
                }) + "\n")
                log.flush()

            if active and time.time() - last_print > 5:
                last_print = time.time()
                print(f"  {n} 步 [{cur_mode}] 鱼影={fish_conf:.2f} 按住 {sorted(window_key_names(hands.keys))} "
                      f"已抛 {total_casts} 竿 / 钓上 {total_catches} 条")
            sleep = next_t - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_t = time.perf_counter()
    except KeyboardInterrupt:
        pass
    finally:
        tapper.on.clear()
        tapper.alive = False
        time.sleep(0.25)
        sendinput.button("left", False)
        mover.alive = False
        mover.clear()
        hands.release_all()
        cam.release()
        listener.stop()
        log.close()
        print(f"已退出，所有按键已松开。本次统计：抛竿 {total_casts} 次，钓上 {total_catches} 条。")


if __name__ == "__main__":
    main()
