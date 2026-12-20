"""Unattended self-play loop: play -> self-record (direct 5 Hz + features) -> filter by visual
catch judge & non-stuck flow -> periodic safe retrain & hot-reload.

    python -m agent.selfplay --window "星布谷地"

Runs as administrator when the game does. Starts PAUSED:
    F8      start / pause autonomous self-play
    Ctrl+C  cleanly stop and release all keys
"""
import argparse
import collections
import glob
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime

import numpy as np
import torch

from dataset.build import BUTTONS, vk_name
from recorder import window
from recorder.rawinput import RawInputListener

from . import sendinput
from .encoder import CLIP, CROP_BOX, Encoder, crop_frame
from .play import BLOCKED, VK_F8, Hands, Mover, Tapper, _decode_mouse, window_key_names
from .policy import load as load_policy
from .train_gate import load_gate
from .train_judge import load_judge

BASE_FISH_DIRS = [
    os.path.join("data", "recordings", "test", "20261216_202523", "processed_5hz_256"),
    os.path.join("data", "recordings", "fishing", "20261216_221805", "processed_5hz_256"),
    os.path.join("data", "recordings", "fishing", "20261216_225724", "processed_5hz_256"),
    os.path.join("data", "recordings", "fishing", "20261216_232031", "processed_5hz_256"),
    os.path.join("data", "recordings", "fishing", "20261216_234626", "processed_5hz_256"),
]
BASE_PATROL_DIRS = [
    os.path.join("data", "recordings", "test", "20261216_202523", "processed_5hz_256"),
    os.path.join("data", "recordings", "fishing", "20261216_221805", "processed_5hz_256"),
    os.path.join("data", "recordings", "fishing", "20261216_225724", "processed_5hz_256"),
    os.path.join("data", "recordings", "fishing", "20261216_232031", "processed_5hz_256"),
    os.path.join("data", "recordings", "fishing", "20261216_234401", "processed_5hz_256"),
]
ALL_VKS = [0x10, 0x41, 0x44, 0x57, 0x5A]  # Shift, A, D, W, Z


def save_episode(steps, out_dir, crop_box, hz=5, force_no_cast=False):
    """Save a rolling buffer of live self-play steps directly in processed_5hz_256 format
    (frames + crops + features_dual_g8 + actions + vocab) — zero video decoding or re-extraction!
    When force_no_cast=True, zeroes buttons_held and rapid_click so confirmed empty-cast frames
    act as clean hard negatives for both FishGate and FishPolicy."""
    os.makedirs(out_dir, exist_ok=True)
    n = len(steps)
    frames = np.stack([s["frame"] for s in steps]).astype(np.uint8)
    crops = np.stack([s["crop"] for s in steps]).astype(np.uint8)
    feats = np.stack([s["feat"] for s in steps]).astype(np.float16)

    vk_col = {vk: i for i, vk in enumerate(ALL_VKS)}
    keys_held = np.zeros((n, len(ALL_VKS)), bool)
    buttons_held = np.zeros((n, len(BUTTONS)), bool)
    rapid_click = np.zeros(n, bool)
    mouse = np.zeros((n, 2), np.int32)
    t_ns = np.zeros(n, np.int64)
    for i, s in enumerate(steps):
        t_ns[i] = s["t_ns"]
        for vk in s["keys"]:
            if vk in vk_col:
                keys_held[i, vk_col[vk]] = True
        if not force_no_cast:
            for b in s["buttons"]:
                if b in BUTTONS:
                    buttons_held[i, BUTTONS.index(b)] = True
            rapid_click[i] = bool(s["rapid"])
        mouse[i, 0] = int(round(s["dx"]))
        mouse[i, 1] = int(round(s["dy"]))

    np.save(os.path.join(out_dir, "frames.npy"), frames)
    np.save(os.path.join(out_dir, "crops.npy"), crops)
    np.save(os.path.join(out_dir, "features_dual_g8.npy"), feats)
    np.savez_compressed(
        os.path.join(out_dir, "actions.npz"),
        t_ns=t_ns,
        frame_idx=np.arange(n, dtype=np.int64),
        focused=np.ones(n, bool),
        keys_held=keys_held,
        keys_down=keys_held,
        buttons_held=buttons_held,
        buttons_down=buttons_held,
        mouse=mouse,
        wheel=np.zeros(n, np.int32),
        rapid_click=rapid_click,
    )
    with open(os.path.join(out_dir, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(
            {"keys": [vk_name(k) for k in ALL_VKS], "vk": ALL_VKS, "buttons": BUTTONS,
             "hz": hz, "size": 256, "crop_box": list(crop_box), "source": "selfplay"},
            f, ensure_ascii=False, indent=2,
        )


def run_retrain(fish_path, patrol_path, gate_path, do_fish, do_patrol, do_gate):
    """Pause-safe incremental retrain combining human base data + filtered self-play episodes
    (both caught-fish positives and empty-cast hard negatives). Swaps atomically on exit 0."""
    py = sys.executable
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    updated = []

    sp_fish = sorted(glob.glob(os.path.join("data", "recordings", "selfplay", "fish_ok_*", "processed_5hz_256")))
    sp_neg = sorted(glob.glob(os.path.join("data", "recordings", "selfplay", "empty_neg_*", "processed_5hz_256")))

    if do_gate:
        dirs = [d for d in BASE_FISH_DIRS if os.path.exists(d)] + sp_fish + sp_neg
        tmp_out = gate_path + ".new.pt"
        cmd = [py, "-u", "-m", "agent.train_gate", *dirs, "--mirror", "--grid", "8", "--epochs", "12", "--out", tmp_out]
        print(f"🔄 开始自动重训门控网络（人类 {len(BASE_FISH_DIRS)} 段 + 成功 {len(sp_fish)} 段 + 空竿难负样本 {len(sp_neg)} 段）...")
        res = subprocess.run(cmd, env=env)
        if res.returncode == 0 and os.path.exists(tmp_out):
            shutil.move(tmp_out, gate_path)
            updated.append("gate")
            print(f"✅ 视觉门控热更新完成 → {gate_path}")
        else:
            print("⚠️ 视觉门控重训失败，保留旧权重")

    if do_fish:
        dirs = [d for d in BASE_FISH_DIRS if os.path.exists(d)] + sp_fish + sp_neg
        tmp_out = fish_path + ".new.pt"
        cmd = [py, "-u", "-m", "agent.train", *dirs, "--dual", "--crop-cnn",
               "--grid", "8", "--epochs", "18", "--keys", "Z", "--buttons", "left", "--out", tmp_out]
        print(f"🔄 开始自动重训钓鱼策略（人类 {len(BASE_FISH_DIRS)} 段 + 成功 {len(sp_fish)} 段 + 空竿负样本 {len(sp_neg)} 段）...")
        res = subprocess.run(cmd, env=env)
        if res.returncode == 0 and os.path.exists(tmp_out):
            shutil.move(tmp_out, fish_path)
            updated.append("fish")
            print(f"✅ 钓鱼策略热更新完成 → {fish_path}")
        else:
            print("⚠️ 钓鱼策略重训失败，保留旧权重")

    if do_patrol:
        sp_pat = sorted(glob.glob(os.path.join("data", "recordings", "selfplay", "patrol_ok_*", "processed_5hz_256")))
        dirs = [d for d in BASE_PATROL_DIRS if os.path.exists(d)] + sp_pat
        tmp_out = patrol_path + ".new.pt"
        cmd = [py, "-u", "-m", "agent.train", *dirs, "--dual", "--patrol-only",
               "--flip-dirs", "20261216_202523,20261216_221805",
               "--grid", "8", "--epochs", "30", "--keys", "W,A,Shift", "--buttons", "none", "--out", tmp_out]
        print(f"🔄 开始自动重训巡岛策略（人类 {len(BASE_PATROL_DIRS)} 段 + 自玩顺畅巡岛 {len(sp_pat)} 段）...")
        res = subprocess.run(cmd, env=env)
        if res.returncode == 0 and os.path.exists(tmp_out):
            shutil.move(tmp_out, patrol_path)
            updated.append("patrol")
            print(f"✅ 巡岛策略热更新完成 → {patrol_path}")
        else:
            print("⚠️ 巡岛策略重训失败，保留旧权重")

    return updated


def main():
    ap = argparse.ArgumentParser(description="无人值守自玩 + 视觉裁判筛选 + 自动重训热更新")
    ap.add_argument("--window", required=True)
    ap.add_argument("--policy", default=os.path.join("models", "policy_fish_hybrid_g8.pt"))
    ap.add_argument("--patrol", default=os.path.join("models", "policy_patrol_ccw_g8.pt"))
    ap.add_argument("--gate", default=os.path.join("models", "fish_gate.pt"))
    ap.add_argument("--judge", default=os.path.join("models", "catch_judge.pt"))
    ap.add_argument("--cache-dir", default="models")
    ap.add_argument("--reaction-ms", type=int, default=150)
    ap.add_argument("--apm", type=int, default=400)
    ap.add_argument("--key-threshold", type=float, default=0.5)
    ap.add_argument("--button-threshold", type=float, default=0.55)
    ap.add_argument("--rapid-threshold", type=float, default=0.82)
    ap.add_argument("--gate-on", type=float, default=0.65)
    ap.add_argument("--gate-off", type=float, default=0.30)
    ap.add_argument("--judge-threshold", type=float, default=0.75, help="视觉裁判确认钓上鱼的概率阈值")
    ap.add_argument("--mouse-mode", choices=["expected", "sample", "argmax"], default="expected")
    ap.add_argument("--mouse-deadzone", type=float, default=3.0)
    ap.add_argument("--mouse-temp", type=float, default=0.0)
    ap.add_argument("--mouse-temp-aim", type=float, default=0.7)
    ap.add_argument("--mouse-scale", type=float, default=1.0)
    ap.add_argument("--patrol-mouse-scale", type=float, default=0.55)
    ap.add_argument("--patrol-deadzone", type=float, default=12.0)
    ap.add_argument("--stuck-diff", type=float, default=7.5, help="按着 W 连续 3 秒画面平均像素差低于该值视为卡死")
    ap.add_argument("--retrain-fish", type=int, default=3, help="每累计钓上多少条鱼自动触发一次钓鱼策略重训")
    ap.add_argument("--retrain-neg", type=int, default=5, help="每挖掘多少次空竿难负样本自动重训门控和钓鱼策略")
    ap.add_argument("--retrain-patrol", type=int, default=6, help="每累计多少段顺畅巡岛自动触发一次巡岛重训")
    ap.add_argument("--empty-wait-s", type=float, default=7.0, help="抛竿后多少秒无咬钩判定为空竿并自动收回+存负样本")
    ap.add_argument("--no-retrain", action="store_true", help="只自玩筛选录制，不自动触发重训")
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
    fish_policy, ck_fish = load_policy(a.policy, dev)
    patrol_policy, ck_pat = load_policy(a.patrol, dev)
    gate_model, _ = load_gate(a.gate, dev)
    judge_model, _ = load_judge(a.judge, dev)

    crop_box = tuple(ck_fish.get("crop_box") or CROP_BOX)
    enc = Encoder(cache_dir=a.cache_dir, grid=ck_fish.get("grid", 8), temporal=ck_fish.get("temporal", "last"))

    f_vks = ck_fish["vk"]; f_allowed = torch.tensor([vk not in BLOCKED for vk in f_vks], device=dev)
    f_btns = ck_fish.get("buttons", ["left"])
    f_mxc = torch.tensor(ck_fish["mx_centers"], device=dev); f_myc = torch.tensor(ck_fish["my_centers"], device=dev)
    f_use_cnn = bool(ck_fish.get("use_crop_cnn", False) or ck_fish.get("arch", {}).get("use_crop_cnn", False))

    p_vks = ck_pat["vk"]; p_allowed = torch.tensor([vk not in BLOCKED for vk in p_vks], device=dev)
    p_mxc = torch.tensor(ck_pat["mx_centers"], device=dev); p_myc = torch.tensor(ck_pat["my_centers"], device=dev)
    p_use_cnn = bool(ck_pat.get("use_crop_cnn", False) or ck_pat.get("arch", {}).get("use_crop_cnn", False))

    step = 0.2  # 5 Hz
    print(f"窗口：{title}  {r - l}x{b - t}；无人值守自玩闭环已加载到 {dev}")
    print(f"自动筛选保存目录：data/recordings/selfplay/  每 {a.retrain_fish} 条鱼 / {a.retrain_patrol} 段巡岛自动重训")

    import cv2
    import dxcam
    cam = dxcam.create(output_color="RGB")
    region = (l, t, r, b)
    last_frame = None

    state = {"run": False}

    def on_event(ev):
        if ev["type"] == "key" and ev["vk"] == VK_F8 and ev["down"]:
            state["run"] = not state["run"]
            print("▶ 自玩闭环开始" if state["run"] else "⏸ 自玩闭环暂停")

    listener = RawInputListener(on_event)
    listener.start()
    hands, mover = Hands(a.apm), Mover(step)
    mover.start()
    tapper = Tapper(hands)
    tapper.start()
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))

    os.makedirs("logs", exist_ok=True)
    log = open(os.path.join("logs", f"selfplay_{datetime.now():%Y%m%d_%H%M%S}.jsonl"), "w", encoding="utf-8")

    buf = collections.deque(maxlen=CLIP)
    crop_buf = collections.deque(maxlen=CLIP)
    ep_buf = collections.deque(maxlen=200)  # rolling 40s buffer for catch saving
    patrol_buf = []

    h_mode = "patrol"
    hi_cnt = lo_cnt = fish_idle = patrol_cool = 0
    catch_hi = catch_cool = 0
    stuck_cnt = escape_left = escape_dir = 0
    cast_active = False
    was_left = False
    left_run = 0
    cast_wait = 0
    pending_neg_steps = None
    total_catches = total_patrols = total_escapes = total_negs = 0
    new_fish_eps = new_patrol_eps = new_neg_eps = 0
    n = 0
    last_print = time.time()
    empty_wait_steps = max(15, int(a.empty_wait_s * 5))
    print("已就绪（暂停状态）。切回游戏按 F8 启动无人值守自玩自训，Ctrl+C 退出。")

    try:
        next_t = time.perf_counter()
        while True:
            next_t += step
            t_cap = time.perf_counter()
            active = state["run"] and window.foreground() == hwnd
            if not active:
                tapper.on.clear()
                if hands.keys or hands.buttons:
                    hands.release_all()
                mover.clear()
                hi_cnt = lo_cnt = fish_idle = patrol_cool = stuck_cnt = escape_left = 0
                cast_active = was_left = False; left_run = cast_wait = 0; pending_neg_steps = None
                patrol_buf.clear()
                h_mode = "patrol"
            else:
                frame = cam.grab(region=region, new_frame_only=False)
                if frame is None:
                    frame = last_frame
                if frame is None:
                    continue
                last_frame = frame
                g_img = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA)
                c_img = crop_frame(frame, 256, crop_box)
                buf.append(g_img)
                crop_buf.append(c_img)

                clip = list(buf); clip = [clip[0]] * (CLIP - len(clip)) + clip
                cclip = list(crop_buf); cclip = [cclip[0]] * (CLIP - len(cclip)) + cclip

                feat_np = enc.encode_dual(np.stack(clip)[None], np.stack(cclip)[None])
                feats = torch.from_numpy(feat_np).to(dev)
                pair = np.concatenate([cclip[-2], cclip[-1]], axis=-1)
                crop_rgb = torch.from_numpy(pair).to(dev).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)

                with torch.no_grad():
                    p_fish = torch.sigmoid(gate_model(feats, crop_rgb)[0]).item()
                    p_catch = torch.sigmoid(judge_model(feats)[0]).item()

                # 1) Catch success detection (2 consecutive steps > threshold, 12s cooldown)
                if catch_cool > 0:
                    catch_cool -= 1
                else:
                    catch_hi = catch_hi + 1 if p_catch > a.judge_threshold else 0
                    if catch_hi >= 2 and len(ep_buf) >= 25:
                        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                        out_dir = os.path.join("data", "recordings", "selfplay", f"fish_ok_{ts}", "processed_5hz_256")
                        save_episode(list(ep_buf)[-150:], out_dir, crop_box)
                        total_catches += 1
                        new_fish_eps += 1
                        catch_hi = 0
                        catch_cool = 60  # 12s cooldown
                        cast_active = False; pending_neg_steps = None
                        h_mode = "patrol"; patrol_cool = 15  # leave the fished-out spot cleanly
                        print(f"🎉 [第 {total_catches} 条] 视觉裁判确认钓上鱼（p_catch={p_catch:.2f}），已保存成功片段 → {out_dir}")

                # 2) Stuck detection & exploration escape during patrol
                if escape_left > 0:
                    escape_left -= 1
                    want_k = set()
                    want_b = set()
                    pb_list = [0.0]; p_rapid = 0.0; rapid = False
                    dx = 120.0 * escape_dir
                    dy = 0.0
                    cur_mode = "escape"
                    patrol_buf.clear()
                else:
                    if patrol_cool > 0:
                        patrol_cool -= 1
                    elif h_mode == "patrol":
                        hi_cnt = hi_cnt + 1 if p_fish > a.gate_on else 0
                        if hi_cnt >= 2:
                            h_mode = "fish"; hi_cnt = lo_cnt = fish_idle = 0
                            cast_active = was_left = False; left_run = cast_wait = 0; pending_neg_steps = None
                            patrol_buf.clear()
                            print(f"  [切换 → 钓鱼] p_fish={p_fish:.2f}")

                    if h_mode == "patrol":
                        cur_mode = "patrol"
                        with torch.no_grad():
                            pout = patrol_policy(feats, crop_rgb) if p_use_cnn else patrol_policy(feats)
                        pk = torch.sigmoid(pout["keys"][0])
                        want_k = {vk for vk, on in zip(p_vks, ((pk > a.key_threshold) & p_allowed).tolist()) if on}
                        want_b = set(); pb_list = [0.0]; p_rapid = 0.0; rapid = False
                        dx, _ = _decode_mouse(pout, p_mxc, p_myc, a, aiming=False)
                        dx = 0.0 if abs(dx) < a.patrol_deadzone else dx * a.patrol_mouse_scale
                        dy = 0.0

                        if 0x57 in want_k and len(ep_buf) >= 10:
                            prev_g = ep_buf[-10]["frame"]
                            diff = float(np.abs(g_img.astype(np.float32) - prev_g.astype(np.float32)).mean())
                            stuck_cnt = stuck_cnt + 1 if diff < a.stuck_diff else 0
                            if stuck_cnt >= 15:  # stuck for 3.0s
                                stuck_cnt = 0
                                escape_left = 8
                                escape_dir = 1 if random.random() < 0.75 else -1
                                total_escapes += 1
                                patrol_buf.clear()
                                print(f"  🧭 检测到卡住（diff={diff:.1f}），触发探索脱困 #{total_escapes}（转向 {'右/海面' if escape_dir > 0 else '左'}）")
                        else:
                            stuck_cnt = 0
                    else:
                        cur_mode = "fish"
                        stuck_cnt = 0
                        with torch.no_grad():
                            out = fish_policy(feats, crop_rgb) if f_use_cnn else fish_policy(feats)
                        pk = torch.sigmoid(out["keys"][0])
                        want_k = {vk for vk, on in zip(f_vks, ((pk > a.key_threshold) & f_allowed).tolist()) if on}
                        pb = torch.sigmoid(out["buttons"][0])
                        pb_list = [round(x, 3) for x in pb.tolist()]
                        want_b = {f_btns[i] for i, on in enumerate((pb > a.button_threshold).tolist()) if on}
                        p_rapid = torch.sigmoid(out["rapid"][0, 0]).item()
                        rapid = p_rapid > a.rapid_threshold
                        if rapid:
                            want_b.discard("left")
                        cur_left = ("left" in want_b)
                        aiming = (cur_left and not rapid)
                        dx, dy = _decode_mouse(out, f_mxc, f_myc, a, aiming=aiming) if aiming else (0.0, 0.0)

                        # Track cast -> wait -> empty-cast detection
                        if rapid:
                            cast_active = False; pending_neg_steps = None; left_run = 0; cast_wait = 0; fish_idle = 0; lo_cnt = 0
                        elif cur_left:
                            left_run += 1
                            fish_idle = 0; lo_cnt = 0
                            if left_run >= 8:  # sustained reel (>1.6s) -> real fish hooked!
                                cast_active = False; pending_neg_steps = None
                            elif not was_left and not cast_active:
                                # Snapshot pre-cast frames in case this turns out to be an empty cast
                                pending_neg_steps = list(ep_buf)[-15:]
                        else:
                            if was_left and 1 <= left_run <= 7 and not cast_active:
                                cast_active = True
                                cast_wait = 0
                            left_run = 0
                            if cast_active:
                                cast_wait += 1
                                if cast_wait >= empty_wait_steps:
                                    # Confirmed empty cast! Retrieve rod, save hard negative, walk away!
                                    if pending_neg_steps and len(pending_neg_steps) >= 8:
                                        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                                        neg_dir = os.path.join("data", "recordings", "selfplay", f"empty_neg_{ts}", "processed_5hz_256")
                                        save_episode(pending_neg_steps, neg_dir, crop_box, force_no_cast=True)
                                        total_negs += 1; new_neg_eps += 1
                                        print(f"🧹 [空竿 #{total_negs}] {a.empty_wait_s:.0f}s 无咬钩 → 自动收竿 + 保存难负样本 → {neg_dir}")
                                    tapper.on.clear(); hands.release_all(); mover.clear()
                                    sendinput.button("left", True); time.sleep(0.12); sendinput.button("left", False)
                                    time.sleep(0.35)
                                    cast_active = was_left = False; cast_wait = fish_idle = lo_cnt = hi_cnt = 0
                                    pending_neg_steps = None
                                    h_mode = "patrol"; patrol_cool = 20  # 4s patrol cooldown to leave empty spot
                                    want_b = set(); want_k = set(); dx = dy = 0.0
                            else:
                                fish_idle += 1
                                lo_cnt = lo_cnt + 1 if p_fish < a.gate_off else 0
                                if lo_cnt >= 5 or fish_idle >= 15:
                                    h_mode = "patrol"; lo_cnt = hi_cnt = fish_idle = 0; patrol_cool = 15
                                    print(f"  [切换 → 巡岛] p_fish={p_fish:.2f}")
                        was_left = cur_left

                wait = t_cap + a.reaction_ms / 1000 - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                if not rapid:
                    tapper.on.clear()
                hands.apply(want_k, want_b)
                if rapid:
                    tapper.on.set()
                mover.set(dx, dy)

                step_rec = dict(t_ns=time.perf_counter_ns(), frame=g_img, crop=c_img, feat=feat_np[0],
                                keys=sorted(want_k), buttons=sorted(want_b), rapid=rapid, dx=dx, dy=dy)
                ep_buf.append(step_rec)

                # Accumulate clean non-stuck patrol segments (100 steps = 20s)
                if cur_mode == "patrol" and stuck_cnt == 0 and (0x57 in want_k):
                    patrol_buf.append(step_rec)
                    if len(patrol_buf) >= 100:
                        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                        out_dir = os.path.join("data", "recordings", "selfplay", f"patrol_ok_{ts}", "processed_5hz_256")
                        save_episode(patrol_buf, out_dir, crop_box)
                        patrol_buf.clear()
                        total_patrols += 1
                        new_patrol_eps += 1
                        print(f"🗺️ 保存顺畅巡岛片段 #{total_patrols}（20s 无卡死）→ {out_dir}")
                elif cur_mode != "patrol":
                    patrol_buf.clear()

                n += 1
                log.write(json.dumps({
                    "t": time.time(), "mode": cur_mode, "p_fish": round(p_fish, 3), "p_catch": round(p_catch, 3),
                    "keys": sorted(want_k), "buttons": sorted(want_b), "p_btn": pb_list,
                    "rapid": rapid, "p_rapid": round(p_rapid, 3), "dx": round(dx), "dy": round(dy),
                }) + "\n")
                log.flush()

                # 3) Periodic safe retrain & hot-reload
                do_gate = (not a.no_retrain) and (new_neg_eps >= a.retrain_neg or new_fish_eps >= a.retrain_fish)
                do_fish = (not a.no_retrain) and (new_fish_eps >= a.retrain_fish or new_neg_eps >= a.retrain_neg)
                do_patrol = (not a.no_retrain) and (new_patrol_eps >= a.retrain_patrol)
                if do_fish or do_patrol or do_gate:
                    tapper.on.clear()
                    hands.release_all()
                    mover.clear()
                    updated = run_retrain(a.policy, a.patrol, a.gate, do_fish, do_patrol, do_gate)
                    if "gate" in updated:
                        gate_model, _ = load_gate(a.gate, dev)
                    if "fish" in updated:
                        fish_policy, ck_fish = load_policy(a.policy, dev)
                        f_mxc = torch.tensor(ck_fish["mx_centers"], device=dev)
                        f_myc = torch.tensor(ck_fish["my_centers"], device=dev)
                        new_fish_eps = 0
                        new_neg_eps = 0
                    if "patrol" in updated:
                        patrol_policy, ck_pat = load_policy(a.patrol, dev)
                        p_mxc = torch.tensor(ck_pat["mx_centers"], device=dev)
                        p_myc = torch.tensor(ck_pat["my_centers"], device=dev)
                        new_patrol_eps = 0
                    next_t = time.perf_counter()

            if active and time.time() - last_print > 10:
                last_print = time.time()
                print(f"  {n} 步 [{cur_mode} pf={p_fish:.2f} pc={p_catch:.2f}] 按住 {sorted(window_key_names(hands.keys))} "
                      f"已钓 {total_catches} 条 / 空竿负样本 {total_negs} / 巡岛 {total_patrols} 段 / 脱困 {total_escapes} 次")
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
        print(f"已退出，所有按键已松开。本次自玩统计：钓上 {total_catches} 条，巡岛 {total_patrols} 段，脱困 {total_escapes} 次。")


if __name__ == "__main__":
    main()
