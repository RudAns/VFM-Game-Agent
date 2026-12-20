"""Let the trained policy play: screen -> V-JEPA 2 -> policy -> keyboard / mouse.

    python -m agent.play --window "星布谷地" --policy models/policy.pt

Runs as administrator when the game does. Starts PAUSED.
    F8   start / pause the agent (pausing releases every key and button)
    Ctrl+C in this console to quit
The agent only acts while the game window is in front; switching away pauses it.

Human-level limits (all adjustable):
    --hz 5            decisions per second (one per 200 ms, as in training)
    --reaction-ms 150 nothing is pressed earlier than this after the frame it reacts to
    --apm 400         at most this many key / button presses per minute (a person tapping
                      during the fishing minigame reaches ~360)
    mouse motion is spread smoothly over each 200 ms step instead of jumping; the move is
    sampled (--mouse-temp-aim) only while the left button is held to aim, else the most likely bin
    rapid clicking (policies with a rapid head): the policy only decides "tap fast now";
    a tapper thread then clicks ~6 times / s (down 100 ms, up 70 ms, +-20 ms jitter)
"""
import argparse
import collections
import json
import os
import random
import signal
import threading
import time
from datetime import datetime

import numpy as np
import torch

from recorder import window
from recorder.rawinput import RawInputListener

from . import sendinput
from .encoder import CLIP, CROP_BOX, Encoder, crop_frame
from .policy import load as load_policy

VK_F8 = 0x77
BLOCKED = {0x5B, 0x5C, 0x5D, 0x77, 0x78, 0x79, 0x1B}   # Win keys, Apps, F8-F10, Esc
BUTTONS = ["left", "right", "middle", "x1", "x2"]


class Mover(threading.Thread):
    """Spreads each step's mouse motion over the step in small, even moves."""

    def __init__(self, step_s, ticks=10):
        super().__init__(daemon=True, name="mover")
        self.step_s, self.ticks = step_s, ticks
        self.lock = threading.Lock()
        self.rem = [0.0, 0.0, 0]
        self.alive = True

    def set(self, dx, dy):
        with self.lock:
            self.rem = [float(dx), float(dy), self.ticks]

    def clear(self):
        with self.lock:
            self.rem = [0.0, 0.0, 0]

    def run(self):
        dt = self.step_s / self.ticks
        carry = [0.0, 0.0]
        while self.alive:
            with self.lock:
                dx, dy, k = self.rem
                if k > 0:
                    sx, sy = dx / k, dy / k
                    self.rem = [dx - sx, dy - sy, k - 1]
                else:
                    sx = sy = 0.0
            if sx or sy:
                carry[0] += sx; carry[1] += sy
                ix, iy = int(carry[0]), int(carry[1])
                carry[0] -= ix; carry[1] -= iy
                sendinput.move(ix, iy)
            time.sleep(dt)


class Hands:
    """Current key / button state, with an APM budget on new presses."""

    def __init__(self, apm):
        self.keys, self.buttons = set(), set()
        self.apm = apm
        self.presses = collections.deque()
        self.lock = threading.Lock()      # the tapper thread spends from the same budget

    def _budget(self):
        with self.lock:
            now = time.time()
            while self.presses and now - self.presses[0] > 60:
                self.presses.popleft()
            return len(self.presses) < self.apm

    def spend(self):
        """Take one press from the APM budget; False if none is left."""
        with self.lock:
            now = time.time()
            while self.presses and now - self.presses[0] > 60:
                self.presses.popleft()
            if len(self.presses) >= self.apm:
                return False
            self.presses.append(now)
            return True

    def apply(self, want_keys, want_buttons):
        for vk in self.keys - want_keys:
            sendinput.key(vk, False); self.keys.discard(vk)
        for b in self.buttons - want_buttons:
            sendinput.button(b, False); self.buttons.discard(b)
        for vk in want_keys - self.keys:
            if self._budget():
                sendinput.key(vk, True); self.keys.add(vk); self.presses.append(time.time())
        for b in want_buttons - self.buttons:
            if self._budget():
                sendinput.button(b, True); self.buttons.add(b); self.presses.append(time.time())

    def release_all(self):
        self.apply(set(), set())

    def current_apm(self):
        self._budget()
        return len(self.presses)


class Tapper(threading.Thread):
    """Clicks the left button quickly while on: down ~75 ms, up ~55 ms (~6.5 clicks/s, matching human red-line)."""

    def __init__(self, hands, down_s=0.075, up_s=0.055, jitter_s=0.015):
        super().__init__(daemon=True, name="tapper")
        self.hands, self.down_s, self.up_s, self.jitter_s = hands, down_s, up_s, jitter_s
        self.on = threading.Event()
        self._in_click = threading.Event()
        self.alive = True
        self.taps = 0

    def _sleep(self, base):
        time.sleep(max(0.02, base + random.uniform(-self.jitter_s, self.jitter_s)))

    def stop_and_wait(self):
        """Stop tapping and wait until any in-flight button-down has cleanly released, preventing race with Hands."""
        self.on.clear()
        deadline = time.perf_counter() + 0.25
        while self._in_click.is_set() and time.perf_counter() < deadline:
            time.sleep(0.005)

    def run(self):
        while self.alive:
            if not self.on.wait(0.02):
                continue
            if not self.hands.spend():
                time.sleep(0.03)
                continue
            self._in_click.set()
            try:
                sendinput.button("left", True)
                self._sleep(self.down_s)
                sendinput.button("left", False)
                self.taps += 1
            finally:
                self._in_click.clear()
            if self.on.is_set():
                self._sleep(self.up_s)


def _decode_mouse(out, mxc, myc, a, aiming):
    if a.mouse_mode == "expected":
        dx = (torch.softmax(out["mx"][0], 0) * mxc).sum().item() * a.mouse_scale
        dy = (torch.softmax(out["my"][0], 0) * myc).sum().item() * a.mouse_scale
        if abs(dx) < a.mouse_deadzone:
            dx = 0.0
        if abs(dy) < a.mouse_deadzone:
            dy = 0.0
        return dx, dy
    if a.mouse_mode == "sample" and (temp := a.mouse_temp_aim if aiming else a.mouse_temp) > 0:
        bx = torch.multinomial(torch.softmax(out["mx"][0] / temp, 0), 1).item()
        by = torch.multinomial(torch.softmax(out["my"][0] / temp, 0), 1).item()
        return mxc[bx].item() * a.mouse_scale, myc[by].item() * a.mouse_scale
    bx, by = out["mx"][0].argmax().item(), out["my"][0].argmax().item()
    return mxc[bx].item() * a.mouse_scale, myc[by].item() * a.mouse_scale


def main():
    ap = argparse.ArgumentParser(description="让策略网络自己玩")
    ap.add_argument("--window", required=True)
    ap.add_argument("--policy", default=os.path.join("models", "policy.pt"))
    ap.add_argument("--patrol", default="", help="可选：分层模式下的纯巡岛策略路径（需同时配合 --gate）")
    ap.add_argument("--gate", default="", help="可选：分层模式下的视觉有鱼门控网络路径（models/fish_gate.pt）")
    ap.add_argument("--gate-on", type=float, default=0.65, help="门控连续 2 步超过该概率切入钓鱼模式")
    ap.add_argument("--gate-off", type=float, default=0.30, help="门控连续 5 步低于该概率且未拉鱼时切回巡岛模式")
    ap.add_argument("--patrol-mouse-scale", type=float, default=0.55, help="巡岛水平转向阻尼，防止过度左拐冲进山坡")
    ap.add_argument("--patrol-deadzone", type=float, default=12.0, help="巡岛微小水平偏置死区")
    ap.add_argument("--aim-only-mouse", action="store_true", help="纯钓鱼模式：仅按住左键瞄准时移动鼠标，其余时间锁定视角")
    ap.add_argument("--cache-dir", default="models")
    ap.add_argument("--reaction-ms", type=int, default=150)
    ap.add_argument("--apm", type=int, default=400)
    ap.add_argument("--rapid-threshold", type=float, default=0.82, help="连点概率超过它就开始连点")
    ap.add_argument("--key-threshold", type=float, default=0.5)
    ap.add_argument("--button-threshold", type=float, default=0.6, help="鼠标按钮（如左键抛竿/拉鱼）触发阈值，略高于 0.5 可减少空水面误抛")
    ap.add_argument("--mouse-mode", choices=["expected", "sample", "argmax"], default="expected",
                    help="鼠标输出方式：expected = 按概率加权期望（平滑转向+瞄准，默认），sample = 温度采样，argmax = 取最高档")
    ap.add_argument("--mouse-deadzone", type=float, default=3.0, help="expected 模式下小于该像素的微小抖动归零")
    ap.add_argument("--mouse-temp", type=float, default=0.0, help="sample 模式下不瞄准时的采样温度")
    ap.add_argument("--mouse-temp-aim", type=float, default=0.7,
                    help="sample 模式下按住左键（非连点）拖瞄准圈时的采样温度")
    ap.add_argument("--mouse-scale", type=float, default=1.0)
    a = ap.parse_args()

    hwnd, title = window.find_window(a.window)
    if window.window_is_elevated(hwnd) and not window.is_self_admin():
        raise SystemExit("游戏以管理员权限运行，本程序也必须以管理员权限运行。")
    l, t, r, b = window.client_rect(hwnd)
    if r - l <= 0 or b - t <= 0:
        print("游戏窗口是最小化的，请把它还原（点一下任务栏上的游戏）……")
        while r - l <= 0 or b - t <= 0:
            time.sleep(0.5)
            l, t, r, b = window.client_rect(hwnd)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    policy, ck = load_policy(a.policy, dev)
    hier = bool(a.patrol and a.gate)
    patrol_policy = patrol_ck = gate_model = None
    p_vks = p_allowed = p_mxc = p_myc = None
    p_use_cnn = False
    if hier:
        from .train_gate import load_gate
        patrol_policy, patrol_ck = load_policy(a.patrol, dev)
        gate_model, _ = load_gate(a.gate, dev)
        p_vks = patrol_ck["vk"]
        p_allowed = torch.tensor([vk not in BLOCKED for vk in p_vks], device=dev)
        p_mxc = torch.tensor(patrol_ck["mx_centers"], device=dev)
        p_myc = torch.tensor(patrol_ck["my_centers"], device=dev)
        p_use_cnn = bool(patrol_ck.get("use_crop_cnn", False) or patrol_ck.get("arch", {}).get("use_crop_cnn", False))

    dual = bool(ck.get("dual", False))
    use_crop_cnn = bool(ck.get("use_crop_cnn", False) or ck.get("arch", {}).get("use_crop_cnn", False))
    need_crop = dual or use_crop_cnn or hier or p_use_cnn
    temporal = ck.get("temporal", "mean")
    crop_box = tuple(ck.get("crop_box") or CROP_BOX)
    enc = Encoder(cache_dir=a.cache_dir, grid=ck.get("grid", 4), temporal=temporal)
    vks = ck["vk"]
    btn_names = ck.get("buttons", BUTTONS)           # older checkpoints: all five buttons
    use_mouse = ck.get("use_mouse", True)
    has_rapid = ck.get("has_rapid", False)
    recurrent = bool(ck.get("recurrent", False))   # end-to-end GRU policy: carries memory between steps
    use_fish = bool(ck.get("use_fish", False))     # extra input: DINOv2 fish-finder heatmap, same pipeline as agent.extract_fish
    finder = None
    if use_fish:
        from .extract_fish import FishFinder
        finder = FishFinder(ck.get("fish_head") or os.path.join("models", "fish_head_dino.pt"), cache_dir=a.cache_dir, device=dev)
    fish_t = None
    ms_enc = ms_fish = 0.0
    h_mem = None
    allowed = torch.tensor([vk not in BLOCKED for vk in vks], device=dev)
    mxc = torch.tensor(ck["mx_centers"], device=dev)
    myc = torch.tensor(ck["my_centers"], device=dev)
    hz = ck.get("hz", 5)
    step = 1.0 / hz
    from dataset.build import vk_name
    mode_desc = "分层(巡岛+门控+钓鱼)" if hier else "单策略"
    print(f"窗口：{title}  {r - l}x{b - t}；模式 {mode_desc}；按键 {[vk_name(v) for v in vks]}，按钮 {btn_names}，"
          f"鼠标移动 {'开(' + a.mouse_mode + ')' if use_mouse else '关'}，连点 {'开' if has_rapid else '关'}，"
          f"双流裁图 {'开' if dual else '关'}，像素CNN {'开' if use_crop_cnn else '关'}；设备 {dev}")

    import cv2
    import dxcam
    cam = dxcam.create(output_color="RGB")
    region = (l, t, r, b)
    last_frame = None

    state = {"run": False}
    ctl_lock = threading.Lock()
    ctl_events = []   # F8 toggles, perf_counter_ns (same clock as the recorder) -> logged for agent.dagger_mask

    def on_event(ev):
        if ev["type"] == "key" and ev["vk"] == VK_F8 and ev["down"]:
            state["run"] = not state["run"]
            with ctl_lock:
                ctl_events.append({"ev": "run", "on": state["run"], "t_ns": ev["t"]})
            print("▶ Agent 开始" if state["run"] else "⏸ Agent 暂停")

    listener = RawInputListener(on_event)
    listener.start()
    hands, mover = Hands(a.apm), Mover(step)
    mover.start()
    tapper = Tapper(hands)
    tapper.start()
    if hasattr(signal, "SIGBREAK"):   # closing the console window -> clean exit (release keys, close log)
        signal.signal(signal.SIGBREAK, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    os.makedirs("logs", exist_ok=True)
    log = open(os.path.join("logs", f"play_{datetime.now():%Y%m%d_%H%M%S}.jsonl"), "w", encoding="utf-8")
    log.write(json.dumps({"ev": "start", "on": False, "t_ns": time.perf_counter_ns(), "policy": a.policy}) + "\n")
    log.flush()

    def flush_ctl():
        with ctl_lock:
            evs = list(ctl_events); ctl_events.clear()
        for e in evs:
            log.write(json.dumps(e) + "\n")
        if evs:
            log.flush()
    buf = collections.deque(maxlen=CLIP)
    crop_buf = collections.deque(maxlen=CLIP) if need_crop else None
    lat, last_print, n = collections.deque(maxlen=50), time.time(), 0
    h_mode = "patrol" if hier else "fish"
    hi_cnt = lo_cnt = fish_idle = 0
    print("已就绪，处于暂停状态。点回游戏按 F8 开始/暂停，控制台 Ctrl+C 退出。")

    try:
        next_t = time.perf_counter()
        while True:
            next_t += step
            t_cap = time.perf_counter()
            flush_ctl()
            active = state["run"] and window.foreground() == hwnd
            if not active:
                tapper.on.clear()
                if hands.keys or hands.buttons:
                    hands.release_all()
                mover.clear()
                hi_cnt = lo_cnt = fish_idle = 0
                h_mem = None                      # paused / unfocused: start memory fresh
                if hier:
                    h_mode = "patrol"
            else:
                frame = cam.grab(region=region, new_frame_only=False)
                if frame is None:
                    frame = last_frame
                if frame is None:
                    continue
                last_frame = frame
                buf.append(cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA))
                if need_crop:
                    crop_buf.append(crop_frame(frame, 256, crop_box))
                clip = list(buf)
                clip = [clip[0]] * (CLIP - len(clip)) + clip
                cclip = None
                if need_crop:
                    cclip = list(crop_buf)
                    cclip = [cclip[0]] * (CLIP - len(cclip)) + cclip
                t_enc = time.perf_counter()
                if dual:
                    feats = torch.from_numpy(enc.encode_dual(np.stack(clip)[None], np.stack(cclip)[None])).to(dev)
                else:
                    feats = torch.from_numpy(enc(np.stack(clip)[None])).to(dev)
                ms_enc = (time.perf_counter() - t_enc) * 1000
                if finder is not None:
                    t_f = time.perf_counter()
                    fish_t = torch.from_numpy(finder([frame])).to(dev)
                    ms_fish = (time.perf_counter() - t_f) * 1000
                crop_rgb = None
                if use_crop_cnn or hier or p_use_cnn:
                    pair = np.concatenate([cclip[-2], cclip[-1]], axis=-1)
                    crop_rgb = torch.from_numpy(pair).to(dev).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)

                p_fish = 1.0
                if hier:
                    with torch.no_grad():
                        p_fish = torch.sigmoid(gate_model(feats, crop_rgb)[0]).item()
                    if h_mode == "patrol":
                        hi_cnt = hi_cnt + 1 if p_fish > a.gate_on else 0
                        if hi_cnt >= 2:
                            h_mode = "fish"; hi_cnt = lo_cnt = fish_idle = 0
                            print(f"  [切换 → 钓鱼模式] p_fish={p_fish:.2f}")

                if hier and h_mode == "patrol":
                    with torch.no_grad():
                        pout = patrol_policy(feats, crop_rgb) if p_use_cnn else patrol_policy(feats)
                    pk = torch.sigmoid(pout["keys"][0])
                    want_k = {vk for vk, on in zip(p_vks, ((pk > a.key_threshold) & p_allowed).tolist()) if on}
                    want_b = set()
                    pb_list = [0.0]
                    p_rapid = 0.0
                    rapid = False
                    dx, _ = _decode_mouse(pout, p_mxc, p_myc, a, aiming=False)
                    dx = 0.0 if abs(dx) < a.patrol_deadzone else dx * a.patrol_mouse_scale
                    dy = 0.0  # lock vertical pitch during patrol so horizon stays steady on the ocean
                else:
                    with torch.no_grad():
                        if recurrent:
                            out = policy(feats, crop_rgb if use_crop_cnn else None, h_mem, fish_t)
                            h_mem = out["h"]
                        else:
                            out = policy(feats, crop_rgb) if use_crop_cnn else policy(feats)
                    pk = torch.sigmoid(out["keys"][0])
                    want_k = {vk for vk, on in zip(vks, ((pk > a.key_threshold) & allowed).tolist()) if on}
                    pb = torch.sigmoid(out["buttons"][0])
                    pb_list = [round(x, 3) for x in pb.tolist()]
                    want_b = {btn_names[i] for i, on in enumerate((pb > a.button_threshold).tolist()) if on}
                    p_rapid = torch.sigmoid(out["rapid"][0, 0]).item() if has_rapid else 0.0
                    rapid = p_rapid > a.rapid_threshold
                    if rapid:
                        want_b.discard("left")      # the tapper owns the left button while rapid-clicking
                    aiming = ("left" in want_b and not rapid)
                    if not use_mouse or ((hier or a.aim_only_mouse) and not aiming):
                        dx = dy = 0.0
                    else:
                        dx, dy = _decode_mouse(out, mxc, myc, a, aiming=aiming)
                    if hier:
                        if rapid or "left" in want_b:
                            fish_idle = 0
                            lo_cnt = 0
                        else:
                            fish_idle += 1
                            lo_cnt = lo_cnt + 1 if p_fish < a.gate_off else 0
                            if lo_cnt >= 5 or fish_idle >= 15:
                                h_mode = "patrol"; lo_cnt = hi_cnt = fish_idle = 0
                                print(f"  [切换 → 巡岛模式] p_fish={p_fish:.2f}")

                wait = t_cap + a.reaction_ms / 1000 - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                lat.append(time.perf_counter() - t_cap)
                if not rapid:
                    tapper.on.clear()
                hands.apply(want_k, want_b)
                if rapid:
                    tapper.on.set()
                if use_mouse or hier:
                    mover.set(dx, dy)
                n += 1
                rec = {"t": time.time(), "t_ns": time.perf_counter_ns(), "keys": sorted(want_k), "buttons": sorted(want_b),
                       "p_btn": pb_list, "rapid": rapid, "p_rapid": round(p_rapid, 3),
                       "dx": round(dx), "dy": round(dy)}
                rec["ms_step"] = round(lat[-1] * 1000); rec["ms_enc"] = round(ms_enc)
                if finder is not None:
                    rec["ms_fish"] = round(ms_fish); rec["fish_conf"] = round(float(fish_t.max()), 3)
                if hier:
                    rec["mode"] = h_mode
                    rec["p_fish"] = round(p_fish, 3)
                log.write(json.dumps(rec) + "\n")
                log.flush()
            if active and time.time() - last_print > 5:
                last_print = time.time()
                mtag = f"[{h_mode} p_fish={p_fish:.2f}] " if hier else ""
                print(f"  {n} 步  {mtag}按住 {sorted(window_key_names(hands.keys))}  APM {hands.current_apm()}  "
                      f"反应延迟 {np.mean(lat) * 1000:.0f} ms  连点 {'开' if tapper.on.is_set() else '关'}（共 {tapper.taps} 下）")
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
        time.sleep(0.25)                  # let a tap in progress finish its release
        sendinput.button("left", False)
        mover.alive = False
        mover.clear()
        hands.release_all()
        cam.release()
        listener.stop()
        flush_ctl()
        log.write(json.dumps({"ev": "end", "on": False, "t_ns": time.perf_counter_ns()}) + "\n")
        log.close()
        print("已退出，所有按键已松开。")


def window_key_names(vks):
    from dataset.build import vk_name
    return [vk_name(v) for v in vks]


if __name__ == "__main__":
    main()
