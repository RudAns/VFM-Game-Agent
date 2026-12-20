"""Turn a recorded segment into training steps: small frames + per-step actions.

    python -m dataset.build data/recordings/test/20261216_202523 --hz 5 --size 256

Writes <segment>/processed_<hz>hz_<size>/:
    frames.npy    uint8 [N, size, size, 3]  the frame at the start of each step (whole window, squashed)
    actions.npz   per step: t_ns, frame_idx, focused, keys_held [N,K], keys_down [N,K],
                  buttons_held [N,5], buttons_down [N,5], mouse [N,2] (dx, dy summed), wheel [N],
                  rapid_click [N] (left button tapped quickly, see mark_rapid; those steps are not "held")
    vocab.json    key names for the K columns, buttons, hz, size, source segment

Step i covers [t_i, t_i + 1/hz). Its frame is what the player saw at t_i; its action is
what the player did during the step. Predicting step i's action from frames <= i is the
behavior-cloning target.
"""
import argparse
import csv
import json
import os

import numpy as np

BUTTONS = ["left", "right", "middle", "x1", "x2"]
RAPID_PRESS_S = 0.15   # a left press shorter than this is a tap
RAPID_WINDOW_S = 0.5   # step i is rapid-clicking if >= RAPID_MIN taps start within +-this of its centre
RAPID_MIN = 3


def vk_name(vk):
    if 0x30 <= vk <= 0x39 or 0x41 <= vk <= 0x5A:
        return chr(vk)
    if 0x70 <= vk <= 0x87:
        return f"F{vk - 0x6F}"
    names = {0x08: "Back", 0x09: "Tab", 0x0D: "Enter", 0x10: "Shift", 0x11: "Ctrl", 0x12: "Alt",
             0x1B: "Esc", 0x20: "Space", 0x25: "Left", 0x26: "Up", 0x27: "Right", 0x28: "Down",
             0xA0: "LShift", 0xA1: "RShift", 0xA2: "LCtrl", 0xA3: "RCtrl", 0xA4: "LAlt", 0xA5: "RAlt",
             0xC0: "`", 0xBA: ";", 0xDE: "'", 0xBC: ",", 0xBE: ".", 0xBF: "/"}
    return names.get(vk, f"VK{vk:02X}")


def load_segment(seg):
    with open(os.path.join(seg, "frames.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    t = np.array([int(r["t_ns"]) for r in rows], dtype=np.int64)
    focused = np.array([r["focused"] == "1" for r in rows])
    with open(os.path.join(seg, "input.jsonl"), encoding="utf-8") as f:
        events = [json.loads(line) for line in f if line.strip()]
    events.sort(key=lambda e: e["t"])
    return t, focused, events


def build_actions(frame_t, focused, events, hz):
    step_ns = int(1e9 / hz)
    starts = np.arange(frame_t[0], frame_t[-1] - step_ns + 1, step_ns, dtype=np.int64)
    n = len(starts)
    frame_idx = np.clip(np.searchsorted(frame_t, starts, side="right") - 1, 0, len(frame_t) - 1)

    keys = sorted({e["vk"] for e in events if e["type"] == "key"})
    kcol = {vk: i for i, vk in enumerate(keys)}
    K = len(keys)
    keys_held = np.zeros((n, K), bool)
    keys_down = np.zeros((n, K), bool)
    btn_held = np.zeros((n, 5), bool)
    btn_down = np.zeros((n, 5), bool)
    mouse = np.zeros((n, 2), np.int32)
    wheel = np.zeros(n, np.int32)

    held_k, held_b = set(), set()
    ei = 0
    while ei < len(events) and events[ei]["t"] < starts[0]:  # state before the first step
        e = events[ei]
        if e["type"] == "key":
            (held_k.add if e["down"] else held_k.discard)(e["vk"])
        elif e["type"] == "btn":
            (held_b.add if e["down"] else held_b.discard)(e["button"])
        ei += 1
    for i, s in enumerate(starts):
        end = s + step_ns
        # "held" = held at any moment of the step, so a quick tap inside the step still counts
        for vk in held_k:
            keys_held[i, kcol[vk]] = True
        for b in held_b:
            btn_held[i, BUTTONS.index(b)] = True
        while ei < len(events) and events[ei]["t"] < end:
            e = events[ei]
            if e["type"] == "key":
                c = kcol[e["vk"]]
                if e["down"]:
                    held_k.add(e["vk"]); keys_down[i, c] = True; keys_held[i, c] = True
                else:
                    held_k.discard(e["vk"])
            elif e["type"] == "btn":
                c = BUTTONS.index(e["button"])
                if e["down"]:
                    held_b.add(e["button"]); btn_down[i, c] = True; btn_held[i, c] = True
                else:
                    held_b.discard(e["button"])
            elif e["type"] == "move" and not e.get("abs"):
                mouse[i, 0] += e["dx"]; mouse[i, 1] += e["dy"]
            elif e["type"] == "wheel" and not e.get("horizontal"):
                wheel[i] += e["delta"]
            ei += 1

    return dict(t_ns=starts, frame_idx=frame_idx, focused=focused[frame_idx],
                keys_held=keys_held, keys_down=keys_down, buttons_held=btn_held,
                buttons_down=btn_down, mouse=mouse, wheel=wheel), keys


def mark_rapid(acts, events, hz):
    """Mark steps inside a burst of quick left-button taps (e.g. the fishing tension minigame).
    Those steps get rapid_click=True and buttons_held[left]=False, so "hold" and "tap fast"
    are separate targets."""
    taps, down_t = [], None
    for e in events:
        if e["type"] == "btn" and e["button"] == "left":
            if e["down"]:
                down_t = e["t"]
            elif down_t is not None:
                if e["t"] - down_t < RAPID_PRESS_S * 1e9:
                    taps.append(down_t)
                down_t = None
    taps = np.array(sorted(taps), np.int64)
    centre = acts["t_ns"] + int(0.5e9 / hz)
    w = int(RAPID_WINDOW_S * 1e9)
    count = np.searchsorted(taps, centre + w, side="right") - np.searchsorted(taps, centre - w, side="left")
    rapid = count >= RAPID_MIN
    acts["rapid_click"] = rapid
    li = BUTTONS.index("left")
    acts["buttons_held"][rapid, li] = False
    acts["buttons_down"][rapid, li] = False
    return len(taps)


def extract_frames(video_path, wanted, size, crop_box=None):
    """Decode the video once (multi-threaded) and keep the wanted frame indices, resized to size x size.
    If crop_box=(x1, y1, x2, y2) is given, also returns high-res fovea crops of the same frames."""
    import av
    import cv2
    from agent.encoder import crop_frame
    order = np.unique(wanted)
    pos = {f: i for i, f in enumerate(order)}
    out = np.zeros((len(order), size, size, 3), np.uint8)
    crops = np.zeros((len(order), size, size, 3), np.uint8) if crop_box is not None else None
    nxt = 0
    with av.open(video_path) as c:
        c.streams.video[0].thread_type = "AUTO"
        for i, fr in enumerate(c.decode(video=0)):
            if nxt >= len(order):
                break
            if i == order[nxt]:
                img = fr.to_ndarray(format="rgb24")
                idx = pos[i]
                out[idx] = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
                if crops is not None:
                    crops[idx] = crop_frame(img, size=size, box=crop_box)
                nxt += 1
    if nxt < len(order):
        raise RuntimeError(f"视频只解出 {nxt}/{len(order)} 个需要的帧")
    remap = [pos[f] for f in wanted]
    return (out[remap], crops[remap]) if crops is not None else (out[remap], None)


def main():
    from agent.encoder import CROP_BOX
    ap = argparse.ArgumentParser(description="录制段 → 训练步")
    ap.add_argument("segment")
    ap.add_argument("--hz", type=float, default=5)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--no-frames", action="store_true", help="只算动作，不解码视频")
    ap.add_argument("--no-crop", action="store_true", help="不生成高清局部裁图 crops.npy")
    a = ap.parse_args()

    crop_box = None if a.no_crop else CROP_BOX
    frame_t, focused, events = load_segment(a.segment)
    acts, keys = build_actions(frame_t, focused, events, a.hz)
    n_taps = mark_rapid(acts, events, a.hz)
    out = os.path.join(a.segment, f"processed_{a.hz:g}hz_{a.size}")
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "actions.npz"), **acts)
    vocab = {"keys": [vk_name(k) for k in keys], "vk": keys, "buttons": BUTTONS,
             "hz": a.hz, "size": a.size, "segment": os.path.abspath(a.segment)}
    if crop_box is not None:
        vocab["crop_box"] = list(crop_box)
    with open(os.path.join(out, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)
    n = len(acts["t_ns"])
    print(f"{n} 步（{a.hz:g} Hz），按键词表 {len(keys)} 个：{' '.join(vk_name(k) for k in keys)}")
    kh = acts["keys_held"].any(1).mean() if keys else 0
    mv = (np.abs(acts["mouse"]).sum(1) > 0).mean()
    print(f"有按键的步 {kh:.0%}，有鼠标移动的步 {mv:.0%}，有点击的步 {acts['buttons_down'].any(1).mean():.0%}，"
          f"失焦步 {(~acts['focused']).mean():.0%}")
    print(f"左键短按（<{RAPID_PRESS_S * 1000:.0f} ms）{n_taps} 次，连点步 {acts['rapid_click'].sum()} 个"
          f"（{acts['rapid_click'].mean():.1%}）；按住左键的步 {acts['buttons_held'][:, 0].mean():.0%}")
    if not a.no_frames:
        frames, crops = extract_frames(os.path.join(a.segment, "video.mp4"), acts["frame_idx"], a.size, crop_box)
        np.save(os.path.join(out, "frames.npy"), frames)
        print(f"帧 {frames.shape}，{frames.nbytes / 1e6:.0f} MB")
        if crops is not None:
            np.save(os.path.join(out, "crops.npy"), crops)
            print(f"局部裁图 {crops.shape}（区域 {crop_box}），{crops.nbytes / 1e6:.0f} MB")
    print(f"→ {out}")


if __name__ == "__main__":
    main()
