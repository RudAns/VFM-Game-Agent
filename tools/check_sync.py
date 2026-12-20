"""Check a recorded segment: frame timing, input stats, and an overlay video.

    python tools/check_sync.py data/recordings/<task>/<segment>
    python tools/check_sync.py <segment> --overlay 10 20   # overlay seconds 10-20

The overlay video draws the keys held and the mouse motion of each frame onto the
picture. Watch it slowly: when W goes down, the character should start moving within
a frame or two; when the mouse moves right, the camera should turn right at once.
"""
import argparse
import csv
import json
import os
import statistics

VK_NAMES = {0x01: "LMB", 0x08: "Back", 0x09: "Tab", 0x0D: "Enter", 0x10: "Shift", 0x11: "Ctrl",
            0x12: "Alt", 0x1B: "Esc", 0x20: "Space", 0x25: "Left", 0x26: "Up", 0x27: "Right",
            0x28: "Down", 0xA0: "LShift", 0xA1: "RShift", 0xA2: "LCtrl", 0xA3: "RCtrl"}


def vk_name(vk):
    if 0x30 <= vk <= 0x39 or 0x41 <= vk <= 0x5A:
        return chr(vk)
    if 0x70 <= vk <= 0x87:
        return f"F{vk - 0x6F}"
    return VK_NAMES.get(vk, f"VK{vk:02X}")


def load(seg):
    with open(os.path.join(seg, "frames.csv"), encoding="utf-8") as f:
        frames = [(int(r["frame_idx"]), int(r["t_ns"]), r["focused"] == "1") for r in csv.DictReader(f)]
    with open(os.path.join(seg, "input.jsonl"), encoding="utf-8") as f:
        events = [json.loads(line) for line in f if line.strip()]
    with open(os.path.join(seg, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    return frames, events, meta


def report(frames, events, meta):
    fps = meta["fps"]
    gaps = [(b[1] - a[1]) / 1e6 for a, b in zip(frames, frames[1:])]
    expect = 1000 / fps
    late = sum(g > expect * 1.5 for g in gaps)
    dur = (frames[-1][1] - frames[0][1]) / 1e9 if len(frames) > 1 else 0
    print(f"任务 {meta['task']}  {'成功' if meta.get('success') else '失败'}  {meta['width']}x{meta['height']}  编码器 {meta['codec']}")
    print(f"帧数 {len(frames)}，时长 {dur:.1f} s，实际帧率 {(len(frames) - 1) / dur if dur else 0:.1f} fps（目标 {fps}）")
    if gaps:
        print(f"帧间隔 中位数 {statistics.median(gaps):.1f} ms，最大 {max(gaps):.1f} ms，超过 1.5 倍的间隔 {late} 个")
    print(f"编码丢帧 {meta.get('encoder_dropped', 0)}，窗口失焦帧 {sum(not f[2] for f in frames)}")
    kinds = {}
    for e in events:
        kinds[e["type"]] = kinds.get(e["type"], 0) + 1
    print("输入事件：" + "，".join(f"{k} {v}" for k, v in sorted(kinds.items())))
    if events and frames:
        before = sum(e["t"] < frames[0][1] for e in events)
        after = sum(e["t"] > frames[-1][1] for e in events)
        print(f"落在首帧之前的事件 {before}，末帧之后 {after}（应接近 0）")
    if any(e.get("abs") for e in events if e["type"] == "move"):
        print("注意：有绝对坐标的鼠标移动（远程桌面或触控板），这类数据不适合训练。")


def overlay(seg, frames, events, t0, t1):
    import av
    import cv2
    import numpy as np
    start_ns = frames[0][1]
    held, ei, out_path = set(), 0, os.path.join(seg, f"overlay_{t0:g}-{t1:g}s.mp4")
    src = av.open(os.path.join(seg, "video.mp4"))
    dst = av.open(out_path, "w")
    vs = src.streams.video[0]
    os_ = dst.add_stream("libx264", rate=int(round(float(vs.average_rate or 30))))
    os_.codec_context.width, os_.codec_context.height = vs.codec_context.width, vs.codec_context.height
    os_.codec_context.pix_fmt = "yuv420p"
    prev_t = start_ns
    for i, frame in enumerate(src.decode(vs)):
        if i >= len(frames):
            break
        t = frames[i][1]
        dx = dy = 0
        while ei < len(events) and events[ei]["t"] <= t:
            e = events[ei]
            if e["type"] == "key":
                (held.add if e["down"] else held.discard)(vk_name(e["vk"]))
            elif e["type"] == "btn":
                (held.add if e["down"] else held.discard)(e["button"].upper() + "MB")
            elif e["type"] == "move" and e["t"] > prev_t:
                dx += e["dx"]; dy += e["dy"]
            ei += 1
        prev_t = t
        sec = (t - start_ns) / 1e9
        if sec < t0:
            continue
        if sec > t1:
            break
        img = np.ascontiguousarray(frame.to_ndarray(format="rgb24"))
        cv2.rectangle(img, (0, 0), (520, 92), (0, 0, 0), -1)
        cv2.putText(img, f"#{i}  {sec:6.2f}s", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(img, "keys: " + " ".join(sorted(held)), (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 220, 0), 2)
        cv2.putText(img, f"mouse dx {dx:+d} dy {dy:+d}", (12, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cx, cy = img.shape[1] // 2, img.shape[0] // 2
        cv2.arrowedLine(img, (cx, cy), (cx + max(-300, min(300, dx * 3)), cy + max(-300, min(300, dy * 3))), (0, 255, 255), 3)
        nf = av.VideoFrame.from_ndarray(img, format="rgb24")
        for p in os_.encode(nf):
            dst.mux(p)
    for p in os_.encode():
        dst.mux(p)
    dst.close(); src.close()
    print(f"叠加视频：{out_path}")


def main():
    ap = argparse.ArgumentParser(description="检查一段录制的同步情况")
    ap.add_argument("segment")
    ap.add_argument("--overlay", nargs=2, type=float, metavar=("START_S", "END_S"))
    a = ap.parse_args()
    frames, events, meta = load(a.segment)
    report(frames, events, meta)
    if a.overlay:
        overlay(a.segment, frames, events, *a.overlay)


if __name__ == "__main__":
    main()
