"""DAgger corrections: mark which steps of a recording the HUMAN was in control of.

    python -m agent.dagger_mask <recording_segment> [--play-log logs/play_xxx.jsonl] [--margin 0.4]

While agent.play runs, the recorder also captures the agent's own injected key/mouse events,
so those steps must not become training labels. agent.play logs every F8 pause/resume with
time.perf_counter_ns(), the same clock as the recorder's frames.csv / input.jsonl, so we can
line them up exactly.

A step [t, t + 1/hz) is "human" when the agent was paused for the whole step and the last
pause was at least --margin seconds earlier (the agent needs a moment to release its keys and
stop the mouse). Writes <segment>/processed_<hz>hz_<size>/human.npy (bool [N]); agent.train /
agent.train_seq then keep only those steps automatically. Run dataset.build first.
"""
import argparse
import glob
import json
import os

import numpy as np


def agent_intervals(log_path):
    """[(start_ns, end_ns)] when the agent was switched on, plus the log's own time span."""
    evs = []
    with open(log_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if "ev" in r:
                evs.append(r)
    if not evs or evs[0]["ev"] != "start":
        raise SystemExit(f"{log_path} 里没有 F8 开关记录（是旧版 play.py 的日志？）")
    out, on_t = [], None
    for e in evs:
        if e["ev"] == "run" and e["on"] and on_t is None:
            on_t = e["t_ns"]
        elif e["ev"] in ("run", "end") and not e["on"] and on_t is not None:
            out.append((on_t, e["t_ns"])); on_t = None
    if on_t is not None:   # log ended while running (crash): treat the agent as on until far in the future
        out.append((on_t, 2 ** 62))
    return out, evs[0]["t_ns"], evs[-1]["t_ns"]


def main():
    ap = argparse.ArgumentParser(description="DAgger 纠错录像 → 只保留人工接管的步")
    ap.add_argument("segment", help="录像段目录，如 data/recordings/dagger/20261217_170000")
    ap.add_argument("--play-log", nargs="*", help="对应的 logs/play_*.jsonl；默认自动找时间上重叠的")
    ap.add_argument("--margin", type=float, default=0.4, help="每次暂停后再空出的秒数")
    ap.add_argument("--hz", type=float, default=5)
    ap.add_argument("--size", type=int, default=256)
    a = ap.parse_args()

    proc = os.path.join(a.segment, f"processed_{a.hz:g}hz_{a.size}")
    acts = np.load(os.path.join(proc, "actions.npz"))
    t = acts["t_ns"].astype(np.int64)
    step = int(1e9 / a.hz)
    seg_lo, seg_hi = int(t[0]), int(t[-1]) + step

    logs = a.play_log or sorted(glob.glob(os.path.join("logs", "play_*.jsonl")))
    iv, used = [], []
    for lp in logs:
        try:
            ivs, lo, hi = agent_intervals(lp)
        except (SystemExit, json.JSONDecodeError, KeyError):
            if a.play_log:
                raise
            continue
        if hi < seg_lo or lo > seg_hi:   # perf_counter resets on reboot; only overlapping logs count
            continue
        iv += ivs; used.append(lp)
    if not used:
        raise SystemExit("找不到和这段录像时间重叠的 play 日志：先确认 agent.play 和录制是同时开的")

    margin = int(a.margin * 1e9)
    human = np.ones(len(t), bool)
    for s, e in iv:
        human &= ~((t + step > s) & (t < e + margin))   # step overlaps [agent on, pause + margin)
    np.save(os.path.join(proc, "human.npy"), human)

    # report: how many human stretches are long enough for a 16-step training window
    runs, cur = [], 0
    for h in np.r_[human & acts["focused"], False]:
        if h:
            cur += 1
        elif cur:
            runs.append(cur); cur = 0
    ok = [r for r in runs if r >= 16]
    print(f"日志：{', '.join(used)}；Agent 运行区间 {len(iv)} 段")
    print(f"{len(t)} 步中人工接管 {human.sum()} 步（{human.mean():.0%}），连续段 {len(runs)} 个；"
          f"其中够 16 步（3.2 s）能进训练窗口的 {len(ok)} 个，共 {sum(ok)} 步")
    lb = acts["buttons_held"][human, 0].mean() if human.any() else 0
    print(f"人工步里按住左键 {lb:.0%}，连点步 {int(acts['rapid_click'][human].sum())} 个 → {proc}\\human.npy")


if __name__ == "__main__":
    main()
