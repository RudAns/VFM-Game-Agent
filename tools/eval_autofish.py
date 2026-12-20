"""Score fishing runs from their step logs (auto_fish or agent.play).

    python tools/eval_autofish.py logs/autofish_*.jsonl logs/play_*.jsonl

auto_fish logs carry a per-step "mode" (patrol/align/cast/reel/escape) and the CatchJudge
probability p_catch, so every phase transition can be read back:
  found fish   patrol -> align
  cast landed  cast -> reel
  aborted aim  cast -> patrol/align (fish swam off, out of reach, no aiming circle, timeout)
  bite         reel episode with >= 4 active (hold/rapid) steps
  catch        reel episode where p_catch > 0.75 on 2 consecutive steps after >= 6 active steps
               (the same rule auto_fish uses to count a catch)
  no bite      reel episode with < 4 active steps (11 s timeout)
  stuck        steps in mode "escape" (obstacle / inland detours)
agent.play logs have no modes or judge: only casts (left-button onsets) and time are reported.
Paused stretches (gaps > 1 s between steps) are not counted as active time.
"""
import glob
import json
import os
import sys

import numpy as np

JUDGE_TH = 0.75


def runs(modes):
    out, start = [], 0
    for i in range(1, len(modes) + 1):
        if i == len(modes) or modes[i] != modes[i - 1]:
            out.append((modes[start], start, i))
            start = i
    return out


def active_seconds(ts):
    if len(ts) < 2:
        return 0.0
    d = np.diff(ts)
    return float(d[d <= 1.0].sum())


def eval_autofish(R):
    modes = [r.get("mode", "?") for r in R]
    rs = runs(modes)
    s = dict(found=0, align_lost=0, casts=0, aborted=0, bites=0, catches=0, no_bite=0, fight_end=0,
             escape_ep=0, escape_steps=0, align_cast_loops=0)
    for k, (m, a, b) in enumerate(rs):
        nxt = rs[k + 1][0] if k + 1 < len(rs) else None
        if m == "patrol" and nxt == "align":
            s["found"] += 1
        if m == "align" and nxt == "patrol":
            s["align_lost"] += 1
        if m == "cast":
            if nxt == "reel":
                s["casts"] += 1
            elif nxt is not None:
                s["aborted"] += 1
                if nxt == "align":
                    s["align_cast_loops"] += 1
        if m == "escape":
            s["escape_ep"] += 1; s["escape_steps"] += b - a
        if m == "reel":
            act = sum(bool(R[i].get("buttons")) or bool(R[i].get("rapid")) for i in range(a, b))
            pc = [R[i].get("p_catch", 0.0) for i in range(a, b)]
            caught, n_act, hits = False, 0, 0
            for i in range(a, b):
                n_act += bool(R[i].get("buttons")) or bool(R[i].get("rapid"))
                hits = hits + 1 if (n_act >= 6 and pc[i - a] > JUDGE_TH) else 0
                if hits >= 2:
                    caught = True
                    break
            if act >= 4:
                s["bites"] += 1
            if caught:
                s["catches"] += 1
            elif act < 4:
                s["no_bite"] += 1
            else:
                s["fight_end"] += 1
    return s


def eval_play(R):
    b = np.array([bool(r.get("buttons")) for r in R])
    on = int((b[1:] & ~b[:-1]).sum()) if len(b) > 1 else 0
    return dict(casts=on)


def main(paths):
    files = sorted({p for pat in paths for p in glob.glob(pat)})
    tot = {}
    print(f"{'日志':32s} {'有效时长':>7s} {'发现鱼':>5s} {'落竿':>4s} {'中止':>4s} {'咬钩':>4s} {'钓上':>4s} "
          f"{'无咬钩':>5s} {'脱钩':>4s} {'条/10分':>6s} {'卡住段':>5s} {'卡住秒':>5s} {'够不着重试':>6s}")
    for p in files:
        R = []
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    if "ev" not in r:
                        R.append(r)
        if len(R) < 2:
            continue
        dur = active_seconds([r["t"] for r in R])
        name = os.path.basename(p)
        if "mode" in R[0]:
            s = eval_autofish(R)
            for k, v in s.items():
                tot[k] = tot.get(k, 0) + v
            tot["dur"] = tot.get("dur", 0) + dur
            rate = s["catches"] / dur * 600 if dur else 0
            print(f"{name:32s} {dur / 60:6.1f}m {s['found']:5d} {s['casts']:4d} {s['aborted']:4d} {s['bites']:4d} "
                  f"{s['catches']:4d} {s['no_bite']:5d} {s['fight_end']:4d} {rate:6.1f} {s['escape_ep']:5d} "
                  f"{s['escape_steps'] * 0.2:5.0f} {s['align_cast_loops']:6d}")
        else:
            s = eval_play(R)
            print(f"{name:32s} {dur / 60:6.1f}m {'-':>5s} {s['casts']:4d}  （端到端 play 日志：无模式/裁判，只统计起竿次数）")
    if tot.get("dur"):
        d = tot["dur"]
        print(f"\nauto_fish 合计：有效 {d / 60:.1f} 分钟，发现鱼 {tot['found']} 次，落竿 {tot['casts']}，中止 {tot['aborted']}"
              f"（其中够不着回去重贴岸 {tot['align_cast_loops']}），贴岸途中跟丢 {tot['align_lost']}；"
              f"咬钩 {tot['bites']}，钓上 {tot['catches']}（{tot['catches'] / d * 600:.1f} 条/10 分钟），"
              f"无咬钩 {tot['no_bite']}，咬钩后没钓上 {tot['fight_end']}；脱困 {tot['escape_ep']} 次共 {tot['escape_steps'] * 0.2:.0f} 秒")


if __name__ == "__main__":
    main(sys.argv[1:] or [os.path.join("logs", "autofish_*.jsonl")])
