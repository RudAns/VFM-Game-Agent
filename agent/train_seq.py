"""End-to-end recurrent policy: ONE model outputs every action, no hand-written modes.

    python -m agent.train_seq <processed_5hz_256 dirs...> --grid 8 --dual --crop-cnn --mirror \
        --out models/policy_e2e.pt

Same inputs as agent.train (frozen V-JEPA 2 features, optional high-res crop CNN), but the
policy carries a GRU memory across 200 ms steps and is trained on contiguous windows, so it
can remember "I just cast", "the line was red a moment ago", "this water is empty".
Learns all keys (WASD, Shift, Z ...), left button, rapid clicking and mouse together.
Play it with: python -m agent.play --window "星布谷地" --policy models/policy_e2e.pt
"""
import argparse
import os

import numpy as np
import torch

from dataset.build import vk_name

from .encoder import GRID
from .policy import Policy
from .train import (BUTTONS, bin_centers, fetch_crop_batch, fmt, load_dirs, losses, metrics,
                    repeat_last)


def windows(seg, idx, length, stride):
    """Start offsets (into the concatenated split) of windows with `length` consecutive steps
    of one segment. Unfocused steps were dropped by load_dirs, so gaps split runs."""
    starts, run_start = [], 0
    n = len(seg)
    for i in range(1, n + 1):
        if i == n or seg[i] != seg[i - 1] or idx[i] != idx[i - 1] + 1:
            for s in range(run_start, i - length + 1, stride):
                starts.append(s)
            run_start = i
    return np.array(starts, np.int64)


def run_windows(model, T, seg, idx, starts, length, crop_store, use_cnn, dev, augment, burn_in):
    """Unroll the GRU over each window; returns per-step outputs and targets (burn-in steps dropped)."""
    rows = torch.as_tensor(starts[:, None] + np.arange(length)[None], device=dev)   # B, L
    h, outs, tgts = None, [], []
    rows_cpu = rows.cpu().numpy()
    for t in range(length):
        r = rows[:, t]
        cb = fetch_crop_batch(crop_store, seg[rows_cpu[:, t]], idx[rows_cpu[:, t]], dev, augment) if use_cnn else None
        o = model(T["f"][r], cb, h, T["fish"][r] if "fish" in T else None)
        h = o["h"]
        if t >= burn_in:
            outs.append(o)
            tgts.append({k: v[r] for k, v in T.items()})
    out = {k: torch.cat([o[k] for o in outs]) for k in outs[0] if k != "h"}
    tgt = {k: torch.cat([b[k] for b in tgts]) for k in tgts[0]}
    return out, tgt


def main():
    ap = argparse.ArgumentParser(description="端到端循环策略（一个模型输出全部动作）")
    ap.add_argument("processed", nargs="+")
    ap.add_argument("--out", default=os.path.join("models", "policy_e2e.pt"))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=32, help="每批窗口数")
    ap.add_argument("--seq", type=int, default=16, help="窗口长度（步，16 = 3.2 s）")
    ap.add_argument("--burn-in", type=int, default=3, help="每个窗口前几步只热身记忆、不算损失")
    ap.add_argument("--dropout", type=float, default=0.4)
    ap.add_argument("--keys", help="只学这些键，逗号分隔；默认全部")
    ap.add_argument("--grid", type=int, default=GRID)
    ap.add_argument("--dual", action="store_true")
    ap.add_argument("--crop-cnn", action="store_true")
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--flip-dirs", default="")
    ap.add_argument("--fish", action="store_true", help="额外输入 DINOv2 找鱼热力图（先跑 agent.extract_fish）")
    ap.add_argument("--fish-head", default=os.path.join("models", "fish_head_dino.pt"), help="记入模型，试玩时用同一个找鱼头")
    a = ap.parse_args()
    key_names = [k.strip() for k in a.keys.split(",") if k.strip()] if a.keys else None
    flip_dirs = tuple(s.strip() for s in a.flip_dirs.split(",") if s.strip())
    buttons = ["left"]

    data, vks, crop_box, crop_store = load_dirs(a.processed, key_names, buttons, a.grid, dual=a.dual,
                                                mirror=a.mirror, flip_dirs=flip_dirs, use_crop_cnn=a.crop_cnn,
                                                use_fish=a.fish)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    T = {name: {k: torch.as_tensor(v if k not in ("mx", "my") else v.astype(np.int64)).to(dev)
                for k, v in d.items() if k not in ("mouse", "focused", "c_seg", "c_idx")} for name, d in data.items()}
    tr, va = T["train"], T["val"]
    seg = {s: data[s]["c_seg"] for s in data}
    idx = {s: data[s]["c_idx"] for s in data}
    w_tr = windows(seg["train"], idx["train"], a.seq, a.seq // 2)
    w_va = windows(seg["val"], idx["val"], a.seq, a.seq)
    n, tokens, dim = tr["f"].shape
    print(f"训练 {n} 步 / {len(w_tr)} 个窗口，验证 {len(va['f'])} 步 / {len(w_va)} 个窗口，窗口 {a.seq} 步；"
          f"特征 {tokens}x{dim}；按键 {[vk_name(v) for v in vks]}")
    if not len(w_tr) or not len(w_va):
        raise SystemExit("窗口太少：数据不够长，或 --seq 太大")

    pos = tr["keys"].mean(0).clamp(min=1e-3); pos_w_keys = ((1 - pos) / pos).sqrt().clamp(min=1.0, max=3.0)
    pos_w_btn = torch.ones(1, device=dev)
    posr = tr["rapid"].mean(0).clamp(min=1e-3); pos_w_rapid = ((1 - posr) / posr).sqrt().clamp(min=1.0, max=3.0)
    model = Policy(tokens, dim, len(vks), n_buttons=1, dropout=a.dropout, rapid=True,
                   use_crop_cnn=a.crop_cnn, recurrent=True, use_fish=a.fish).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    def save(state):
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        torch.save({"arch": dict(tokens=tokens, dim=dim, n_keys=len(vks), n_buttons=1, dropout=a.dropout,
                                 rapid=True, tok_dim=16, use_crop_cnn=a.crop_cnn, recurrent=True, use_fish=a.fish),
                    "state": state, "use_fish": a.fish, "fish_head": a.fish_head if a.fish else None, "grid": a.grid, "dual": a.dual, "use_crop_cnn": a.crop_cnn,
                    "temporal": "last" if a.dual else "mean", "crop_box": crop_box if (a.dual or a.crop_cnn) else None,
                    "has_rapid": True, "recurrent": True, "vk": vks, "buttons": buttons, "use_mouse": True,
                    "mx_centers": bin_centers(data["train"]["mx"], data["train"]["mouse"][:, 0]),
                    "my_centers": bin_centers(data["train"]["my"], data["train"]["mouse"][:, 1]),
                    "hz": 5}, a.out)

    best = (-1.0, None, None, -1)
    for ep in range(a.epochs):
        model.train()
        perm = np.random.permutation(w_tr)
        for s in range(0, len(perm), a.batch):
            out, tgt = run_windows(model, tr, seg["train"], idx["train"], perm[s:s + a.batch], a.seq,
                                   crop_store, a.crop_cnn, dev, True, a.burn_in)
            loss = losses(out, tgt, pos_w_keys, pos_w_btn, True, pos_w_rapid)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            outs, tgts = [], []
            for s in range(0, len(w_va), 64):
                o, t = run_windows(model, va, seg["val"], idx["val"], w_va[s:s + 64], a.seq,
                                   crop_store, a.crop_cnn, dev, False, a.burn_in)
                outs.append(o); tgts.append(t)
            out = {k: torch.cat([o[k] for o in outs]) for k in outs[0]}
            tgt = {k: torch.cat([t[k] for t in tgts]) for k in tgts[0]}
            vl = float(losses(out, tgt, pos_w_keys, pos_w_btn, True, pos_w_rapid))
            m = metrics(out, tgt)
        kf, bf, rf, mx, my = m
        score = (kf + bf + rf + 0.5 * (mx + my)) / 4
        if score > best[0]:
            best = (score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, m, ep)
            save(best[1])   # write every new best, so stopping early never loses the model
        if ep % 5 == 0 or ep == a.epochs - 1:
            print(f"  第 {ep:3d} 轮  综合分 {score:.3f}  验证损失 {vl:.3f}  {fmt(*m, True)}")

    print(f"最佳第 {best[3]} 轮  综合分 {best[0]:.3f}  {fmt(*best[2], True)}")
    print(f"参照：照抄上一步  {fmt(*repeat_last(data['val']), True)}")
    save(best[1])
    print(f"→ {a.out}")


if __name__ == "__main__":
    main()
