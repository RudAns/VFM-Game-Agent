"""Learned "tap fast or hold?" head for the fishing fight (red / white line), on DINOv2-small.

    python -m agent.train_line extract <processed_5hz_256 dirs...>     # cache DINOv2 grids of fight steps
    python -m agent.train_line train <processed dirs...> --out models/line_head.pt

The old fight policy sees a 256x256 squashed frame + a centre crop, where a thin red line
against a pink beach is ~1 px and often outside the crop. This head looks at the whole
frame at 896x504 (64x36 DINOv2 patches) from the native-resolution video, and max-pools a
small conv over the patch grid, so a short red segment anywhere on screen can fire it.
Labels: the human's own action during fights in the recordings (rapid tapping vs holding).
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LINE_ROI = (0.0, 0.0, 1.0, 0.86)      # whole frame minus the bottom HUD row
LINE_W, LINE_H = 896, 504              # 64 x 36 DINOv2 patches
GRID_FILE, IDX_FILE = "line_grid.npy", "line_idx.npy"
COL_FILE = "line_col.npy"              # per-patch thin-line colour cue (see color_grid), line task only
N_COL = 2
# --task bite: same high-res head, trained to spot a bite while waiting (yellow note icon,
# glowing rod button, bobber dip) from the 3 steps before the human's strike vs earlier waiting
TASK_FILES = {"line": ("line_grid.npy", "line_idx.npy"), "bite": ("bite_grid.npy", "bite_idx.npy"),
              "eat": ("eat_grid.npy", "eat_idx.npy"), "rod": ("rod_grid.npy", "rod_idx.npy"),
              "catch": ("catch_grid.npy", "catch_idx.npy")}
# --task catch: the fish-name popup shown at the left when a fish is landed (the game's own "caught" signal).
# Labels come from catch_lab.npy (per step: 1 popup / 0 none / -1 unsure), written by a labelling pass on
# agent-run recordings and checked by eye.
ROD_STATES = ["retracted", "aiming", "waiting", "fighting"]
# --task eat: "no stamina" -- the game's toast (no strength to use tools, eat food) that the player answers
# with Z. Training labels come from toast_heur.npy (dark toast bar fraction, written by a labelling pass).


def task_steps(actions, task, d=None):
    if task == "rod":   # rod state from the human's button rhythm (agent.train_bite.build_labels)
        from .train_bite import build_labels
        st, _ = build_labels(actions)
        keep = [np.where(st == c)[0][::(4 if c == 0 else 2)] for c in range(4)]
        return np.unique(np.concatenate(keep))
    if task == "catch":
        return np.where(np.load(os.path.join(d, "catch_lab.npy")) >= 0)[0]
    if task == "eat":
        frac = np.load(os.path.join(d, "toast_heur.npy"))
        pos = np.where(frac > 0.3)[0]
        neg = np.setdiff1d(np.arange(len(frac))[::8], pos)
        return np.union1d(pos, neg)
    if task == "line":
        return fight_steps(actions)
    from .train_bite import build_labels
    _, bite = build_labels(actions)
    pos = np.where(bite == 1)[0]
    neg = np.where(bite == 0)[0][::2]          # every 2nd waiting step is plenty (5 Hz, slow-changing)
    return np.union1d(pos, neg)


def task_labels(actions, steps, task, d=None):
    """(keep mask, label) for the given steps."""
    if task == "rod":
        from .train_bite import build_labels
        st, _ = build_labels(actions)
        return st[steps] >= 0, st[steps].astype(np.float32)
    if task == "catch":
        lab = np.load(os.path.join(d, "catch_lab.npy"))[steps]
        return lab >= 0, (lab == 1).astype(np.float32)
    if task == "eat":
        frac = np.load(os.path.join(d, "toast_heur.npy"))[steps]
        return (frac > 0.3) | (frac < 0.1), (frac > 0.3).astype(np.float32)
    from .train_bite import build_labels
    st, bite = build_labels(actions)
    if task == "line":
        return st[steps] == 3, actions["rapid_click"][steps].astype(np.float32)
    return bite[steps] >= 0, (bite[steps] == 1).astype(np.float32)


def line_roi(rgb):
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = LINE_ROI
    return cv2.resize(rgb[int(h * y1):int(h * y2), int(w * x1):int(w * x2)], (LINE_W, LINE_H), interpolation=cv2.INTER_AREA)


_TH_K = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))


def color_grid(roi):
    """Thin-line colour cue on the 896x504 ROI (uint8 RGB) -> float16 [2, 36, 64] in 0..1.
    DINOv2 is trained to ignore colour, so a far, 1-px red fishing line barely moves its patch
    features; the game's only "tap fast" signal is that colour. Channel 0 = redness R-max(G,B),
    channel 1 = yellowness min(R,G)-B, each after a 5x5 white top-hat (keeps thin strokes, drops
    big blobs like the pink hair), max-pooled to the 14-px patch grid."""
    im = roi.astype(np.int16)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    out = []
    for c in (r - np.maximum(g, b), np.minimum(r, g) - b):
        th = cv2.morphologyEx(np.clip(c, 0, 255).astype(np.uint8), cv2.MORPH_TOPHAT, _TH_K)
        out.append(th[:LINE_H // 14 * 14, :LINE_W // 14 * 14].reshape(LINE_H // 14, 14, LINE_W // 14, 14).max((1, 3)))
    return (np.stack(out) / 255.0).astype(np.float16)


class LineHead(nn.Module):
    def __init__(self, dim=384, hidden=64, dropout=0.3, n_out=1, col=0):
        super().__init__()
        self.col = col
        self.conv = nn.Sequential(
            nn.Conv2d(dim + col, hidden, 1, bias=False), nn.BatchNorm2d(hidden), nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(hidden, hidden // 2, 3, padding=1, bias=False), nn.BatchNorm2d(hidden // 2), nn.GELU(),
        )
        self.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_out))
        self.n_out = n_out

    def forward(self, grid, col=None):  # [B, 384, 36, 64] (+ colour [B, col, 36, 64]) -> logit "tap fast now"
        x = grid.float()
        if self.col:
            x = torch.cat([x, col.to(x.device).float() * 4.0], 1)
        h = self.conv(x)
        o = self.fc(torch.cat([F.adaptive_max_pool2d(h, 1), F.adaptive_avg_pool2d(h, 1)], 1).flatten(1))
        return o.squeeze(1) if self.n_out == 1 else o


def load_line_head(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = LineHead(**ck["arch"]).to(device).eval()
    m.load_state_dict(ck["state"])
    return m, ck


def fight_steps(actions, pad=2):
    from .train_bite import build_labels
    st, _ = build_labels(actions)
    fight = st == 3
    keep = fight.copy()
    for i in np.where(fight)[0]:
        keep[max(0, i - pad):i + pad + 1] = True
    return np.where(keep)[0]


def cmd_extract(a):
    from functools import partial
    from dataset.decode import decode_frames, roi_resize
    from .vision_nav import DinoBackbone
    ROI_T = partial(roi_resize, roi=LINE_ROI, size=(LINE_W, LINE_H))   # == line_roi, in parallel decode workers
    dino = DinoBackbone(cache_dir="models")
    for d in a.processed:
        GRID_FILE, IDX_FILE = TASK_FILES[a.task]
        if os.path.exists(os.path.join(d, GRID_FILE)) and not a.force:
            print(f"跳过（已存在）{d}"); continue
        t0 = time.time()
        acts = np.load(os.path.join(d, "actions.npz"))
        steps = np.array([int(x) for x in a.steps.split(",")]) if a.steps else task_steps(acts, a.task, d)
        if not len(steps):
            np.save(os.path.join(d, IDX_FILE), np.zeros((0, 2), np.int64)); print(f"{d}: 0 步"); continue
        fidx = acts["frame_idx"][steps]
        order = np.unique(fidx); want = {f: i for i, f in enumerate(order)}
        out = np.lib.format.open_memmap(os.path.join(d, GRID_FILE), "w+", np.float16, (len(order), 384, LINE_H // 14, LINE_W // 14))
        voc = json.load(open(os.path.join(d, "vocab.json"), encoding="utf-8"))
        pend, pidx = [], []
        col = np.zeros((len(order), N_COL, LINE_H // 14, LINE_W // 14), np.float16)
        for i, roi in decode_frames(os.path.join(voc["segment"], "video.mp4"), order, ROI_T, workers=a.workers):
            col[want[i]] = color_grid(roi)
            pend.append(roi); pidx.append(want[i])
            if len(pend) == a.batch:
                out[pidx[0]:pidx[-1] + 1] = dino.patch_grid(np.stack(pend)).cpu().numpy().astype(np.float16); pend, pidx = [], []
        if pend:
            out[pidx[0]:pidx[-1] + 1] = dino.patch_grid(np.stack(pend)).cpu().numpy().astype(np.float16)
        out.flush(); del out
        np.save(os.path.join(d, IDX_FILE), np.stack([steps, np.array([want[f] for f in fidx])], 1))
        if a.task == "line":
            np.save(os.path.join(d, COL_FILE), col)
        print(f"{d}: {len(steps)} 步（{len(order)} 帧），{time.time() - t0:.0f} s")


def load_set(dirs, task="line"):
    GRID_FILE, IDX_FILE = TASK_FILES[task]
    parts = {"train": [], "val": []}
    for d in dirs:
        acts = np.load(os.path.join(d, "actions.npz"))
        idx = np.load(os.path.join(d, IDX_FILE)).astype(np.int64).reshape(-1, 2)
        if not len(idx):
            continue
        g = np.load(os.path.join(d, GRID_FILE), mmap_mode="r")
        cf = os.path.join(d, COL_FILE)
        c = np.load(cf) if (task == "line" and os.path.exists(cf)) else np.zeros((len(g), N_COL, 1, 1), np.float16)
        steps, rows = idx[:, 0], idx[:, 1]
        m, y = task_labels(acts, steps, task, d)
        lf = os.path.join(d, "line_label.npy")
        if task == "line" and os.path.exists(lf):
            # agent-run recordings: the agent's own clicks are not ground truth, so labels come from a
            # per-row file (1 red line / 0 not red / -1 unsure), checked by eye against the video
            lab = np.load(lf).astype(np.float32)
            m, y = lab >= 0, np.clip(lab, 0, 1)
        cut = int(len(acts["t_ns"]) * 0.85)
        for name, sel in (("train", m & (steps < cut)), ("val", m & (steps >= cut))):
            if sel.any():
                parts[name].append((np.asarray(g[rows[sel]]), y[sel], c[rows[sel]]))
    out = {k: (np.concatenate([p[0] for p in v]), np.concatenate([p[1] for p in v])) for k, v in parts.items()}
    out["col"] = {k: np.concatenate([p[2] for p in v]) for k, v in parts.items()}
    return out


def cmd_train_rod(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_set(a.processed, "rod")
    (gtr, ytr), (gva, yva) = data["train"], data["val"]
    ytr = ytr.astype(np.int64); yva = yva.astype(np.int64)
    cnt = np.bincount(ytr, minlength=4)
    print(f"训练 {len(ytr)} 帧 {dict(zip(ROD_STATES, cnt.tolist()))}，验证 {len(yva)} 帧")
    w = torch.tensor((cnt.sum() / np.maximum(cnt, 1) / 4) ** 0.5, dtype=torch.float32, device=dev)
    model = LineHead(n_out=4).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    gtr_t = torch.from_numpy(gtr); ytr_t = torch.from_numpy(ytr); best = (-1, None, None)
    for ep in range(a.epochs):
        model.train(); perm = torch.randperm(len(ytr))
        for s in range(0, len(perm), 32):
            i = perm[s:s + 32]; g = gtr_t[i].to(dev)
            if torch.rand(1).item() < 0.5:
                g = g.flip(3)
            loss = F.cross_entropy(model(g), ytr_t[i].to(dev), weight=w)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step(); model.eval()
        with torch.no_grad():
            p = torch.cat([model(torch.from_numpy(gva[s:s + 64]).to(dev)).argmax(1) for s in range(0, len(gva), 64)]).cpu().numpy()
        rec = [float((p[yva == c] == c).mean()) if (yva == c).any() else float("nan") for c in range(4)]
        score = float(np.nanmean(rec))
        if score > best[0]:
            best = (score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, (ep, rec))
        if ep % 5 == 0 or ep == a.epochs - 1:
            print(f"  第 {ep:2d} 轮  各类召回 {dict(zip(ROD_STATES, [round(r, 2) for r in rec]))}")
    print(f"最佳第 {best[2][0]} 轮  各类召回 {dict(zip(ROD_STATES, [round(r, 2) for r in best[2][1]]))}")
    torch.save({"arch": dict(dim=384, hidden=64, dropout=0.3, n_out=4), "state": best[1], "states": ROD_STATES,
                "roi": list(LINE_ROI), "size": [LINE_W, LINE_H]}, a.out)
    print(f"→ {a.out}")


def cmd_train(a):
    if a.task == "rod":
        return cmd_train_rod(a)
    from .train_bite import auc
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_set(a.processed, a.task)
    (gtr, ytr), (gva, yva) = data["train"], data["val"]
    ncol = N_COL if a.color else 0
    ctr_t, cva = torch.from_numpy(data["col"]["train"]), data["col"]["val"]
    print(f"训练 {len(ytr)} 步（连点 {int(ytr.sum())}），验证 {len(yva)} 步（连点 {int(yva.sum())}）  颜色输入 {ncol}")
    gtr_t = torch.from_numpy(gtr); ytr_t = torch.from_numpy(ytr)
    pos_w = torch.tensor(((1 - ytr).sum() / max(1, ytr.sum())) ** 0.5, device=dev)
    model = LineHead(col=ncol).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    best = (-1, None, None)
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(ytr))
        for s in range(0, len(perm), 32):
            i = perm[s:s + 32]
            g = gtr_t[i].to(dev); cc = ctr_t[i].to(dev) if ncol else None
            if torch.rand(1).item() < 0.5:
                g = g.flip(3)                      # horizontal flip of the patch grid (line goes either way)
                cc = cc.flip(3) if ncol else None
            loss = F.binary_cross_entropy_with_logits(model(g, cc), ytr_t[i].to(dev), pos_weight=pos_w)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            p = torch.cat([torch.sigmoid(model(torch.from_numpy(gva[s:s + 64]).to(dev), torch.from_numpy(cva[s:s + 64]) if ncol else None))
                           for s in range(0, len(gva), 64)]).cpu().numpy()
        au = auc(p, yva.astype(int)); pr = p >= 0.5
        f1 = 2 * (pr & (yva > 0)).sum() / max(1, pr.sum() + (yva > 0).sum())
        if au != au:
            au = ep / 1000.0      # no positives in this val split: keep the latest epoch
        if a.last or au > best[0]:
            best = (au, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, (ep, f1))
        if ep % 5 == 0 or ep == a.epochs - 1:
            print(f"  第 {ep:2d} 轮  验证 AUC {au:.3f}  F1@0.5 {f1:.3f}")
    print(f"最佳第 {best[2][0]} 轮  AUC {best[0]:.3f}  F1@0.5 {best[2][1]:.3f}")
    torch.save({"arch": dict(dim=384, hidden=64, dropout=0.3, col=ncol), "state": best[1], "roi": list(LINE_ROI), "size": [LINE_W, LINE_H]}, a.out)
    print(f"→ {a.out}")


def main():
    ap = argparse.ArgumentParser(description="拉鱼：连点还是长按（DINOv2 高清整屏）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract"); e.add_argument("processed", nargs="+"); e.add_argument("--force", action="store_true")
    e.add_argument("--task", choices=list(TASK_FILES), default="line")
    e.add_argument("--batch", type=int, default=32, help="DINOv2 批大小（3090 24 GB 可用 32～64）")
    e.add_argument("--workers", type=int, default=0, help="并行解码进程数，0 = 自动（CPU 核数-2，最多 8）")
    e.add_argument("--steps", default="", help="逗号分隔的步号（测试段用）；默认取拉鱼步 ±2")
    t = sub.add_parser("train"); t.add_argument("processed", nargs="+")
    t.add_argument("--out", default=os.path.join("models", "line_head.pt")); t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--task", choices=list(TASK_FILES), default="line")
    t.add_argument("--color", action="store_true", help="line 任务：加细线颜色输入（line_col.npy，extract 时生成）")
    t.add_argument("--last", action="store_true", help="保存最后一轮，而不是验证 AUC 最好的一轮")
    a = ap.parse_args()
    cmd_extract(a) if a.cmd == "extract" else cmd_train(a)


if __name__ == "__main__":
    main()
