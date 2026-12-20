"""High-resolution fish finder: DINOv2-small over the whole frame at 896x504 (64x36 patches).

    python -m agent.fish_hr labels  <processed dirs...>      # pseudo-labels from the old FishHead + tracking
    python -m agent.fish_hr extract <processed dirs...>      # cache DINOv2 grids of the selected frames
    python -m agent.fish_hr train   <processed dirs...> --out models/fish_head_hr.pt
    python tools/eval_fishfinder.py --new models/fish_head_hr.pt

Why: the old FishHead sees a 448x336 crop of the middle band, so far fish are 1-2 patches and
fish next to the character / in evening light are often missed (recall 14/23 on the hand-labelled
set). This head sees the full frame with ~4x the pixels per fish.

Labels (no hand rules at run time; this is only how the training targets are made):
  * old FishHead peaks on every 5 Hz step (fish_heat.npy, wide patrol ROI), linked into tracks
    across steps (camera moves slowly at 5 Hz); a track that reaches conf >= 0.8 somewhere is a real
    fish, so ALL its points (even conf 0.12 ones: far / evening / next to the character) are positives
  * isolated peaks >= 0.6 are positives; weaker untracked peaks are "ignore" (no loss either way)
  * everything else is negative: water, waves, reflections, pink sand, rocks, grass, the character.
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

HR_ROI = (0.0, 0.0, 1.0, 0.86)
HR_W, HR_H = 896, 504
GW, GH = HR_W // 14, HR_H // 14          # 64 x 36
OLD_ROI = (0.04, 0.12, 0.98, 0.72)       # fish_heat.npy geometry (agent.extract_fish)
LABEL_FILE, GRID_FILE, IDX_FILE = "fishhr_labels.json", "fishhr_grid.npy", "fishhr_idx.npy"
IMG_FILE, IMG_IDX_FILE = "fishhr_img.npy", "fishhr_imgidx.npy"   # uint8 ROI images for --aug training
HEAT_FILE = "fishhr_heat.npy"            # per-step heatmaps of a previous high-res finder (self-training source)


def hr_roi(rgb):
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = HR_ROI
    return cv2.resize(rgb[int(h * y1):int(h * y2), int(w * x1):int(w * x2)], (HR_W, HR_H), interpolation=cv2.INTER_AREA)


class FishHR(nn.Module):
    def __init__(self, dim=384, hidden=128, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dim, hidden, 3, padding=1, bias=False), nn.BatchNorm2d(hidden), nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(hidden, hidden // 2, 3, padding=1, bias=False), nn.BatchNorm2d(hidden // 2), nn.GELU(),
            nn.Conv2d(hidden // 2, 1, 1))
        nn.init.constant_(self.net[-1].bias, -3.5)

    def forward(self, grid):            # [B, 384, 36, 64] -> logits [B, 36, 64]
        return self.net(grid.float())[:, 0]


def load_fish_hr(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = FishHR(**ck["arch"]).to(device).eval()
    m.load_state_dict(ck["state"])
    return m, ck


@torch.no_grad()
def fish_hr_heat(model, dino, rgb):
    """full RGB frame -> sigmoid heatmap [36, 64] (numpy) over HR_ROI"""
    return torch.sigmoid(model(dino.patch_grid(hr_roi(rgb)[None])))[0].cpu().numpy()


def detect(heat, box=HR_ROI):
    """best peak -> (conf, full_x, full_y)"""
    i = int(np.argmax(heat)); y, x = divmod(i, heat.shape[1])
    x1, y1, x2, y2 = box
    return float(heat[y, x]), x1 + (x + 0.5) / heat.shape[1] * (x2 - x1), y1 + (y + 0.5) / heat.shape[0] * (y2 - y1)


# ---------------------------------------------------------------- pseudo-labels
def _peaks(hm, th=0.12, box=OLD_ROI):
    t = torch.as_tensor(hm.astype(np.float32))[None, None]
    m = (t == F.max_pool2d(t, 3, 1, 1)) & (t >= th)
    ys, xs = torch.nonzero(m[0, 0], as_tuple=True)
    H, W = hm.shape; x1, y1, x2, y2 = box
    return [(float(hm[y, x]), x1 + (x + 0.5) / W * (x2 - x1), y1 + (y + 0.5) / H * (y2 - y1)) for y, x in zip(ys.tolist(), xs.tolist())]


def build_labels(d, link=0.12, confirm=0.8, solo=0.6):
    """Tracks from the old FishHead (fish_heat.npy) and, when present, from the previous high-res
    finder (fishhr_heat.npy, round-2 self-training): its stronger view of fish next to / partly
    behind the character and in evening light links those weak points into confirmed tracks."""
    acts = np.load(os.path.join(d, "actions.npz"))
    pos, ign = _track_labels(_load_peaks(d, "fish_heat.npy", OLD_ROI), link, confirm, solo)
    if os.path.exists(os.path.join(d, HEAT_FILE)):
        p2, i2 = _track_labels(_load_peaks(d, HEAT_FILE, HR_ROI), link, confirm, solo)
        for s in pos:
            for x, y in p2[s]:      # merge: same fish seen by both -> keep one point
                if not any(np.hypot(x - a, y - b) < 0.05 for a, b in pos[s]):
                    pos[s].append((x, y))
            ign[s] = [q for q in ign[s] + i2[s] if not any(np.hypot(q[0] - a, q[1] - b) < 0.05 for a, b in pos[s])]
    focused = acts["focused"]
    return {"pos": {str(s): v for s, v in pos.items() if v and focused[s]},
            "ign": {str(s): v for s, v in ign.items() if v and focused[s]},
            "n": int(len(pos)), "focused": [int(s) for s in np.where(focused)[0]]}


def _load_peaks(d, name, box):
    return [_peaks(h, box=box) for h in np.load(os.path.join(d, name)).astype(np.float32)]


def _track_labels(P, link, confirm, solo):
    tracks, open_ = [], []          # track = list of (step, conf, x, y)
    for s, ps in enumerate(P):
        nxt = []
        for c, x, y in ps:
            best = None
            for tr in open_:
                ls, lc, lx, ly = tr[-1]
                dd = np.hypot(x - lx, y - ly)
                if s - ls <= 2 and dd < link and (best is None or dd < best[0]):
                    best = (dd, tr)
            if best is not None and best[1] not in nxt:
                best[1].append((s, c, x, y)); nxt.append(best[1])
            else:
                tr = [(s, c, x, y)]; tracks.append(tr); nxt.append(tr)
        open_ = [tr for tr in open_ if s - tr[-1][0] <= 2 and tr not in nxt] + nxt
    pos = {s: [] for s in range(len(P))}; ign = {s: [] for s in range(len(P))}
    for tr in tracks:
        mx = max(p[1] for p in tr)
        for s, c, x, y in tr:
            if mx >= confirm or c >= solo:
                pos[s].append((round(x, 4), round(y, 4)))
            elif c >= 0.2:
                ign[s].append((round(x, 4), round(y, 4)))
    return pos, ign


def select_steps(lab, neg_every=4):
    pos = sorted(int(s) for s in lab["pos"])
    neg = [s for s in lab["focused"][::neg_every] if str(s) not in lab["pos"]]
    hard = [int(s) for s in lab.get("hard", [])]     # reviewed look-alikes (urchins, crabs, UI, bobber): always trained on
    return sorted(set(pos) | set(neg) | set(hard))


def target(points, ignore, sigma=1.2):
    hm = np.zeros((GH, GW), np.float32); w = np.ones((GH, GW), np.float32)
    yy, xx = np.mgrid[0:GH, 0:GW]
    x1, y1, x2, y2 = HR_ROI
    for x, y in points:
        cx = (x - x1) / (x2 - x1) * GW - 0.5; cy = (y - y1) / (y2 - y1) * GH - 0.5
        hm = np.maximum(hm, np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma * sigma)))
    for x, y in ignore:
        cx = (x - x1) / (x2 - x1) * GW - 0.5; cy = (y - y1) / (y2 - y1) * GH - 0.5
        w[(xx - cx) ** 2 + (yy - cy) ** 2 <= 2.5 ** 2] = 0.0
    return hm, w


def focal(logits, tgt, w):
    p = torch.sigmoid(logits).clamp(1e-5, 1 - 1e-5)
    pos = (tgt >= 0.85).float()
    neg_w = (1 - tgt).pow(4)
    lp = -torch.log(p) * (1 - p).pow(2) * pos
    ln = -torch.log(1 - p) * p.pow(2) * neg_w * (1 - pos)
    return ((lp + ln) * w).sum() / pos.sum().clamp(min=1.0)


# ---------------------------------------------------------------- commands
def cmd_labels(a):
    for d in a.processed:
        lab = build_labels(d)
        json.dump(lab, open(os.path.join(d, LABEL_FILE), "w"))
        print(f"{d}: 有鱼的帧 {len(lab['pos'])}，鱼点 {sum(len(v) for v in lab['pos'].values())}，忽略点 {sum(len(v) for v in lab['ign'].values())}，"
              f"选中 {len(select_steps(lab))} 帧")


def _roi_t():
    from functools import partial
    from dataset.decode import roi_resize
    return partial(roi_resize, roi=HR_ROI, size=(HR_W, HR_H))      # == hr_roi, run in the decode workers


def cmd_extract(a):
    from dataset.decode import decode_frames
    from .vision_nav import DinoBackbone
    dino = DinoBackbone(cache_dir="models")
    for d in a.processed:
        if os.path.exists(os.path.join(d, GRID_FILE)) and not a.force:
            print(f"跳过 {d}"); continue
        t0 = time.time()
        lab = json.load(open(os.path.join(d, LABEL_FILE)))
        steps = np.array(select_steps(lab), np.int64)
        fidx = np.load(os.path.join(d, "actions.npz"))["frame_idx"][steps]
        order = np.unique(fidx); pos = {f: i for i, f in enumerate(order)}
        out = np.lib.format.open_memmap(os.path.join(d, GRID_FILE), "w+", np.float16, (len(order), 384, GH, GW))
        voc = json.load(open(os.path.join(d, "vocab.json"), encoding="utf-8"))
        pend, pidx = [], []
        for i, roi in decode_frames(os.path.join(voc["segment"], "video.mp4"), order, _roi_t(), workers=a.workers):
            pend.append(roi); pidx.append(pos[i])
            if len(pend) == a.batch:
                out[pidx[0]:pidx[-1] + 1] = dino.patch_grid(np.stack(pend)).cpu().numpy().astype(np.float16); pend, pidx = [], []
        if pend:
            out[pidx[0]:pidx[-1] + 1] = dino.patch_grid(np.stack(pend)).cpu().numpy().astype(np.float16)
        out.flush(); del out
        np.save(os.path.join(d, IDX_FILE), np.stack([steps, np.array([pos[f] for f in fidx])], 1))
        print(f"{d}: {len(steps)} 帧，{time.time() - t0:.0f} s")


def cmd_heat(a):
    """per-step heatmaps [N, 36, 64] of an existing high-res finder -> fishhr_heat.npy (label source)"""
    from dataset.decode import decode_frames
    from .vision_nav import DinoBackbone
    dino = DinoBackbone(cache_dir="models")
    model, _ = load_fish_hr(a.model, dino.device)
    for d in a.processed:
        if os.path.exists(os.path.join(d, HEAT_FILE)) and not a.force:
            print(f"跳过 {d}"); continue
        t0 = time.time()
        fidx = np.load(os.path.join(d, "actions.npz"))["frame_idx"]
        order = np.unique(fidx); pos = {f: i for i, f in enumerate(order)}
        out = np.zeros((len(order), GH, GW), np.float16)
        voc = json.load(open(os.path.join(d, "vocab.json"), encoding="utf-8"))
        pend, pidx = [], []

        def flush():
            with torch.no_grad():
                out[pidx[0]:pidx[-1] + 1] = torch.sigmoid(model(dino.patch_grid(np.stack(pend)))).cpu().numpy()
        for i, roi in decode_frames(os.path.join(voc["segment"], "video.mp4"), order, _roi_t(), workers=a.workers):
            pend.append(roi); pidx.append(pos[i])
            if len(pend) == a.batch:
                flush(); pend, pidx = [], []
        if pend:
            flush()
        np.save(os.path.join(d, HEAT_FILE), out[[pos[f] for f in fidx]])
        print(f"{d}: {len(fidx)} 步，{time.time() - t0:.0f} s")


def cmd_images(a):
    """cache the selected frames as uint8 896x504 ROI images (for photometric-augmentation training)"""
    from dataset.decode import decode_frames
    for d in a.processed:
        if os.path.exists(os.path.join(d, IMG_FILE)) and not a.force:
            print(f"跳过 {d}"); continue
        t0 = time.time()
        lab = json.load(open(os.path.join(d, LABEL_FILE)))
        steps = np.array(select_steps(lab), np.int64)
        fidx = np.load(os.path.join(d, "actions.npz"))["frame_idx"][steps]
        order = np.unique(fidx); pos = {f: i for i, f in enumerate(order)}
        out = np.lib.format.open_memmap(os.path.join(d, IMG_FILE), "w+", np.uint8, (len(order), HR_H, HR_W, 3))
        voc = json.load(open(os.path.join(d, "vocab.json"), encoding="utf-8"))
        for i, roi in decode_frames(os.path.join(voc["segment"], "video.mp4"), order, _roi_t(), workers=a.workers):
            out[pos[i]] = roi
        out.flush(); del out
        np.save(os.path.join(d, IMG_IDX_FILE), np.stack([steps, np.array([pos[f] for f in fidx])], 1))
        print(f"{d}: {len(steps)} 帧，{time.time() - t0:.0f} s")


def cmd_train(a):
    if a.aug:
        return cmd_train_aug(a)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    items = []   # (grid memmap, row, target, weight)
    for d in a.processed:
        lab = json.load(open(os.path.join(d, LABEL_FILE)))
        g = np.load(os.path.join(d, GRID_FILE), mmap_mode="r")
        for s, r in np.load(os.path.join(d, IDX_FILE)):
            hm, w = target(lab["pos"].get(str(s), []), lab["ign"].get(str(s), []))
            items.append((g, int(r), hm, w, str(s) in lab["pos"]))
    npos = sum(it[4] for it in items)
    print(f"训练帧 {len(items)}（有鱼 {npos}，无鱼 {len(items) - npos}）")
    model = FishHR().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    rng = np.random.default_rng(0)
    for ep in range(a.epochs):
        model.train(); perm = rng.permutation(len(items)); tot = 0.0
        for s in range(0, len(perm), 16):
            b = [items[i] for i in perm[s:s + 16]]
            g = torch.from_numpy(np.stack([np.asarray(it[0][it[1]]) for it in b])).to(dev)
            hm = torch.from_numpy(np.stack([it[2] for it in b])).to(dev)
            w = torch.from_numpy(np.stack([it[3] for it in b])).to(dev)
            if rng.random() < 0.5:                     # horizontal flip (fish swim both ways)
                g, hm, w = g.flip(3), hm.flip(2), w.flip(2)
            loss = focal(model(g), hm, w)
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss)
        sched.step()
        print(f"  第 {ep:2d} 轮 训练损失 {tot / max(1, len(perm) // 16):.3f}", flush=True)
    torch.save({"arch": dict(dim=384, hidden=128, dropout=0.2), "state": model.state_dict(), "roi": list(HR_ROI),
                "size": [HR_W, HR_H]}, a.out)
    print(f"→ {a.out}")


def cmd_train_aug(a):
    """train on raw ROI images: random re-lighting (agent.photo_aug) -> frozen DINOv2 -> head, every step"""
    import threading, queue
    from .photo_aug import photometric
    from .vision_nav import DinoBackbone
    dino = DinoBackbone(cache_dir="models"); dev = dino.device
    items = []
    for d in a.processed:
        lab = json.load(open(os.path.join(d, LABEL_FILE)))
        g = np.load(os.path.join(d, IMG_FILE), mmap_mode="r")
        for s, r in np.load(os.path.join(d, IMG_IDX_FILE)):
            hm, w = target(lab["pos"].get(str(s), []), lab["ign"].get(str(s), []))
            items.append((g, int(r), hm, w, str(s) in lab["pos"]))
    npos = sum(it[4] for it in items)
    print(f"训练帧 {len(items)}（有鱼 {npos}，无鱼 {len(items) - npos}），光照增强 p={a.aug_p}")
    model = FishHR().to(dev)
    if a.init:                                         # fine-tune an existing head (keeps its calibration)
        model.load_state_dict(torch.load(a.init, map_location=dev, weights_only=False)["state"])
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    rng = np.random.default_rng(0); gen = torch.Generator(device=dev).manual_seed(0)
    mean, std = dino._mean, dino._std
    bs = a.batch
    for ep in range(a.epochs):
        model.train(); perm = rng.permutation(len(items)); tot = 0.0; t0 = time.time()
        q = queue.Queue(maxsize=6)

        def loader():                                  # disk -> pinned RAM in the background
            for s in range(0, len(perm), bs):
                b = [items[i] for i in perm[s:s + bs]]
                q.put((torch.from_numpy(np.stack([np.asarray(it[0][it[1]]) for it in b])).pin_memory(),
                       np.stack([it[2] for it in b]), np.stack([it[3] for it in b])))
            q.put(None)
        threading.Thread(target=loader, daemon=True).start()
        nb = 0
        while (got := q.get()) is not None:
            img, hm, w = got
            x = img.to(dev, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
            hm = torch.from_numpy(hm).to(dev); w = torch.from_numpy(w).to(dev)
            if rng.random() < 0.5:                     # horizontal flip (fish swim both ways)
                x, hm, w = x.flip(3), hm.flip(2), w.flip(2)
            x = photometric(x, gen, p=a.aug_p)
            with torch.no_grad():
                B, _, H, W = x.shape
                f = dino.model(pixel_values=((x - mean) / std).to(dino.dtype)).last_hidden_state[:, 1:, :]
                grid = f.float().transpose(1, 2).reshape(B, dino.dim, H // 14, W // 14)
            loss = focal(model(grid), hm, w)
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss); nb += 1
        sched.step()
        print(f"  第 {ep:2d} 轮 训练损失 {tot / max(1, nb):.3f}  {time.time() - t0:.0f} s", flush=True)
    torch.save({"arch": dict(dim=384, hidden=128, dropout=0.2), "state": model.state_dict(), "roi": list(HR_ROI),
                "size": [HR_W, HR_H], "aug": "photometric"}, a.out)
    print(f"→ {a.out}")


def main():
    ap = argparse.ArgumentParser(description="高清整屏找鱼头")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("heat", "labels", "extract", "images", "train"):
        p = sub.add_parser(n); p.add_argument("processed", nargs="+")
        if n in ("extract", "heat", "images"):
            p.add_argument("--force", action="store_true")
            p.add_argument("--batch", type=int, default=32, help="DINOv2 批大小（3090 24 GB 可用 32～64）")
            p.add_argument("--workers", type=int, default=0, help="并行解码进程数，0 = 自动")
        if n == "heat":
            p.add_argument("--model", default=os.path.join("models", "fish_head_hr.pt"))
        if n == "train":
            p.add_argument("--out", default=os.path.join("models", "fish_head_hr.pt")); p.add_argument("--epochs", type=int, default=15)
            p.add_argument("--aug", action="store_true", help="用原图 + 随机光照/天气增强在线过 DINOv2 训练（需先跑 images）")
            p.add_argument("--aug-p", type=float, default=0.85); p.add_argument("--batch", type=int, default=16)
            p.add_argument("--init", default="", help="从已有找鱼头权重开始微调"); p.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args()
    {"heat": cmd_heat, "labels": cmd_labels, "extract": cmd_extract, "images": cmd_images, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()
