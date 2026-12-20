"""Train a dedicated vision gate (V-JEPA 2 dual-stream + 256px RGB CropCNN) that predicts
whether the agent should be in FISHING mode (real fish visible / casting / waiting / reeling)
versus PATROL mode (walking along empty shore / inland recovery).

    python -m agent.train_gate <processed_dirs...> --mirror --out models/fish_gate.pt
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import CROP_BOX, GRID
from .extract import feature_file
from .policy import CropCNN
from .train import fetch_crop_batch


class FishGate(nn.Module):
    """Single-frame 256px RGB CropCNN gate (3 ch only, NO video-motion input) so it CANNOT
    cheat by detecting 'standing still vs walking' and must rely purely on water/fish/line pixels."""

    def __init__(self, hidden=256, dropout=0.4):
        super().__init__()
        self.cnn = CropCNN(in_ch=3, out_dim=hidden, dropout=dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, feats, crop_rgb):
        # Accept (feats, crop_rgb) for API uniformity; take ONLY the latest single RGB frame (last 3 channels)
        x = crop_rgb[:, -3:].float()
        return self.head(self.cnn(x)).squeeze(1)


def load_gate(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = FishGate(**ck["arch"]).to(device).eval()
    m.load_state_dict(ck["state"])
    return m, ck


def build_gate_labels(actions):
    """Derive clean fishing-vs-patrol labels automatically from actions.npz:
      1 (fishing): active left/rapid, 1.0s (5 steps) pre-cast lead-in, and standing bobber-wait
                   gaps between cast and reel (<= 8s, no walking keys held).
      0 (patrol):  walking (any key held) at least 2.0s (10 steps) away from any left/rapid.
     -1 (ignore):  ambiguous transition zone (1.0s..2.0s before cast, or idle post-catch).
    """
    bh = actions["buttons_held"][:, 0] > 0
    rp = actions["rapid_click"] > 0 if "rapid_click" in actions.files else np.zeros(len(bh), bool)
    kh = actions["keys_held"].any(1) if actions["keys_held"].shape[1] else np.zeros(len(bh), bool)
    n = len(bh)
    act = bh | rp

    y = np.full(n, -1, np.int8)

    # Mark active left / rapid + 1.0s pre-cast lead-in as fishing (1)
    for i in np.where(act)[0]:
        y[i] = 1
    onsets = [i for i in range(1, n) if act[i] and not act[i - 1]]
    for o in onsets:
        # Only extend pre-cast lead-in if not already walking rapidly far away
        y[max(0, o - 5):o] = 1

    # Mark bobber-wait gaps (standing still between a cast and subsequent reel, <= 40 steps = 8s) as fishing (1)
    i = 0
    while i < n:
        if act[i]:
            j = i + 1
            while j < n and not act[j] and not kh[j] and (j - i) <= 45:
                j += 1
            if j < n and act[j]:
                y[i:j] = 1
            i = j
        else:
            i += 1

    # Mark clean patrolling steps (walking, >= 2.0s away from any left/rapid) as patrol (0)
    near_act = np.zeros(n, bool)
    for idx in np.where(act)[0]:
        near_act[max(0, idx - 10):min(n, idx + 10)] = True
    patrol = kh & (~near_act)
    y[patrol] = 0
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("processed", nargs="+")
    ap.add_argument("--out", default=os.path.join("models", "fish_gate.pt"))
    ap.add_argument("--grid", type=int, default=GRID)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--mirror", action="store_true")
    a = ap.parse_args()

    crop_store = []
    parts = {"train": [], "val": []}
    crop_box = None
    for d in a.processed:
        voc = json.load(open(os.path.join(d, "vocab.json"), encoding="utf-8"))
        if crop_box is None and "crop_box" in voc:
            crop_box = voc["crop_box"]
        act = np.load(os.path.join(d, "actions.npz"))
        f = np.load(os.path.join(d, feature_file(a.grid, dual=True, flip=False)))
        crops = np.load(os.path.join(d, "crops.npy"))
        n = len(f)
        if "empty_neg" in os.path.abspath(d).lower():
            y = np.zeros(n, np.int8)  # self-play confirmed empty-water hard negative
        else:
            y = build_gate_labels(act)
        focused = act["focused"]
        seg_id = len(crop_store)
        crop_store.append((crops, False))
        rows = dict(f=f, y=y.astype(np.float32), c_seg=np.full(n, seg_id, np.int32), c_idx=np.arange(n, dtype=np.int32))
        cut = int(n * 0.85)
        for name, sl in (("train", slice(0, cut)), ("val", slice(cut, n))):
            keep = focused[sl] & (y[sl] >= 0)
            parts[name].append({k: v[sl][keep] for k, v in rows.items()})
        if a.mirror:
            ff_path = os.path.join(d, feature_file(a.grid, dual=True, flip=True))
            if os.path.exists(ff_path):
                ff = np.load(ff_path)
                m_id = len(crop_store)
                crop_store.append((crops, True))
                m_rows = dict(f=ff, y=y.astype(np.float32), c_seg=np.full(n, m_id, np.int32), c_idx=np.arange(n, dtype=np.int32))
                keep = focused[:cut] & (y[:cut] >= 0)
                parts["train"].append({k: v[:cut][keep] for k, v in m_rows.items()})

    cat = {name: {k: np.concatenate([p[k] for p in ps]) for k in ps[0]} for name, ps in parts.items()}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr_f = torch.as_tensor(cat["train"]["f"], device=dev)
    tr_y = torch.as_tensor(cat["train"]["y"], device=dev)
    va_f = torch.as_tensor(cat["val"]["f"], device=dev)
    va_y = torch.as_tensor(cat["val"]["y"], device=dev)
    tr_seg, tr_idx = cat["train"]["c_seg"], cat["train"]["c_idx"]
    va_seg, va_idx = cat["val"]["c_seg"], cat["val"]["c_idx"]
    n, tokens, dim = tr_f.shape
    print(f"Gate 训练 {n} 步（正样本 {int(tr_y.sum())}, 负样本 {int((1-tr_y).sum())}），"
          f"验证 {len(va_f)} 步（正样本 {int(va_y.sum())}, 负样本 {int((1-va_y).sum())}）")

    pos_rate = float(tr_y.mean().item())
    pos_w = torch.tensor((1.0 - pos_rate) / max(pos_rate, 1e-3), device=dev).clamp(0.5, 2.0)
    model = FishGate(hidden=256, dropout=0.4).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

    best_f1, best_ep, best_state, best_stats = -1.0, -1, None, None
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(n, device=dev)
        perm_cpu = perm.cpu().numpy()
        for s in range(0, n, a.batch):
            idx = perm[s:s + a.batch]
            ic = perm_cpu[s:s + a.batch]
            cb = fetch_crop_batch(crop_store, tr_seg[ic], tr_idx[ic], dev, augment=True)
            loss = F.binary_cross_entropy_with_logits(model(tr_f[idx], cb), tr_y[idx], pos_weight=pos_w)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            logits = []
            for s in range(0, len(va_f), 128):
                e = min(len(va_f), s + 128)
                cb = fetch_crop_batch(crop_store, va_seg[s:e], va_idx[s:e], dev, augment=False)
                logits.append(model(va_f[s:e], cb))
            lg = torch.cat(logits, dim=0)
            vl = float(F.binary_cross_entropy_with_logits(lg, va_y, pos_weight=pos_w))
            pred = (lg > 0).float()
            tp = (pred * va_y).sum().item(); fp = (pred * (1 - va_y)).sum().item(); fn = ((1 - pred) * va_y).sum().item()
            prec = tp / (tp + fp + 1e-6); rec = tp / (tp + fn + 1e-6); f1 = 2 * prec * rec / (prec + rec + 1e-6)
        if f1 > best_f1:
            best_f1, best_ep = f1, ep
            best_stats = (vl, prec, rec, int(tp), int(fp), int(fn))
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 5 == 0 or ep == a.epochs - 1:
            print(f"  第 {ep:2d} 轮  loss {vl:.3f}  F1 {f1:.3f}  prec {prec:.3f}  rec {rec:.3f} (FP={int(fp)}, FN={int(fn)})")

    vl, prec, rec, tp, fp, fn = best_stats
    print(f"最佳第 {best_ep:2d} 轮  loss {vl:.3f}  F1 {best_f1:.3f}  prec {prec:.3f}  rec {rec:.3f} (TP={tp}, FP={fp}, FN={fn})")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save({"arch": dict(hidden=256, dropout=0.4),
                "state": best_state, "grid": a.grid, "dual": True, "temporal": "last",
                "crop_box": crop_box or list(CROP_BOX)}, a.out)
    print(f"→ {a.out}")


if __name__ == "__main__":
    main()
