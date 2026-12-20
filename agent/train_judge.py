"""Train a lightweight visual catch-success judge on V-JEPA 2 dual-stream features.
Predicts p_catch in [0, 1] when the fish-caught celebration (giant fish popup or rod-lift sparkle)
appears on screen right after reeling finishes, so self-play can automatically keep only
successful fishing trajectories.

    python -m agent.train_judge <processed_dirs...> --mirror --out models/catch_judge.pt
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import GRID
from .extract import feature_file


class CatchJudge(nn.Module):
    def __init__(self, tokens, dim, tok_dim=16, hidden=256, dropout=0.4):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, tok_dim))
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(tokens * tok_dim, hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden, 1),
        )

    def forward(self, feats):
        h = self.inp(feats.float()).flatten(1)
        return self.head(h).squeeze(1)


def load_judge(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = CatchJudge(**ck["arch"]).to(device).eval()
    m.load_state_dict(ck["state"])
    return m, ck


def build_catch_labels(actions):
    """Automatically label catch-celebration windows (+0.4s..+2.2s after a true reel ends)."""
    bh = actions["buttons_held"][:, 0] > 0
    rp = actions["rapid_click"] > 0 if "rapid_click" in actions.files else np.zeros(len(bh), bool)
    act = bh | rp
    n = len(act)
    y = np.zeros(n, np.int8)

    i = 0
    while i < n:
        if act[i]:
            j = i
            while j < n and (act[j] or (j + 2 < n and act[j + 1:j + 3].any())):
                j += 1
            dur = j - i
            has_rapid = rp[i:j].any()
            quiet_after = not act[j:min(n, j + 12)].any()
            if (dur >= 10 or has_rapid) and quiet_after:
                # Ignore tight transition boundary [j-2..j+2) and [j+11..j+18)
                y[max(0, j - 2):min(n, j + 18)] = -1
                # Positive celebration window: +0.4s..+2.2s (steps j+2..j+11)
                y[min(n, j + 2):min(n, j + 11)] = 1
            i = j + 12
        else:
            i += 1
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("processed", nargs="+")
    ap.add_argument("--out", default=os.path.join("models", "catch_judge.pt"))
    ap.add_argument("--grid", type=int, default=GRID)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--mirror", action="store_true")
    a = ap.parse_args()

    parts = {"train": [], "val": []}
    for d in a.processed:
        act = np.load(os.path.join(d, "actions.npz"))
        f = np.load(os.path.join(d, feature_file(a.grid, dual=True, flip=False)))
        y = build_catch_labels(act)
        focused = act["focused"]
        cut = int(len(f) * 0.85)
        for name, sl in (("train", slice(0, cut)), ("val", slice(cut, len(f)))):
            keep = focused[sl] & (y[sl] >= 0)
            parts[name].append((f[sl][keep], y[sl][keep].astype(np.float32)))
        if a.mirror:
            ff_path = os.path.join(d, feature_file(a.grid, dual=True, flip=True))
            if os.path.exists(ff_path):
                ff = np.load(ff_path)
                keep = focused[:cut] & (y[:cut] >= 0)
                parts["train"].append((ff[:cut][keep], y[:cut][keep].astype(np.float32)))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr_f = torch.as_tensor(np.concatenate([x for x, _ in parts["train"]]), device=dev)
    tr_y = torch.as_tensor(np.concatenate([y for _, y in parts["train"]]), device=dev)
    va_f = torch.as_tensor(np.concatenate([x for x, _ in parts["val"]]), device=dev)
    va_y = torch.as_tensor(np.concatenate([y for _, y in parts["val"]]), device=dev)
    n, tokens, dim = tr_f.shape
    print(f"CatchJudge 训练 {n} 步（正样本 {int(tr_y.sum())}），验证 {len(va_f)} 步（正样本 {int(va_y.sum())}）")

    pos_rate = float(tr_y.mean().item())
    pos_w = torch.tensor((1.0 - pos_rate) / max(pos_rate, 1e-3), device=dev).sqrt().clamp(1.0, 5.0)
    model = CatchJudge(tokens, dim).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

    best_f1, best_ep, best_state, best_stats = -1.0, -1, None, None
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(n, device=dev)
        for s in range(0, n, a.batch):
            idx = perm[s:s + a.batch]
            loss = F.binary_cross_entropy_with_logits(model(tr_f[idx]), tr_y[idx], pos_weight=pos_w)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            lg = model(va_f)
            vl = float(F.binary_cross_entropy_with_logits(lg, va_y, pos_weight=pos_w))
            pred = (lg > 0).float()
            tp = (pred * va_y).sum().item(); fp = (pred * (1 - va_y)).sum().item(); fn = ((1 - pred) * va_y).sum().item()
            prec = tp / (tp + fp + 1e-6); rec = tp / (tp + fn + 1e-6); f1 = 2 * prec * rec / (prec + rec + 1e-6)
        if f1 > best_f1:
            best_f1, best_ep = f1, ep
            best_stats = (vl, prec, rec, int(tp), int(fp), int(fn))
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0 or ep == a.epochs - 1:
            print(f"  第 {ep:2d} 轮  loss {vl:.3f}  F1 {f1:.3f}  prec {prec:.3f}  rec {rec:.3f} (FP={int(fp)}, FN={int(fn)})")

    vl, prec, rec, tp, fp, fn = best_stats
    print(f"最佳第 {best_ep:2d} 轮  loss {vl:.3f}  F1 {best_f1:.3f}  prec {prec:.3f}  rec {rec:.3f} (TP={tp}, FP={fp}, FN={fn})")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save({"arch": dict(tokens=tokens, dim=dim, tok_dim=16, hidden=256, dropout=0.4),
                "state": best_state, "grid": a.grid, "dual": True, "temporal": "last"}, a.out)
    print(f"→ {a.out}")


if __name__ == "__main__":
    main()
