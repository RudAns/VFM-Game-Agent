"""Learned bite detector + rod-state classifier on V-JEPA 2 dual-stream features.

    python -m agent.train_bite <processed_5hz_256 dirs...> --mirror --out models/bite_rod.pt

Replaces auto_fish's hand-written "hook now?" rule and tells it what the rod is doing, so it
never clicks blindly with the rod already out of the water. Labels come automatically from
the human recordings' left-button rhythm (5 Hz steps):

    walk ... [cast: short hold, aiming] ... waiting (bobber in water) ... [hook + fight] ... catch anim ...

  rod state  0 retracted (no line in water: walking, catch animation, reeled in)
             1 aiming    (left held to aim, before release)
             2 waiting   (bobber in the water, no fish yet)
             3 fighting  (hooked: white-line hold / red-line rapid clicking)
  bite       1 on the 3 steps up to the hook press (bobber dips), 0 on earlier waiting steps
             (and on waiting that ended with a plain reel-in, no fight).
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .extract import feature_file

STATES = ["retracted", "aiming", "waiting", "fighting"]
MIN_FIGHT = 6        # a press run shorter than this after waiting = plain reel-in, not a bite


def active_runs(act):
    """[(start, end)) runs of left-button activity, bridging 1-step gaps."""
    runs, n, i = [], len(act), 0
    while i < n:
        if act[i]:
            j = i
            while j < n and (act[j] or (j + 1 < n and act[j + 1])):
                j += 1
            runs.append((i, j)); i = j
        else:
            i += 1
    return runs


def build_labels(actions):
    held = actions["buttons_held"][:, 0] > 0
    rap = actions["rapid_click"] > 0 if "rapid_click" in actions.files else np.zeros(len(held), bool)
    walk = actions["keys_held"].any(1) if actions["keys_held"].shape[1] else np.zeros(len(held), bool)
    n = len(held)
    state = np.zeros(n, np.int64)          # default retracted
    bite = np.full(n, -1, np.int64)
    runs = active_runs(held | rap)
    in_water, wait_from = False, None
    for k, (s, e) in enumerate(runs):
        if not in_water:
            state[s:e] = 1                 # aiming hold
            in_water, wait_from = True, e
            continue
        # waiting from wait_from to s
        w0, w1 = wait_from, s
        walked = walk[w0:w1].sum() >= 3 or (w1 - w0) > 150
        if walked:                          # wandered off / too long: unsure what the rod did -> ignore
            state[w0:w1] = -1
            state[s:e] = 1                  # treat this press as a fresh cast
            in_water, wait_from = True, e
            continue
        state[w0:w1] = 2
        fight = (e - s) >= MIN_FIGHT or rap[s:e].any()
        if fight:
            state[s:e] = 3
            bite[w0:max(w0, s - 3)] = 0
            bite[max(w0, s - 2):s + 1] = 1
        else:                               # plain reel-in: rod comes back, no bite
            state[s:e] = -1
            bite[w0:s] = 0
        in_water = False
    if in_water and wait_from is not None:  # recording ended while waiting
        state[wait_from:] = -1
    # blur boundaries: one step either side of every state change is ignored
    ch = np.where(state[1:] != state[:-1])[0]
    for c in ch:
        state[max(0, c):c + 2] = -1
    return state, bite


class BiteRod(nn.Module):
    def __init__(self, tokens, dim, tok_dim=16, hidden=256, dropout=0.4):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, tok_dim))
        self.trunk = nn.Sequential(nn.Dropout(dropout), nn.Linear(tokens * tok_dim, hidden), nn.GELU(), nn.Dropout(dropout))
        self.state = nn.Linear(hidden, len(STATES))
        self.bite = nn.Linear(hidden, 1)

    def forward(self, feats):
        h = self.trunk(self.inp(feats.float()).flatten(1))
        return self.state(h), self.bite(h).squeeze(1)


def load_bite_rod(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = BiteRod(**ck["arch"]).to(device).eval()
    m.load_state_dict(ck["state"])
    return m, ck


def load_split(dirs, grid, mirror):
    parts = {"train": [], "val": []}
    for d in dirs:
        a = np.load(os.path.join(d, "actions.npz"))
        st, bt = build_labels(a)
        keep = a["focused"]
        f = np.load(os.path.join(d, feature_file(grid, dual=True)))
        cut = int(len(f) * 0.85)
        for name, sl in (("train", slice(0, cut)), ("val", slice(cut, len(f)))):
            m = keep[sl]
            parts[name].append((f[sl][m], st[sl][m], bt[sl][m]))
        if mirror:
            ff = np.load(os.path.join(d, feature_file(grid, dual=True, flip=True)))
            m = keep[:cut]
            parts["train"].append((ff[:cut][m], st[:cut][m], bt[:cut][m]))
    return {k: tuple(np.concatenate([p[i] for p in v]) for i in range(3)) for k, v in parts.items()}


def auc(score, y):
    pos, neg = score[y == 1], score[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser(description="咬钩检测 + 竿状态分类（V-JEPA 2 双流特征）")
    ap.add_argument("processed", nargs="+")
    ap.add_argument("--out", default=os.path.join("models", "bite_rod.pt"))
    ap.add_argument("--grid", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--mirror", action="store_true")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_split(a.processed, a.grid, a.mirror)
    T = {k: tuple(torch.as_tensor(x).to(dev) for x in v) for k, v in data.items()}
    ftr, str_, btr = T["train"]; fva, sva, bva = T["val"]
    cnt = np.bincount(data["train"][1][data["train"][1] >= 0], minlength=4)
    print(f"训练 {len(ftr)} 步，验证 {len(fva)} 步；竿状态 {dict(zip(STATES, cnt.tolist()))}；"
          f"咬钩正例 {int((data['train'][2] == 1).sum())} / 负例 {int((data['train'][2] == 0).sum())}"
          f"（验证 {int((data['val'][2] == 1).sum())} / {int((data['val'][2] == 0).sum())}）")
    w_state = torch.tensor((cnt.sum() / np.maximum(cnt, 1) / 4) ** 0.5, dtype=torch.float32, device=dev)
    nb = data["train"][2]
    pos_w = torch.tensor(((nb == 0).sum() / max(1, (nb == 1).sum())) ** 0.5, device=dev)
    _, tokens, dim = ftr.shape
    model = BiteRod(tokens, dim).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    best = (-1, None, None)
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(ftr), device=dev)
        for s in range(0, len(perm), a.batch):
            i = perm[s:s + a.batch]
            ls, lb = model(ftr[i])
            loss = F.cross_entropy(ls, str_[i], weight=w_state, ignore_index=-1)
            mb = btr[i] >= 0
            if mb.any():
                loss = loss + F.binary_cross_entropy_with_logits(lb[mb], btr[i][mb].float(), pos_weight=pos_w)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            ls, lb = model(fva)
        ps = ls.argmax(1).cpu().numpy(); ys = sva.cpu().numpy(); m = ys >= 0
        acc = (ps[m] == ys[m]).mean()
        recall = [float((ps[m][ys[m] == c] == c).mean()) if (ys[m] == c).any() else float("nan") for c in range(4)]
        pb = torch.sigmoid(lb).cpu().numpy(); yb = bva.cpu().numpy()
        au = auc(pb, yb)
        score = acc + (au if au == au else 0)
        if score > best[0]:
            best = (score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, (ep, acc, recall, au))
        if ep % 5 == 0 or ep == a.epochs - 1:
            print(f"  第 {ep:2d} 轮  竿状态准确率 {acc:.3f}  各类召回 {[round(r, 2) for r in recall]}  咬钩 AUC {au:.3f}")
    ep, acc, recall, au = best[2]
    print(f"最佳第 {ep} 轮：竿状态准确率 {acc:.3f}  各类召回 {dict(zip(STATES, [round(r, 2) for r in recall]))}  咬钩 AUC {au:.3f}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save({"arch": dict(tokens=tokens, dim=dim), "state": best[1], "states": STATES, "grid": a.grid}, a.out)
    print(f"→ {a.out}")


if __name__ == "__main__":
    main()
