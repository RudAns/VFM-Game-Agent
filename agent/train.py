"""Behavior cloning: V-JEPA 2 features -> the action you took in that 200 ms step.

    python -m agent.train data/recordings/*/*/processed_5hz_256 --out models/policy.pt
    python -m agent.train <processed> --keys Z --buttons left --no-mouse --out models/policy_fish.pt

--keys / --buttons limit what the policy learns (and later presses); --no-mouse drops the
mouse heads from the loss, and agent.play then never moves the mouse.

Uses every processed segment given; the last 15 % of each segment is held out to
watch for overfitting. Prints one sanity line: how often "repeat the previous step"
would already be right, so an accuracy number has something to stand against.
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from dataset.build import vk_name

from .encoder import CROP_BOX, GRID
from .extract import feature_file
from .policy import N_BINS, Policy, mouse_bin

BUTTONS = ["left", "right", "middle", "x1", "x2"]


def _step_weights(btn_arr, rapid_arr):
    """Automatically emphasize key decision transitions (cast onset/release, red/white switches)
    and pure empty-water patrolling segments (hard negatives with zero casts)."""
    n = len(rapid_arr)
    wb = np.ones(n, np.float32)
    wr = np.ones(n, np.float32)
    if btn_arr.shape[1]:
        b0 = btn_arr[:, 0] > 0.5
        if b0.any():
            edges = np.where(b0[1:] != b0[:-1])[0] + 1
            for e in edges:
                wb[max(0, e - 1):min(n, e + 2)] = 3.0
    r0 = rapid_arr[:, 0] > 0.5
    if r0.any():
        edges = np.where(r0[1:] != r0[:-1])[0] + 1
        for e in edges:
            wr[max(0, e - 1):min(n, e + 2)] = 3.0
    return wb[:, None], wr[:, None]


def load_dirs(dirs, key_names=None, buttons=None, grid=GRID, dual=False, mirror=False, flip_dirs=(), use_crop_cnn=False, patrol_only=False,
              use_fish=False):
    vks = sorted({vk for d in dirs for vk in json.load(open(os.path.join(d, "vocab.json"), encoding="utf-8"))["vk"]})
    if mirror or flip_dirs:
        # Mirroring swaps A (0x41) <-> D (0x44); ensure both exist if either is present
        if 0x41 in vks and 0x44 not in vks:
            vks = sorted(vks + [0x44])
        elif 0x44 in vks and 0x41 not in vks:
            vks = sorted(vks + [0x41])
    if key_names is not None:
        want = {k.lower() for k in key_names}
        missing = want - {vk_name(vk).lower() for vk in vks}
        if missing:
            print(f"注意：录像里没有这些键：{sorted(missing)}")
        vks = [vk for vk in vks if vk_name(vk).lower() in want]
    bcols = [BUTTONS.index(b) for b in (BUTTONS if buttons is None else buttons)]
    col = {vk: i for i, vk in enumerate(vks)}
    ai, di = col.get(0x41), col.get(0x44)
    parts = {"train": [], "val": []}
    crop_store = []  # list of (crops_uint8 [N, H, W, 3], flip_bool)
    crop_box = None
    for d in dirs:
        use_flip = any(tag in d for tag in flip_dirs)
        voc = json.load(open(os.path.join(d, "vocab.json"), encoding="utf-8"))
        if crop_box is None and "crop_box" in voc:
            crop_box = voc["crop_box"]
        a = np.load(os.path.join(d, "actions.npz"))
        f = np.load(os.path.join(d, feature_file(grid, dual=dual, flip=use_flip)))
        n = len(f)
        keys = np.zeros((n, len(vks)), np.float32)
        for j, vk in enumerate(voc["vk"]):
            if vk in col:
                keys[:, col[vk]] = a["keys_held"][:, j]
        mouse = a["mouse"].copy()
        if use_flip:
            if ai is not None and di is not None:
                keys[:, ai], keys[:, di] = keys[:, di].copy(), keys[:, ai].copy()
            mouse[:, 0] = -mouse[:, 0]
        btn = a["buttons_held"][:, bcols].astype(np.float32)
        rap = (a["rapid_click"] if "rapid_click" in a.files else np.zeros(n, bool))[:, None].astype(np.float32)
        wb, wr = _step_weights(btn, rap)
        seg_id = len(crop_store)
        if use_crop_cnn:
            crop_store.append((np.load(os.path.join(d, "crops.npy")), use_flip))
        focused = a["focused"].copy()
        if os.path.exists(os.path.join(d, "human.npy")):
            # DAgger recording (agent.dagger_mask): keep only steps the human was in control of
            focused = focused & np.load(os.path.join(d, "human.npy"))
        if patrol_only:
            # Keep ONLY pure walking/patrol steps (>= 1.5s away from any cast/reel) so post-cast camera whips never leak in
            bh0 = a["buttons_held"][:, 0] > 0
            rp0 = a["rapid_click"] > 0 if "rapid_click" in a.files else np.zeros(n, bool)
            near_fish = np.zeros(n, bool)
            for idx in np.where(bh0 | rp0)[0]:
                near_fish[max(0, idx - 7):min(n, idx + 8)] = True
            walk_any = a["keys_held"].any(1) if a["keys_held"].shape[1] else np.zeros(n, bool)
            focused = focused & walk_any & (~near_fish)
        rows = dict(f=f, keys=keys, buttons=btn,
                    mx=mouse_bin(mouse[:, 0]), my=mouse_bin(mouse[:, 1]),
                    mouse=mouse, focused=focused, rapid=rap,
                    w_btn=wb, w_rapid=wr,
                    c_seg=np.full(n, seg_id, np.int32), c_idx=np.arange(n, dtype=np.int32))
        if use_fish:   # DINOv2 fish-finder heatmaps from agent.extract_fish (opt-in; off for every older script)
            rows["fish"] = np.load(os.path.join(d, "fish_heat_flip.npy" if use_flip else "fish_heat.npy"))
        cut = int(n * 0.85)
        for name, sl in (("train", slice(0, cut)), ("val", slice(cut, n))):
            part = {k: v[sl] for k, v in rows.items()}
            keep = part["focused"]
            parts[name].append({k: v[keep] for k, v in part.items()})
        if mirror and not use_flip:
            ff = np.load(os.path.join(d, feature_file(grid, dual=dual, flip=True)))
            m_keys = keys.copy()
            if ai is not None and di is not None:
                m_keys[:, ai], m_keys[:, di] = keys[:, di], keys[:, ai]
            m_mouse = mouse.copy()
            m_mouse[:, 0] = -m_mouse[:, 0]
            m_seg_id = len(crop_store)
            if use_crop_cnn:
                crop_store.append((crop_store[seg_id][0], True))
            m_rows = dict(f=ff, keys=m_keys, buttons=rows["buttons"],
                          mx=mouse_bin(m_mouse[:, 0]), my=rows["my"],
                          mouse=m_mouse, focused=rows["focused"], rapid=rows["rapid"],
                          w_btn=wb, w_rapid=wr,
                          c_seg=np.full(n, m_seg_id, np.int32), c_idx=np.arange(n, dtype=np.int32))
            if use_fish:
                m_rows["fish"] = np.load(os.path.join(d, "fish_heat_flip.npy"))
            # Mirror ONLY the training slice so validation stays strictly leak-free
            mpart = {k: v[:cut] for k, v in m_rows.items()}
            mkeep = mpart["focused"]
            parts["train"].append({k: v[mkeep] for k, v in mpart.items()})
    cat = {name: {k: np.concatenate([p[k] for p in ps]) for k in ps[0]} for name, ps in parts.items()}
    return cat, vks, (crop_box or list(CROP_BOX)), crop_store


def fetch_crop_batch(crop_store, seg_ids, t_idxs, dev, augment=False):
    """Build [B, 6, H, W] float32 in [0, 1] from (t-1, t) crop frames."""
    B = len(seg_ids)
    H, W = crop_store[0][0].shape[1:3]
    arr = np.empty((B, H, W, 6), np.uint8)
    for k in range(B):
        imgs, fl = crop_store[int(seg_ids[k])]
        t = int(t_idxs[k])
        p = max(0, t - 1)
        if fl:
            arr[k, :, :, :3] = imgs[p][:, ::-1, :]
            arr[k, :, :, 3:] = imgs[t][:, ::-1, :]
        else:
            arr[k, :, :, :3] = imgs[p]
            arr[k, :, :, 3:] = imgs[t]
    x = torch.from_numpy(arr).to(dev, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
    if augment:
        # Gentle brightness/contrast jitter (+/- 8%) and random +/- 4px shift for spatial generalization
        scale = 1.0 + (torch.rand((B, 1, 1, 1), device=dev) * 0.16 - 0.08)
        bias = torch.rand((B, 1, 1, 1), device=dev) * 0.06 - 0.03
        x = (x * scale + bias).clamp_(0.0, 1.0)
        pad = 4
        xp = F.pad(x, (pad, pad, pad, pad), mode="replicate")
        ox = int(torch.randint(0, 2 * pad + 1, (1,)).item())
        oy = int(torch.randint(0, 2 * pad + 1, (1,)).item())
        x = xp[:, :, oy:oy + H, ox:ox + W]
    return x


def bin_centers(bins, values):
    """Typical raw mouse value for each bin, from the training data (0 for empty bins)."""
    c = np.zeros(N_BINS, np.float32)
    for b in range(N_BINS):
        v = values[bins == b]
        if len(v):
            c[b] = np.median(v)
    return c


def losses(out, batch, pos_w_keys, pos_w_btn, use_mouse=True, pos_w_rapid=None):
    lr = F.binary_cross_entropy_with_logits(out["rapid"], batch["rapid"], pos_weight=pos_w_rapid, reduction="none")
    loss = (lr * batch["w_rapid"]).mean()
    if batch["keys"].shape[1]:
        loss = loss + F.binary_cross_entropy_with_logits(out["keys"], batch["keys"], pos_weight=pos_w_keys)
    if batch["buttons"].shape[1]:
        lb = F.binary_cross_entropy_with_logits(out["buttons"], batch["buttons"], pos_weight=pos_w_btn, reduction="none")
        loss = loss + (lb * batch["w_btn"]).mean()
    if use_mouse:
        loss = loss + F.cross_entropy(out["mx"], batch["mx"]) + F.cross_entropy(out["my"], batch["my"])
    return loss


def f1(pred, true):
    tp = (pred * true).sum(); fp = (pred * (1 - true)).sum(); fn = ((1 - pred) * true).sum()
    return float(2 * tp / (2 * tp + fp + fn + 1e-6))


def metrics(out, batch):
    kf = f1((out["keys"] > 0).float(), batch["keys"])
    bf = f1((out["buttons"] > 0).float(), batch["buttons"])
    mx = (out["mx"].argmax(1) == batch["mx"]).float().mean().item()
    my = (out["my"].argmax(1) == batch["my"]).float().mean().item()
    rf = f1((out["rapid"] > 0).float(), batch["rapid"])
    return kf, bf, rf, mx, my


def repeat_last(d):
    return (f1(d["keys"][:-1], d["keys"][1:]), f1(d["buttons"][:-1], d["buttons"][1:]),
            f1(d["rapid"][:-1], d["rapid"][1:]),
            (d["mx"][1:] == d["mx"][:-1]).mean(), (d["my"][1:] == d["my"][:-1]).mean())


def fmt(kf, bf, rf, mx, my, use_mouse):
    s = f"按键 F1 {kf:.2f}  按钮 F1 {bf:.2f}  连点 F1 {rf:.2f}"
    return s + (f"  鼠标 x/y 档位准确率 {mx:.2f}/{my:.2f}" if use_mouse else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("processed", nargs="+")
    ap.add_argument("--out", default=os.path.join("models", "policy.pt"))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.4)
    ap.add_argument("--keys", help="只学这些键，逗号分隔，如 Z 或 W,A,S,D；默认全部")
    ap.add_argument("--buttons", help="只学这些鼠标按钮，逗号分隔（left,right,middle,x1,x2）；默认全部")
    ap.add_argument("--grid", type=int, default=GRID, help="用哪种特征：4 = features.npy，8 = features_g8.npy")
    ap.add_argument("--dual", action="store_true", help="使用全局 + 高清局部裁图双流特征")
    ap.add_argument("--crop-cnn", action="store_true", help="附加端到端可训练高清 RGB 裁图 CNN 分支（最新 2 帧）")
    ap.add_argument("--mirror", action="store_true", help="在训练集加入水平镜像样本（A<->D、dx 取反）以翻倍数据并消除左右偏置")
    ap.add_argument("--flip-dirs", default="", help="逗号分隔的目录关键字：这些目录只使用水平镜像版（例如把顺时针录像统一翻成逆时针）")
    ap.add_argument("--patrol-only", action="store_true", help="只用纯走路巡逻步训练（自动过滤钓鱼前后的猛甩镜头）")
    ap.add_argument("--no-mouse", action="store_true", help="不学鼠标移动，试玩时也不移动鼠标")
    a = ap.parse_args()
    key_names = [k.strip() for k in a.keys.split(",") if k.strip()] if a.keys else None
    flip_dirs = tuple(s.strip() for s in a.flip_dirs.split(",") if s.strip())
    buttons = [] if a.buttons == "none" else ([b.strip().lower() for b in a.buttons.split(",") if b.strip()] if a.buttons else list(BUTTONS))
    bad = [b for b in buttons if b not in BUTTONS]
    if bad:
        raise SystemExit(f"未知按钮 {bad}，可选：{BUTTONS}")
    use_mouse = not a.no_mouse

    data, vks, crop_box, crop_store = load_dirs(a.processed, key_names, buttons, a.grid, dual=a.dual,
                                                mirror=a.mirror, flip_dirs=flip_dirs, use_crop_cnn=a.crop_cnn,
                                                patrol_only=a.patrol_only)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    T = {name: {k: torch.as_tensor(v if k not in ("mx", "my") else v.astype(np.int64)).to(dev)
                for k, v in d.items() if k not in ("mouse", "focused", "c_seg", "c_idx")} for name, d in data.items()}
    tr, va = T["train"], T["val"]
    n, tokens, dim = tr["f"].shape
    tag = f"{'双流' if a.dual else '单流'}{'+CropCNN' if a.crop_cnn else ''}{'+镜像增强' if a.mirror else ''}{'+单向翻转' if flip_dirs else ''}"
    print(f"训练 {n} 步，验证 {len(va['f'])} 步，特征 {tokens}x{dim}（{tag}）；"
          f"按键 {[vk_name(v) for v in vks]}，按钮 {buttons}，鼠标移动 {'学' if use_mouse else '不学'}")

    pos = tr["keys"].mean(0).clamp(min=1e-3); pos_w_keys = ((1 - pos) / pos).sqrt().clamp(min=1.0, max=3.0)
    pos_w_btn = torch.ones(len(buttons), device=dev)  # left hold is ~30% positive; keep calibrated to avoid empty-water false casts
    posr = tr["rapid"].mean(0).clamp(min=1e-3); pos_w_rapid = ((1 - posr) / posr).sqrt().clamp(min=1.0, max=3.0)
    has_val_keys = bool(va["keys"].sum().item() > 0) if len(vks) else False
    has_val_rapid = bool(va["rapid"].sum().item() > 0)
    if a.patrol_only:
        has_val_rapid = False
    print(f"连点步：训练 {int(tr['rapid'].sum())}，验证 {int(va['rapid'].sum())}")
    model = Policy(tokens, dim, len(vks), n_buttons=len(buttons), dropout=a.dropout, rapid=True,
                   use_crop_cnn=a.crop_cnn).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    best_score, best_vl, best_ep, best_m, best_state, best_key_f1 = -1.0, 1e9, -1, None, None, None
    tr_seg, tr_idx = data["train"]["c_seg"], data["train"]["c_idx"]
    va_seg, va_idx = data["val"]["c_seg"], data["val"]["c_idx"]
    n_val = len(va["f"])
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(n, device=dev)
        perm_cpu = perm.cpu().numpy()
        for s in range(0, n, a.batch):
            idx = perm[s:s + a.batch]
            b = {k: v[idx] for k, v in tr.items()}
            if a.crop_cnn:
                ic = perm_cpu[s:s + a.batch]
                cb = fetch_crop_batch(crop_store, tr_seg[ic], tr_idx[ic], dev, augment=True)
                out_b = model(b["f"], cb)
            else:
                out_b = model(b["f"])
            loss = losses(out_b, b, pos_w_keys, pos_w_btn, use_mouse, pos_w_rapid)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            if a.crop_cnn:
                outs = []
                for s in range(0, n_val, 128):
                    e = min(n_val, s + 128)
                    cb = fetch_crop_batch(crop_store, va_seg[s:e], va_idx[s:e], dev, augment=False)
                    outs.append(model(va["f"][s:e], cb))
                out = {k: torch.cat([o[k] for o in outs], dim=0) for k in outs[0]}
            else:
                out = model(va["f"])
            vl = float(losses(out, va, pos_w_keys, pos_w_btn, use_mouse, pos_w_rapid))
            m = metrics(out, va)
        kf, bf, rf, mx, my = m
        parts = []
        if len(buttons):
            parts.append(bf)
        if has_val_keys:
            parts.append(kf)
        if has_val_rapid:
            parts.append(rf)
        if use_mouse:
            parts.append(0.5 * (mx + my))
        score = sum(parts) / max(1, len(parts))
        if score > best_score:
            best_score, best_vl, best_ep, best_m = score, vl, ep, m
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_key_f1 = {vk_name(vks[i]): f1((out["keys"][:, i] > 0).float(), va["keys"][:, i])
                           for i in range(len(vks))}
        if ep % 10 == 0 or ep == a.epochs - 1:
            print(f"  第 {ep:3d} 轮  综合分 {score:.3f}  验证损失 {vl:.3f}  {fmt(*m, use_mouse)}")

    print(f"最佳第 {best_ep:3d} 轮  综合分 {best_score:.3f}  验证损失 {best_vl:.3f}  {fmt(*best_m, use_mouse)}")
    if best_key_f1:
        print("  分键 F1：" + "  ".join(f"{k}={v:.2f}" for k, v in best_key_f1.items()))
    print(f"参照：照抄上一步  {fmt(*repeat_last(data['val']), use_mouse)}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save({"arch": dict(tokens=tokens, dim=dim, n_keys=len(vks), n_buttons=len(buttons), dropout=a.dropout,
                             rapid=True, tok_dim=16, use_crop_cnn=a.crop_cnn), "state": best_state,
                "grid": a.grid, "dual": a.dual, "use_crop_cnn": a.crop_cnn, "temporal": "last" if a.dual else "mean",
                "crop_box": crop_box if (a.dual or a.crop_cnn) else None,
                "has_rapid": True,
                "vk": vks, "buttons": buttons, "use_mouse": use_mouse, "mx_centers": bin_centers(data["train"]["mx"], data["train"]["mouse"][:, 0]),
                "my_centers": bin_centers(data["train"]["my"], data["train"]["mouse"][:, 1]),
                "hz": 5}, a.out)
    print(f"→ {a.out}（取验证综合分最高的一轮）")


if __name__ == "__main__":
    main()
