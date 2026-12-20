"""Pretrained DINOv2-small dense visual perception for island patrolling & fish-shadow localization:

1. DinoBackbone: frozen facebook/dinov2-small (~85 MB, ~6 ms on RTX 3090 in fp16).
   Produces crisp semantic patch grids (no 8x8 pooling blur, strong few-shot & zero-shot
   generalization across outfits, lighting, wave reflections, and unseen trees/rocks).

2. FishDetector: 2-layer conv heatmap head over DINOv2-small @ 448x336 (32x24 dense patches)
   on wide water ROI (x: 0.10..0.90, y: 0.12..0.72). Outputs (conf, full_x, full_y).

3. PatrolNet: DAVE-2 shifted-view coastline steering head over DINOv2-small @ 224x168 (16x12
   dense patches). Actively steers RIGHT away from beach/trees back to sea and LEFT away from
   deep water back to shore.
"""
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DINO_REPO = "facebook/dinov2-small"
FISH_ROI = (0.10, 0.12, 0.90, 0.72)  # normalized (x1, y1, x2, y2) covering wide forward + side water
FISH_W, FISH_H = 448, 336            # 32 x 24 DINOv2 patches (patch=14)
HEAT_W, HEAT_H = FISH_W // 14, FISH_H // 14
PATROL_W, PATROL_H = 224, 168        # 16 x 12 DINOv2 patches (patch=14)
PW, PH = PATROL_W // 14, PATROL_H // 14

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def extract_fish_roi(rgb, box=FISH_ROI, size=(FISH_W, FISH_H)):
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = box
    crop = rgb[int(h * y1):int(h * y2), int(w * x1):int(w * x2)]
    return cv2.resize(crop, size, interpolation=cv2.INTER_AREA)


class DinoBackbone:
    def __init__(self, repo=DINO_REPO, cache_dir="models", device=None):
        from transformers import AutoModel
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(repo, dtype=self.dtype, cache_dir=cache_dir).to(self.device).eval()
        self.dim = self.model.config.hidden_size  # 384 for dinov2-small
        self._mean = torch.tensor(MEAN, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(STD, device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def patch_grid(self, imgs_rgb):
        """imgs_rgb: uint8 [B, H, W, 3] (H, W multiples of 14) -> float32 [B, C, H/14, W/14]."""
        B, H, W, _ = imgs_rgb.shape
        x = imgs_rgb if torch.is_tensor(imgs_rgb) else torch.from_numpy(np.ascontiguousarray(imgs_rgb))
        x = x.to(self.device).permute(0, 3, 1, 2).float().div_(255.0)
        x = ((x - self._mean) / self._std).to(self.dtype)
        out = self.model(pixel_values=x).last_hidden_state[:, 1:, :]  # drop CLS -> [B, N, D]
        return out.float().transpose(1, 2).reshape(B, self.dim, H // 14, W // 14)


class FishHead(nn.Module):
    """Dense heatmap head over DINOv2 patch grid [B, 384, 24, 32] -> [B, 1, 24, 32] logits."""

    def __init__(self, dim=384, hidden=128, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dim, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden), nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(hidden, hidden // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden // 2), nn.GELU(),
            nn.Conv2d(hidden // 2, 1, 1),
        )
        nn.init.constant_(self.net[-1].bias, -3.5)

    def forward(self, grid):
        return self.net(grid)

    @torch.no_grad()
    def detect_from_grid(self, grid, box=FISH_ROI, mask_char=True):
        hm = torch.sigmoid(self(grid))[0, 0]  # [24, 32]
        if mask_char:
            # Mask out ONLY the character's head/hat at the very bottom-center of ROI (ry >= 0.78),
            # leaving open near-shore water (ry 0.50..0.78) completely visible!
            hm[int(HEAT_H * 0.78):, int(HEAT_W * 0.42):int(HEAT_W * 0.58)] = 0.0
        val, flat = hm.flatten().max(0)
        conf = float(val.item())
        iy = int(flat.item()) // HEAT_W
        ix = int(flat.item()) % HEAT_W
        rx = (ix + 0.5) / HEAT_W
        ry = (iy + 0.5) / HEAT_H
        x1, y1, x2, y2 = box
        return conf, x1 + rx * (x2 - x1), y1 + ry * (y2 - y1), rx, ry

    @torch.no_grad()
    def detect_near_from_grid(self, grid, ref_fx, ref_fy, radius=0.26, box=FISH_ROI, mask_char=True):
        """Find strongest detection within full-screen distance `radius` of (ref_fx, ref_fy) for live moving-fish tracking."""
        hm = torch.sigmoid(self(grid))[0, 0]  # [24, 32]
        if mask_char:
            hm[int(HEAT_H * 0.78):, int(HEAT_W * 0.42):int(HEAT_W * 0.58)] = 0.0
        x1, y1, x2, y2 = box
        xs = x1 + (torch.arange(HEAT_W, device=hm.device, dtype=hm.dtype) + 0.5) / HEAT_W * (x2 - x1)
        ys = y1 + (torch.arange(HEAT_H, device=hm.device, dtype=hm.dtype) + 0.5) / HEAT_H * (y2 - y1)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        dist = torch.hypot(xx - ref_fx, yy - ref_fy)
        local = hm.masked_fill(dist > radius, 0.0)
        val, flat = local.flatten().max(0)
        conf = float(val.item())
        iy = int(flat.item()) // HEAT_W
        ix = int(flat.item()) % HEAT_W
        rx = (ix + 0.5) / HEAT_W
        ry = (iy + 0.5) / HEAT_H
        return conf, x1 + rx * (x2 - x1), y1 + ry * (y2 - y1), rx, ry


class PatrolHead(nn.Module):
    """Coastline continuous steering + camera pitch head over DINOv2 grid [B, 384, 12, 16] -> (dx, a_logit, dy)."""

    def __init__(self, dim=384, dropout=0.35, max_dx=150.0, max_dy=150.0, out_dim=3):
        super().__init__()
        self.max_dx = float(max_dx)
        self.max_dy = float(max_dy)
        self.out_dim = int(out_dim)
        self.conv = nn.Sequential(
            nn.Conv2d(dim, 64, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(64), nn.GELU(),  # 6x8
            nn.Conv2d(64, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.GELU(),   # 3x4
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(32 * 3 * 4, 96), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, self.out_dim),
        )

    def forward(self, grid):
        out = self.fc(self.conv(grid))
        dx = torch.tanh(out[:, 0]) * self.max_dx
        pa = out[:, 1]
        dy = torch.tanh(out[:, 2]) * self.max_dy if self.out_dim >= 3 else torch.zeros_like(dx)
        return dx, pa, dy


def load_fish_head(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = FishHead(**ck["arch"]).to(device).eval()
    m.load_state_dict(ck["state"])
    return m, ck


load_aim_head = load_fish_head


def load_patrol_head(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = PatrolHead(**ck["arch"]).to(device).eval()
    m.load_state_dict(ck["state"])
    return m, ck


def _gaussian_heatmap(pts, w=HEAT_W, h=HEAT_H, sigma=1.4):
    hm = np.zeros((h, w), np.float32)
    if not pts:
        return hm
    yy, xx = np.mgrid[0:h, 0:w]
    for rx, ry in pts:
        cx, cy = rx * w - 0.5, ry * h - 0.5
        g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma * sigma))
        hm = np.maximum(hm, g)
    return hm


def _focal_loss(logits, target):
    p = torch.sigmoid(logits).clamp(1e-5, 1.0 - 1e-5)
    pos = (target >= 0.85).float()
    neg_w = (1.0 - target).pow(4.0)
    pos_l = -torch.log(p) * (1.0 - p).pow(2.0) * pos
    neg_l = -torch.log(1.0 - p) * p.pow(2.0) * neg_w * (1.0 - pos)
    return (pos_l.sum() + neg_l.sum()) / pos.sum().clamp(min=1.0)


def train_fish_head(dino, pos_imgs_pts, neg_imgs, out_path, epochs=45, dev="cuda"):
    """Pre-extract DINOv2 grids (orig + hflip + mild scale augs) and train FishHead in seconds."""
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(pos_imgs_pts))
    cut = int(len(pos_imgs_pts) * 0.82)
    tr_pos = [pos_imgs_pts[i] for i in perm[:cut]]
    va_pos = [pos_imgs_pts[i] for i in perm[cut:]]
    ncut = int(len(neg_imgs) * 0.82)
    tr_neg = neg_imgs[:ncut]
    va_neg = neg_imgs[ncut:]

    def augment_and_encode(items, is_pos, repeats=1):
        grids, hms, meta = [], [], []
        batch_imgs, batch_hms = [], []
        for img, pts in items:
            for r in range(repeats):
                im = img.copy(); ps = list(pts)
                if r > 0:
                    if rng.random() < 0.5:
                        im = im[:, ::-1, :].copy()
                        ps = [(1.0 - x, y) for x, y in ps]
                    if r > 1:
                        h, w = im.shape[:2]
                        sc = rng.uniform(0.90, 1.10)
                        tx, ty = rng.uniform(-0.06, 0.06) * w, rng.uniform(-0.06, 0.06) * h
                        M = np.array([[sc, 0, tx + (1 - sc) * w * 0.5], [0, sc, ty + (1 - sc) * h * 0.5]], np.float32)
                        im = cv2.warpAffine(im, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
                        ps = [((x * w * sc + M[0, 2]) / w, (y * h * sc + M[1, 2]) / h) for x, y in ps]
                        ps = [(x, y) for x, y in ps if 0.03 <= x <= 0.97 and 0.03 <= y <= 0.97]
                    im = np.clip(im.astype(np.float32) * rng.uniform(0.88, 1.12), 0, 255).astype(np.uint8)
                batch_imgs.append(im)
                batch_hms.append(_gaussian_heatmap(ps)[None])
                meta.append(ps)
                if len(batch_imgs) == 16:
                    grids.append(dino.patch_grid(np.stack(batch_imgs)).cpu())
                    hms.append(torch.tensor(np.stack(batch_hms)))
                    batch_imgs.clear(); batch_hms.clear()
        if batch_imgs:
            grids.append(dino.patch_grid(np.stack(batch_imgs)).cpu())
            hms.append(torch.tensor(np.stack(batch_hms)))
        return torch.cat(grids, 0), torch.cat(hms, 0), meta

    print(f"Encoding DINOv2-small grids for FishHead ({len(tr_pos)} pos x10 + {len(tr_neg)} neg x3)...")
    tr_pg, tr_ph, _ = augment_and_encode(tr_pos, True, repeats=10)
    tr_ng, tr_nh, _ = augment_and_encode([(im, []) for im in tr_neg], False, repeats=3)
    va_pg, _, va_pts = augment_and_encode(va_pos, True, repeats=1)
    va_ng, _, _ = augment_and_encode([(im, []) for im in va_neg], False, repeats=1)

    tr_g = torch.cat([tr_pg, tr_ng], 0).to(dev)
    tr_h = torch.cat([tr_ph, tr_nh], 0).to(dev)
    va_pg_d = va_pg.to(dev); va_ng_d = va_ng.to(dev)
    print(f"  Encoded: train={len(tr_g)} grids ({len(tr_pg)} pos, {len(tr_ng)} neg), val={len(va_pg)} pos + {len(va_ng)} neg")

    model = FishHead(dim=dino.dim).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_score, best_state, best_info = -1.0, None, None
    for ep in range(epochs):
        model.train()
        perm_t = torch.randperm(len(tr_g), device=dev)
        for s in range(0, len(tr_g), 32):
            idx = perm_t[s:s + 32]
            loss = _focal_loss(model(tr_g[idx]), tr_h[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        if ep % 5 == 0 or ep == epochs - 1:
            model.eval()
            pos_c, pos_e, neg_c = [], [], []
            with torch.no_grad():
                for i in range(len(va_pg_d)):
                    conf, _, _, rx, ry = model.detect_from_grid(va_pg_d[i:i + 1])
                    dmin = min(np.hypot(rx - gx, ry - gy) for gx, gy in va_pts[i])
                    pos_c.append(conf); pos_e.append(dmin)
                for i in range(len(va_ng_d)):
                    conf, _, _, _, _ = model.detect_from_grid(va_ng_d[i:i + 1])
                    neg_c.append(conf)
            pc, pe, nc = np.array(pos_c), np.array(pos_e), np.array(neg_c)
            tp = (pc > 0.45).sum(); fp = (nc > 0.45).sum(); fn = (pc <= 0.45).sum()
            f1 = 2 * tp / (2 * tp + fp + fn + 1e-6)
            loc = ((pc > 0.45) & (pe < 0.14)).mean()
            score = f1 + 0.4 * loc - 0.3 * nc.mean()
            print(f"  ep {ep:2d}: val F1={f1:.3f} loc_hit={loc:.2f} pos_p={pc.mean():.2f} neg_p={nc.mean():.2f} (TP={tp}/{len(pc)}, FP={fp}/{len(nc)})")
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_info = (f1, loc, int(tp), int(fp))

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    torch.save({"arch": dict(dim=dino.dim, hidden=128, dropout=0.3), "state": best_state, "roi": list(FISH_ROI)}, out_path)
    print(f"→ {out_path} (best F1={best_info[0]:.3f}, loc_hit={best_info[1]:.2f}, TP={best_info[2]}, FP={best_info[3]})")


def train_patrol_head(dino, seg_specs, out_path, epochs=45, dev="cuda", inland_imgs=(), dock_left_imgs=(), ocean_left_imgs=(),
                      init_state=None, lr=1e-3):
    """Train balanced DINOv2 PatrolHead: tight DAVE-2 coastline centering (dx), vertical camera pitch
    regulation (dy: mouse UP <0 brings high/steep horizon down to normal, mouse DOWN >0 brings low horizon up),
    strong inland->RIGHT (+135), dock-wall->LEFT (-125 + A), and facing-ocean->LEFT (-130)."""
    import json
    tr_raw, va_raw = [], []
    # repeated specs = sample weight; load/encode each segment once (duplicating used ~6-10x the RAM)
    from collections import Counter
    spec_w = Counter(tuple(sp) for sp in seg_specs)
    for spec, w_spec in spec_w.items():
        # (dir, flip[, debias]); debias=False for short corrective demos whose whole point is one sustained turn
        d, fl = spec[0], spec[1]
        debias = spec[2] if len(spec) > 2 else True
        frames = np.load(os.path.join(d, "frames.npy"), mmap_mode="r")
        act = np.load(os.path.join(d, "actions.npz"))
        voc = json.load(open(os.path.join(d, "vocab.json"), encoding="utf-8"))
        keys = voc["keys"]
        bh0 = act["buttons_held"][:, 0] > 0
        rp0 = act["rapid_click"] > 0 if "rapid_click" in act.files else np.zeros(len(bh0), bool)
        near_fish = np.zeros(len(bh0), bool)
        for idx in np.where(bh0 | rp0)[0]:
            near_fish[max(0, idx - 7):min(len(bh0), idx + 8)] = True
        kh = act["keys_held"]
        w_col = keys.index("W") if "W" in keys else None
        a_col = (keys.index("D") if fl else keys.index("A")) if (("D" if fl else "A") in keys) else None
        walk = (kh[:, w_col] > 0) if w_col is not None else np.zeros(len(bh0), bool)
        keep = act["focused"] & walk & (~near_fish)
        m_dx = np.convolve(act["mouse"][:, 0].astype(np.float32) * (-1.0 if fl else 1.0), [0.25, 0.5, 0.25], mode="same")
        m_dy = np.convolve(act["mouse"][:, 1].astype(np.float32), [0.25, 0.5, 0.25], mode="same")
        if debias == "ahead":
            # corrective demo (e.g. facing open sea -> turn left): label each frame with the turn the human makes over
            # the NEXT 1.6 s, so the lead-in frames (W held, not yet turning) teach "turn" instead of "walk straight"
            raw = act["mouse"][:, 0].astype(np.float32) * (-1.0 if fl else 1.0)
            cs = np.concatenate([[0.0], np.cumsum(raw)])
            L = 8
            m_dx = np.array([(cs[min(len(raw), i + L)] - cs[i]) / max(1, min(len(raw), i + L) - i) for i in range(len(raw))], np.float32)
            rawy = act["mouse"][:, 1].astype(np.float32)   # same for camera pitch (look-ahead to the angle the human sets)
            csy = np.concatenate([[0.0], np.cumsum(rawy)])
            m_dy = np.array([(csy[min(len(rawy), i + L)] - csy[i]) / max(1, min(len(rawy), i + L) - i) for i in range(len(rawy))], np.float32)
        elif keep.any() and debias:
            m_dx = m_dx - float(np.median(m_dx[keep])) * 0.85
        a_arr = kh[:, a_col].astype(np.float32) if a_col is not None else np.zeros(len(bh0), np.float32)
        cut = int(len(bh0) * 0.85)
        for idx in np.where(keep)[0]:
            im = frames[idx][:, ::-1, :].copy() if fl else frames[idx].copy()
            im_s = cv2.resize(im, (PATROL_W, PATROL_H), interpolation=cv2.INTER_AREA)
            rec = (im_s, float(np.clip(m_dx[idx], -110.0, 110.0)), float(a_arr[idx]), float(np.clip(m_dy[idx], -110.0, 110.0)), w_spec)
            (tr_raw if idx < cut else va_raw).append(rec)

    def shift_no_zoom(img, sx, sy=0.0):
        """Scale-preserving 2D shift:
        sx > 0 => beach pushed right => turn RIGHT (+dx); sx < 0 => turn LEFT (-dx).
        sy < 0 => image/horizon shifted UP (camera too high/steep) => mouse UP (-dy)!
        sy > 0 => image/horizon shifted DOWN (camera too low/flat) => mouse DOWN (+dy)!"""
        h, w = img.shape[:2]
        px = int(round(sx * w * 0.22))
        py = int(round(sy * h * 0.20))
        M = np.array([[1.0, 0.0, float(px)], [0.0, 1.0, float(py)]], np.float32)
        sub = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        # Keep horizon band (y=0.09..0.88) visible so vertical pitch head sees sky/horizon cleanly!
        sub[:int(h * 0.09)] = 0; sub[int(h * 0.88):] = 0
        return sub

    def build_set(raw_list, is_train=True):
        grids, dxs, ays, dys, ws = [], [], [], [], []
        b_im = []
        # 5 horizontal shifts + 2 pure vertical pitch shifts (-1.0 camera too high/steep, +1.0 camera too low/flat)
        shift_pairs = (
            [(-1.0, 0.0), (-0.5, 0.0), (0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)]
            if is_train else
            [(-1.0, 0.0), (0.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)]
        )
        for im, dx0, a0, dy0, w0 in raw_list:
            for sx, sy in shift_pairs:
                ws.append(w0)
                sub = shift_no_zoom(im, sx, sy)
                b_im.append(sub)
                dxs.append(float(np.clip(dx0 + sx * 115.0, -145.0, 145.0)))
                ays.append(a0 if sx <= 0 else 0.0)
                # sy < 0 (horizon too high / camera pulled up) -> dy = -135 (mouse UP!)
                # sy > 0 (horizon too low / too much sky)     -> dy = +135 (mouse DOWN!)
                dy_t = float(np.clip(sy * 135.0, -145.0, 145.0)) if sy != 0.0 else float(np.clip(dy0, -120.0, 120.0))
                dys.append(dy_t)
                if len(b_im) == 32:
                    grids.append(dino.patch_grid(np.stack(b_im)).cpu()); b_im.clear()
        if is_train:
            for in_im in inland_imgs:
                im_s = cv2.resize(in_im, (PATROL_W, PATROL_H), interpolation=cv2.INTER_AREA)
                for sx in (-0.3, 0.0, 0.3):
                    for _ in range(8):
                        b_im.append(shift_no_zoom(im_s, sx, 0.0))
                        dxs.append(135.0); ays.append(0.0); dys.append(0.0); ws.append(1)
                        if len(b_im) == 32:
                            grids.append(dino.patch_grid(np.stack(b_im)).cpu()); b_im.clear()
            for dk_im in dock_left_imgs:
                im_s = cv2.resize(dk_im, (PATROL_W, PATROL_H), interpolation=cv2.INTER_AREA)
                for sx in (-0.2, 0.0, 0.2):
                    for _ in range(5):
                        b_im.append(shift_no_zoom(im_s, sx, 0.0))
                        dxs.append(-125.0); ays.append(1.0); dys.append(0.0); ws.append(1)
                        if len(b_im) == 32:
                            grids.append(dino.patch_grid(np.stack(b_im)).cpu()); b_im.clear()
            for oc_im in ocean_left_imgs:
                im_s = cv2.resize(oc_im, (PATROL_W, PATROL_H), interpolation=cv2.INTER_AREA)
                for sx in (-0.3, 0.0, 0.3):
                    for _ in range(7):
                        b_im.append(shift_no_zoom(im_s, sx, 0.0))
                        dxs.append(-130.0); ays.append(0.0); dys.append(0.0); ws.append(1)
                        if len(b_im) == 32:
                            grids.append(dino.patch_grid(np.stack(b_im)).cpu()); b_im.clear()
        if b_im:
            grids.append(dino.patch_grid(np.stack(b_im)).cpu())
        return (
            torch.cat(grids, 0),
            torch.tensor(dxs, dtype=torch.float32),
            torch.tensor(ays, dtype=torch.float32),
            torch.tensor(dys, dtype=torch.float32),
            torch.tensor(ws, dtype=torch.long),
        )

    print(f"Encoding 2D-shifted DINOv2 views for PatrolHead ({len(tr_raw)}x7 + {len(inland_imgs)} inland + {len(dock_left_imgs)} dock + {len(ocean_left_imgs)} ocean)...")
    tr_g, tr_dx, tr_a, tr_dy, tr_w = build_set(tr_raw, is_train=True)
    va_g, va_dx, va_a, va_dy, va_w = build_set(va_raw, is_train=False)
    tr_g, tr_dx, tr_a, tr_dy = tr_g.to(dev), tr_dx.to(dev), tr_a.to(dev), tr_dy.to(dev)
    tr_rep = torch.repeat_interleave(torch.arange(len(tr_g)), tr_w).to(dev)   # weighted sampling = old duplication
    va_rep = torch.repeat_interleave(torch.arange(len(va_g)), va_w)
    va_g, va_dx, va_a, va_dy = va_g[va_rep].to(dev), va_dx[va_rep].to(dev), va_a[va_rep].to(dev), va_dy[va_rep].to(dev)

    model = PatrolHead(dim=dino.dim, dropout=0.35, max_dx=150.0, max_dy=150.0, out_dim=3).to(dev)
    if init_state is not None:   # fine-tune an existing head on new coastline footage (keeps what it already knows)
        model.load_state_dict(init_state)
        model.eval()
        with torch.no_grad():
            pdx, pa, pdy = model(va_g)
            vl0 = float(F.smooth_l1_loss(pdx / 70.0, va_dx / 70.0) + 0.8 * F.smooth_l1_loss(pdy / 70.0, va_dy / 70.0))
            cx0 = float(np.corrcoef(pdx.cpu().numpy(), va_dx.cpu().numpy())[0, 1])
            cy0 = float(np.corrcoef(pdy.cpu().numpy(), va_dy.cpu().numpy())[0, 1])
        print(f"  微调前（原模型）: val_huber={vl0:.3f} corr_x={cx0:.3f} corr_y={cy0:.3f}")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_l, best_state, best_cx, best_cy = 1e9, None, 0.0, 0.0
    for ep in range(epochs):
        model.train()
        perm = tr_rep[torch.randperm(len(tr_rep), device=dev)]
        for s in range(0, len(perm), 64):
            idx = perm[s:s + 64]
            pdx, pa, pdy = model(tr_g[idx])
            loss = (
                F.smooth_l1_loss(pdx / 70.0, tr_dx[idx] / 70.0)
                + 0.3 * F.binary_cross_entropy_with_logits(pa, tr_a[idx])
                + 0.8 * F.smooth_l1_loss(pdy / 70.0, tr_dy[idx] / 70.0)
            )
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            pdx, pa, pdy = model(va_g)
            vl = float(F.smooth_l1_loss(pdx / 70.0, va_dx / 70.0) + 0.8 * F.smooth_l1_loss(pdy / 70.0, va_dy / 70.0))
            cx = float(np.corrcoef(pdx.cpu().numpy(), va_dx.cpu().numpy())[0, 1])
            cy = float(np.corrcoef(pdy.cpu().numpy(), va_dy.cpu().numpy())[0, 1])
        if vl < best_l:
            best_l, best_cx, best_cy = vl, cx, cy
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"  ep {ep:2d}: val_huber={vl:.3f} corr_x={cx:.3f} corr_y={cy:.3f} dx_m={pdx.mean().item():+.1f} dy_m={pdy.mean().item():+.1f}")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    torch.save({"arch": dict(dim=dino.dim, dropout=0.35, max_dx=150.0, max_dy=150.0, out_dim=3), "state": best_state}, out_path)
    print(f"→ {out_path} (best val_huber={best_l:.3f}, corr_x={best_cx:.3f}, corr_y={best_cy:.3f})")
