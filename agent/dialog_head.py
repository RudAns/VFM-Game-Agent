"""Dialog / cutscene-text detector on the patrol DINOv2 grid (224x168 full frame, top 9% / bottom 12% blanked).
The game's cream dialog box (new-species cutscene, NPC text) blocks all movement until clicked.
Trained from ONE screenshot of the box composited onto ordinary gameplay frames (+ plain frames as negatives);
real dialog frames from a human recording are kept as the exam."""
import os, glob, sys, json
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F


class DialogHead(nn.Module):
    def __init__(self, dim=384, hidden=64):
        super().__init__()
        self.proj = nn.Conv2d(dim, hidden, 1)
        self.out = nn.Linear(hidden * 2, 1)

    def forward(self, g):                      # g: (B, dim, h, w)
        z = F.gelu(self.proj(g.float()))
        z = torch.cat([z.amax((2, 3)), z.mean((2, 3))], 1)
        return self.out(z)[:, 0]


def load_dialog_head(path, dev="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = DialogHead(**ck["arch"]); m.load_state_dict(ck["state"]); return m.to(dev).eval()


def box_sprite(path="data/dialog/newfish_screenshot.png"):
    im = cv2.imread(path)[:, :, ::-1]
    H, W = im.shape[:2]
    x0, x1, y0, y1 = int(W * 0.255), int(W * 0.748), int(H * 0.735), H
    crop = im[y0:y1, x0:x1].copy()
    c = crop.astype(np.int16)
    cream = (np.abs(c[..., 0] - 233) < 20) & (np.abs(c[..., 1] - 228) < 20) & (np.abs(c[..., 2] - 207) < 24)
    m = cv2.morphologyEx(cream.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(m); cv2.drawContours(mask, [max(cnts, key=cv2.contourArea)], -1, 1, -1)
    return crop, mask.astype(np.float32), (x0 / W, x1 / W, y0 / H)


def to_patrol(im, PW=224, PH=168):
    s = cv2.resize(im, (PW, PH), interpolation=cv2.INTER_AREA)
    s[:int(PH * 0.09)] = 0; s[int(PH * 0.88):] = 0
    return s


def composite(bg, crop, mask, geo, rng):
    """bg: full-aspect RGB frame (any size). Paste the box at a jittered place/size like the game draws it."""
    H, W = bg.shape[:2]
    x0, x1, y0 = geo
    sc = rng.uniform(0.85, 1.15)
    bw = int((x1 - x0) * W * sc); bh = int(bw * crop.shape[0] / crop.shape[1])
    cx = (x0 + x1) / 2 + rng.uniform(-0.06, 0.06)
    top = rng.uniform(0.70, 0.78)
    X0 = int(cx * W - bw / 2); Y0 = int(top * H)
    spr = cv2.resize(crop, (bw, bh)).astype(np.float32) * rng.uniform(0.85, 1.1)
    mk = cv2.resize(mask, (bw, bh))[..., None]
    out = bg.astype(np.float32).copy()
    xa, ya = max(0, X0), max(0, Y0); xb, yb = min(W, X0 + bw), min(H, Y0 + bh)
    if xb <= xa or yb <= ya: return bg
    s = spr[ya - Y0:yb - Y0, xa - X0:xb - X0]; k = mk[ya - Y0:yb - Y0, xa - X0:xb - X0]
    out[ya:yb, xa:xb] = out[ya:yb, xa:xb] * (1 - k) + s * k
    return np.clip(out, 0, 255).astype(np.uint8)
