"""Small policy network on top of frozen V-JEPA 2 features, plus the action format."""
import numpy as np
import torch
import torch.nn as nn

# mouse dx / dy per 200 ms step, binned on a roughly log scale (raw mouse counts)
MOUSE_EDGES = np.array([-400, -150, -60, -20, -5, 5, 20, 60, 150, 400], np.float32)
N_BINS = len(MOUSE_EDGES) + 1


def mouse_bin(v):
    return np.searchsorted(MOUSE_EDGES, v, side="right")


class CropCNN(nn.Module):
    """Lightweight trainable RGB CNN over the latest 2 high-res 256x256 fovea crop frames (6 ch).
    Uses AdaptiveMaxPool so tiny low-contrast fish shadows and 2px red/yellow fishing lines
    are never diluted by spatial averaging over surrounding ocean waves."""

    def __init__(self, in_ch=6, out_dim=256, dropout=0.4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 24, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(24), nn.GELU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48), nn.GELU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.GELU(),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96), nn.GELU(),
        )
        self.spatial_proj = nn.Sequential(nn.Conv2d(96, 32, kernel_size=1, bias=False), nn.BatchNorm2d(32), nn.GELU())
        self.pool4 = nn.AdaptiveMaxPool2d(4)   # 32 * 16 = 512 (preserves where fish / bobber / aim circle is)
        self.gmax = nn.AdaptiveMaxPool2d(1)    # 96 (translation-invariant fish / red-line detector)
        self.gavg = nn.AdaptiveAvgPool2d(1)    # 96 (global water/lighting tone)
        self.head = nn.Sequential(
            nn.LayerNorm(512 + 96 + 96),
            nn.Dropout(dropout),
            nn.Linear(512 + 96 + 96, out_dim),
            nn.GELU(),
        )

    def forward(self, x):  # x: float [B, 6, 256, 256] in [0, 1]
        h = self.conv(x)
        p4 = self.pool4(self.spatial_proj(h)).flatten(1)
        gm = self.gmax(h).flatten(1)
        ga = self.gavg(h).flatten(1)
        return self.head(torch.cat([p4, gm, ga], dim=1))


class FishEnc(nn.Module):
    """Tiny encoder for the DINOv2 fish-finder heatmap [B, 24, 32]: coarse max-pooled map (where),
    peak confidence (is there a fish) and heat-weighted centroid (which way to turn)."""

    def __init__(self, out_dim=64):
        super().__init__()
        self.pool = nn.AdaptiveMaxPool2d((6, 8))
        self.fc = nn.Sequential(nn.Linear(48 + 3, out_dim), nn.GELU())
        self.out_dim = out_dim

    def forward(self, heat):
        heat = heat.float()
        B, H, W = heat.shape
        pooled = self.pool(heat[:, None]).flatten(1)
        conf = heat.flatten(1).max(1).values[:, None]
        w = heat.flatten(1).pow(2)
        w = w / w.sum(1, keepdim=True).clamp(min=1e-6)
        ys = (torch.arange(H, device=heat.device, dtype=heat.dtype) + 0.5) / H
        xs = (torch.arange(W, device=heat.device, dtype=heat.dtype) + 0.5) / W
        cy = (w.view(B, H, W).sum(2) * ys).sum(1, keepdim=True)
        cx = (w.view(B, H, W).sum(1) * xs).sum(1, keepdim=True)
        return self.fc(torch.cat([pooled, conf, cx - 0.5, cy - 0.5], 1))


class Policy(nn.Module):
    def __init__(self, tokens, dim, n_keys, n_buttons=5, hidden=512, dropout=0.3, rapid=False, tok_dim=16, use_crop_cnn=False, recurrent=False, use_fish=False):
        super().__init__()
        self.use_crop_cnn = use_crop_cnn
        self.use_fish = use_fish
        self.fish = FishEnc(64) if use_fish else None
        fdim = 64 if use_fish else 0
        self.recurrent = recurrent
        self.gru = nn.GRUCell(hidden, hidden) if recurrent else None   # short-term memory across 200 ms steps
        self.inp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, tok_dim))   # per token
        if use_crop_cnn:
            self.cnn = CropCNN(in_ch=6, out_dim=256, dropout=dropout)
            self.v_enc = nn.Sequential(nn.Dropout(dropout), nn.Linear(tokens * tok_dim, hidden), nn.GELU())
            self.body = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden + 256 + fdim, hidden), nn.GELU())
        else:
            self.cnn = None
            self.v_enc = None
            self.body = nn.Sequential(nn.Dropout(dropout), nn.Linear(tokens * tok_dim + fdim, hidden), nn.GELU(),
                                      nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU())
        self.keys = nn.Linear(hidden, n_keys)
        self.buttons = nn.Linear(hidden, n_buttons)
        self.mx = nn.Linear(hidden, N_BINS)
        self.my = nn.Linear(hidden, N_BINS)
        self.rapid = nn.Linear(hidden, 1) if rapid else None   # "tap the left button fast now"

    def forward(self, feats, crop_rgb=None, h_prev=None, fish=None):  # feats: [B, tokens, dim], crop_rgb: [B, 6, 256, 256], fish: [B, 24, 32]
        h = self.inp(feats.float()).flatten(1)
        extra = []
        if self.use_fish:
            if fish is None:
                raise ValueError("use_fish=True requires the fish heatmap input")
            extra = [self.fish(fish)]
        if self.use_crop_cnn:
            if crop_rgb is None:
                raise ValueError("use_crop_cnn=True requires crop_rgb input")
            hv = self.v_enc(h)
            hc = self.cnn(crop_rgb.float())
            h = self.body(torch.cat([hv, hc] + extra, dim=1))
        else:
            h = self.body(torch.cat([h] + extra, dim=1))
        if self.gru is not None:
            h = self.gru(h, h_prev if h_prev is not None else torch.zeros_like(h))
        out = {"keys": self.keys(h), "buttons": self.buttons(h), "mx": self.mx(h), "my": self.my(h)}
        if self.rapid is not None:
            out["rapid"] = self.rapid(h)
        if self.gru is not None:
            out["h"] = h
        return out


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    arch = dict(ck["arch"])
    arch.setdefault("tok_dim", 64)        # checkpoints before tok_dim existed used 64
    p = Policy(**arch).to(device).eval()
    p.load_state_dict(ck["state"])
    return p, ck
