"""Photometric augmentation for the high-res heads (weather / time-of-day invariance).

The game's look changes a lot -- day, pink dusk, purple night, blue snowy night with falling
sparkles -- while what we look for (a fish silhouette, a red line, a yellow note) keeps its shape.
Training only on the lighting we happened to record makes a head learn the lighting too. This
re-lights every training image at random so only shape cues stay reliable.

    x = photometric(x, gen)   # x: float [B, 3, H, W] in 0..1 on the GPU, before DINOv2 normalisation

Ops (each sample independently): exposure, contrast, gamma, per-channel colour tint (incl. the
blue/purple night casts), saturation, hue rotation, haze/fog toward a random sky colour, falling
"snow" sparkles, sensor noise, slight blur. Geometry is untouched, so labels stay valid.
"""
import math

import torch
import torch.nn.functional as F


def _u(gen, n, lo, hi, dev):
    return torch.rand(n, generator=gen, device=dev) * (hi - lo) + lo


def photometric(x, gen=None, p=0.85):
    B, _, H, W = x.shape
    dev = x.device
    on = (torch.rand(B, generator=gen, device=dev) < p).view(B, 1, 1, 1).float()
    y = x
    # exposure / contrast / gamma
    y = y * _u(gen, B, 0.35, 1.3, dev).view(B, 1, 1, 1)
    m = y.mean((1, 2, 3), keepdim=True)
    y = (y - m) * _u(gen, B, 0.5, 1.3, dev).view(B, 1, 1, 1) + m
    y = y.clamp(0, 1) ** _u(gen, B, 0.6, 1.8, dev).view(B, 1, 1, 1)
    # colour tint (per channel gain), e.g. night blue (0.6, 0.75, 1.15) or dusk pink (1.15, 0.85, 0.9)
    y = y * _u(gen, B * 3, 0.65, 1.3, dev).view(B, 3, 1, 1)
    # saturation
    g = y.mean(1, keepdim=True)
    y = (y - g) * _u(gen, B, 0.4, 1.4, dev).view(B, 1, 1, 1) + g
    # hue rotation around the grey axis (+-35 deg)
    th = _u(gen, B, -35, 35, dev) * math.pi / 180
    c, s = torch.cos(th), torch.sin(th)
    k = 1 / 3.0; r = math.sqrt(1 / 3.0)
    rot = torch.stack([
        torch.stack([c + (1 - c) * k, (1 - c) * k - r * s, (1 - c) * k + r * s], 1),
        torch.stack([(1 - c) * k + r * s, c + (1 - c) * k, (1 - c) * k - r * s], 1),
        torch.stack([(1 - c) * k - r * s, (1 - c) * k + r * s, c + (1 - c) * k], 1)], 1)   # [B, 3, 3]
    y = torch.einsum("bij,bjhw->bihw", rot, y)
    # haze / fog toward a random (mostly bluish / grey / pink) colour
    a = _u(gen, B, 0.0, 0.35, dev).view(B, 1, 1, 1) * (torch.rand(B, 1, 1, 1, generator=gen, device=dev) < 0.5)
    fog = torch.stack([_u(gen, B, 0.3, 0.8, dev), _u(gen, B, 0.35, 0.8, dev), _u(gen, B, 0.45, 0.95, dev)], 1).view(B, 3, 1, 1)
    y = y * (1 - a) + fog * a
    # falling snow / glow sparkles: small bright soft dots
    snow = torch.rand(B, generator=gen, device=dev) < 0.4
    if snow.any():
        dots = (torch.rand(B, 1, H // 4, W // 4, generator=gen, device=dev) > 0.998).float()
        dots = F.interpolate(dots, size=(H, W), mode="bilinear", align_corners=False)
        dots = F.max_pool2d(dots, 5, 1, 2) * snow.view(B, 1, 1, 1).float() * _u(gen, B, 0.4, 0.9, dev).view(B, 1, 1, 1)
        y = y + dots * (1 - y)
    # sensor noise + occasional blur
    y = y + torch.randn(y.shape, generator=gen, device=dev) * _u(gen, B, 0.0, 0.035, dev).view(B, 1, 1, 1)
    blur = (torch.rand(B, generator=gen, device=dev) < 0.25).view(B, 1, 1, 1).float()
    k3 = torch.tensor([1.0, 2.0, 1.0], device=dev); k3 = (k3[:, None] * k3[None, :]) / 16
    yb = F.conv2d(F.pad(y, (1, 1, 1, 1), mode="replicate"), k3.view(1, 1, 3, 3).repeat(3, 1, 1, 1), groups=3)
    y = y * (1 - blur) + yb * blur
    return (y.clamp(0, 1) * on + x * (1 - on))
