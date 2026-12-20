"""GPU-side frame preprocessing for agent.auto_fish (``--gpu-prep``).

The captured frame is uploaded to the GPU once per step; every resize / crop / colour cue the models
need is then computed there, and the V-JEPA clip buffers stay on the GPU. The CPU path did ~6 cv2
resizes of the 2560x1600 frame, the colour top-hat, and re-uploaded the 16-frame clips every reel step.

Results match the CPU path:
* ``area_resize`` reproduces cv2.INTER_AREA bit for bit (same float32 taps taken from cv2 itself, same
  summation order, same rounding).
* ``color_grid_t`` is the same integer top-hat + max-pool as ``train_line.color_grid`` (exact).
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F

_TAPS = {}


def _axis_taps(n_in, n_out, device):
    """cv2.INTER_AREA tap table for one axis: (index [K, n_out], weight [K, n_out]) in cv2's own order.
    The float32 weights are read back from cv2 itself (resize of an identity matrix); padding taps have
    weight 0 (adding an exact 0.0 leaves a float32 sum unchanged)."""
    key = (n_in, n_out, str(device))
    if key not in _TAPS:
        eye = np.eye(n_in, dtype=np.float32)
        w = cv2.resize(eye, (n_out, n_in), interpolation=cv2.INTER_AREA)   # [n_in, n_out]
        cols = [np.nonzero(w[:, j])[0] for j in range(n_out)]
        K = max(len(c) for c in cols)
        idx = np.zeros((K, n_out), np.int64); wt = np.zeros((K, n_out), np.float32)
        for j, c in enumerate(cols):
            idx[:len(c), j] = c; wt[:len(c), j] = w[c, j]
        _TAPS[key] = (torch.from_numpy(idx).to(device), torch.from_numpy(wt).to(device))
    return _TAPS[key]


def crop_box(img, box):
    """img: [H, W, 3] tensor; box: normalized (x1, y1, x2, y2), same integer rounding as the cv2 helpers."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    return img[int(h * y1):int(h * y2), int(w * x1):int(w * x2)]


def area_resize(img, size):
    """img: uint8 [H, W, 3] CUDA tensor -> uint8 [h, w, 3] (size = (w, h), cv2 order).
    Bit-exact twin of cv2.resize(..., INTER_AREA) for uint8 downscales: same float32 taps, same summation
    order (each source row across x first, then those row sums down y), same round-half-even."""
    ow, oh = size
    h, w = img.shape[:2]
    if (h, w) == (oh, ow):
        return img.contiguous()
    xi, xw = _axis_taps(w, ow, img.device)
    yi, yw = _axis_taps(h, oh, img.device)
    x = img.float()                                    # [h, w, 3]
    buf = x[:, xi[0]] * xw[0][None, :, None]           # [h, ow, 3]
    for k in range(1, len(xi)):
        buf = buf + x[:, xi[k]] * xw[k][None, :, None]
    out = buf[yi[0]] * yw[0][:, None, None]            # [oh, ow, 3]
    for k in range(1, len(yi)):
        out = out + buf[yi[k]] * yw[k][:, None, None]
    return out.round_().clamp_(0, 255).to(torch.uint8)


def color_grid_t(roi, patch=14):
    """GPU twin of agent.train_line.color_grid: uint8 [H, W, 3] tensor -> float16 [2, H/14, W/14] in 0..1."""
    im = roi.to(torch.int16)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    chans = torch.stack([r - torch.maximum(g, b), torch.minimum(r, g) - b]).clamp_(0, 255).float()[None]  # [1,2,H,W]
    # 5x5 opening = dilate(erode(x)); cv2 ignores out-of-image pixels for both (border = +/-inf here)
    ero = -F.max_pool2d(-chans, 5, 1, 2)
    opn = F.max_pool2d(ero, 5, 1, 2)
    th = chans - opn
    H, W = roi.shape[0] // patch * patch, roi.shape[1] // patch * patch
    out = F.max_pool2d(th[..., :H, :W], patch)[0]
    return (out / 255.0).half()


def to_gpu(frame, device):
    """numpy uint8 [H, W, 3] -> CUDA tensor (one host->device copy per step)."""
    return torch.from_numpy(np.ascontiguousarray(frame)).to(device, non_blocking=False)
