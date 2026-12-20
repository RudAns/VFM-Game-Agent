"""Per-step DINOv2 fish-finder heatmaps for a processed segment (extra policy input).

    python -m agent.extract_fish <processed_5hz_256 dirs...>

For every step, decodes that step's frame from video.mp4 at native resolution (same frame
index mapping as dataset.build), runs exactly the live pipeline auto_fish uses to look for
fish (wide ROI -> 448x336 -> DINOv2-small patch grid -> FishHead), and writes:
    fish_heat.npy       float16 [N, 24, 32]  sigmoid heatmap (character's head masked, as live)
    fish_heat_flip.npy  same, computed on the horizontally mirrored frame (for --mirror)
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from .vision_nav import FISH_H, FISH_W, HEAT_H, HEAT_W, DinoBackbone, extract_fish_roi, load_fish_head

FISH_SCAN_ROI = (0.04, 0.12, 0.98, 0.72)   # auto_fish's wide patrol scan ROI
DEFAULT_HEAD = os.path.join("models", "fish_head_dino.pt")


def heat_file(flip=False):
    return "fish_heat_flip.npy" if flip else "fish_heat.npy"


class FishFinder:
    """DINOv2-small + FishHead -> masked heatmap [24, 32] per full RGB frame (live and offline)."""

    def __init__(self, head_path=DEFAULT_HEAD, roi=FISH_SCAN_ROI, cache_dir="models", device=None):
        self.dino = DinoBackbone(cache_dir=cache_dir, device=device)
        self.head, _ = load_fish_head(head_path, self.dino.device)
        self.roi = tuple(roi)
        self.head_path = head_path

    @torch.no_grad()
    def __call__(self, frames_rgb):
        """frames_rgb: list/array of uint8 [H, W, 3] full frames -> float32 [B, 24, 32]."""
        return self.from_rois([extract_fish_roi(f, self.roi, (FISH_W, FISH_H)) for f in frames_rgb])

    @torch.no_grad()
    def from_rois(self, rois):
        """already-cropped ROIs (448x336) -> float32 [B, 24, 32]"""
        rois = np.stack(rois)
        hm = torch.sigmoid(self.head(self.dino.patch_grid(rois)))[:, 0]
        hm[:, int(HEAT_H * 0.78):, int(HEAT_W * 0.42):int(HEAT_W * 0.58)] = 0.0   # same mask as detect_from_grid
        return hm.float().cpu().numpy()


def main():
    from functools import partial
    from dataset.decode import decode_frames, roi_resize_pair
    ap = argparse.ArgumentParser(description="逐步提取 DINOv2 找鱼热力图（正版 + 镜像版）")
    ap.add_argument("processed", nargs="+")
    ap.add_argument("--fish-head", default=DEFAULT_HEAD)
    ap.add_argument("--cache-dir", default="models")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0, help="并行解码进程数，0 = 自动")
    a = ap.parse_args()
    ff = FishFinder(a.fish_head, cache_dir=a.cache_dir)
    print(f"DINOv2 找鱼头已加载（{ff.dino.device}），ROI {ff.roi}")
    for d in a.processed:
        if os.path.exists(os.path.join(d, heat_file(False))) and os.path.exists(os.path.join(d, heat_file(True))):
            print(f"跳过（已存在）{d}")
            continue
        t0 = time.time()
        voc = json.load(open(os.path.join(d, "vocab.json"), encoding="utf-8"))
        wanted = np.load(os.path.join(d, "actions.npz"))["frame_idx"]
        order = np.unique(wanted)
        pos = {f: i for i, f in enumerate(order)}
        heat = np.zeros((len(order), HEAT_H, HEAT_W), np.float16)
        heat_f = np.zeros_like(heat)
        pend, pend_idx, nxt = [], [], 0

        def flush():
            h = ff.from_rois([p[0] for p in pend])
            hf = ff.from_rois([p[1] for p in pend])
            for k, j in enumerate(pend_idx):
                heat[j] = h[k]; heat_f[j] = hf[k]
            pend.clear(); pend_idx.clear()

        pair = partial(roi_resize_pair, roi=ff.roi, size=(FISH_W, FISH_H))
        for i, rois in decode_frames(os.path.join(voc["segment"], "video.mp4"), order, pair, workers=a.workers):
            pend.append(rois); pend_idx.append(pos[i]); nxt += 1
            if len(pend) == a.batch:
                flush()
        if pend:
            flush()
        if nxt < len(order):
            raise RuntimeError(f"{d}: 视频只解出 {nxt}/{len(order)} 个需要的帧")
        remap = [pos[f] for f in wanted]
        np.save(os.path.join(d, heat_file(False)), heat[remap])
        np.save(os.path.join(d, heat_file(True)), heat_f[remap])
        conf = heat[remap].reshape(len(remap), -1).max(1).astype(np.float32)
        dt = time.time() - t0
        print(f"{d}: {len(remap)} 步，{dt:.0f} s；最大置信度 >0.45 的步 {(conf > 0.45).mean():.0%}，均值 {conf.mean():.2f}")


if __name__ == "__main__":
    main()
