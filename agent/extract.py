"""Extract V-JEPA 2 features for a processed segment.

    python -m agent.extract data/recordings/test/<seg>/processed_5hz_256

Writes features_g<grid>.npy (float16 [N, 1 + grid*grid, 1024]) next to frames.npy
(--grid 4 writes the old name features.npy). The first run downloads
the ViT-L weights (~1.3 GB) from Hugging Face into models/.
"""
import argparse
import os
import time

import numpy as np

from .encoder import CLIP, GRID, HF_REPO, Encoder, clip_indices


def feature_file(grid, dual=False, flip=False):
    suf = "_flip" if flip else ""
    if dual:
        return f"features_dual_g{grid}{suf}.npy"
    if grid == 4 and not flip:
        return "features.npy"
    return f"features_g{grid}{suf}.npy"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("processed", nargs="+")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--cache-dir", default="models")
    ap.add_argument("--repo", default=HF_REPO)
    ap.add_argument("--grid", type=int, default=GRID, help="空间网格边长，单流 = 1+grid^2，双流 = 2*(2+grid^2)")
    ap.add_argument("--dual", action="store_true", help="提取全局 + 局部高清裁图双流特征（含最新时间片）")
    ap.add_argument("--flip", action="store_true", help="提取水平镜像后的特征（用于左右对称数据增强）")
    a = ap.parse_args()
    temporal = "last" if a.dual else "mean"
    enc = Encoder(repo=a.repo, cache_dir=a.cache_dir, grid=a.grid, temporal=temporal)
    mode = f"{'双流/last' if a.dual else '单流/mean'}{'+镜像' if a.flip else ''}"
    print(f"V-JEPA 2 已加载到 {enc.device}（{enc.dtype}，模式={mode}）")
    for d in a.processed:
        frames = np.load(os.path.join(d, "frames.npy"), mmap_mode="r")
        crops = np.load(os.path.join(d, "crops.npy"), mmap_mode="r") if a.dual else None
        n = len(frames)
        feats = None
        t0 = time.time()
        for s in range(0, n, a.batch):
            idx = range(s, min(n, s + a.batch))
            clips = np.stack([frames[clip_indices(i)] for i in idx])
            if a.flip:
                clips = np.ascontiguousarray(clips[:, :, :, ::-1, :])
            if a.dual:
                cclips = np.stack([crops[clip_indices(i)] for i in idx])
                if a.flip:
                    cclips = np.ascontiguousarray(cclips[:, :, :, ::-1, :])
                f = enc.encode_dual(clips, cclips)
            else:
                f = enc(clips)
            if feats is None:
                feats = np.zeros((n,) + f.shape[1:], np.float16)
            feats[s:s + len(idx)] = f
            if s // a.batch % 20 == 0:
                print(f"  {d}: {s + len(idx)}/{n}")
        out_name = feature_file(a.grid, dual=a.dual, flip=a.flip)
        np.save(os.path.join(d, out_name), feats)
        dt = time.time() - t0
        print(f"{d} -> {out_name}: {feats.shape}，{dt:.0f} s，每个片段 {dt / n * 1000:.0f} ms（{CLIP} 帧）")


if __name__ == "__main__":
    main()
