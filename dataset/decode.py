"""Parallel, exact frame decoding for feature extraction.

    for idx, out in decode_frames(video, wanted, transform, workers=8): ...

The old extraction loops decoded the whole video in one thread (PyAV, 1920x1200 H.264) and the
GPU sat ~70% idle. Here the video is split at keyframes (NVENC: one every 250 frames) and each
GOP chunk is decoded in its own process with the same software decoder, the same rgb24
conversion and the same `transform` (e.g. cv2.resize INTER_AREA) as before, so the outputs are
bit-identical to the sequential loop; only the work is spread over CPU cores. Results come back
in frame order through a bounded prefetch window so the GPU stays fed and RAM stays bounded.

Frame index = presentation-order rank of the frame's pts (what `enumerate(c.decode(video=0))`
counted), computed once from a cheap demux pass (no decoding).
"""
import os
from concurrent.futures import ProcessPoolExecutor

import av
import cv2
import numpy as np

_POOL = None   # one worker pool per process, reused across videos (Windows spawn start-up is slow)


def roi_resize(rgb, roi, size):
    """same crop + cv2.INTER_AREA resize as agent.fish_hr.hr_roi / agent.train_line.line_roi (torch-free,
    so worker processes start fast)"""
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = roi
    return cv2.resize(rgb[int(h * y1):int(h * y2), int(w * x1):int(w * x2)], tuple(size), interpolation=cv2.INTER_AREA)


def roi_resize_pair(rgb, roi, size):
    """(ROI of the frame, ROI of the horizontally mirrored frame) -- agent.extract_fish's normal + flip inputs"""
    return roi_resize(rgb, roi, size), roi_resize(np.ascontiguousarray(rgb[:, ::-1]), roi, size)


def frame_layout(video):
    """-> (sorted pts of every frame, keyframe frame indices)"""
    with av.open(video) as c:
        s = c.streams.video[0]
        pk = [(p.pts, p.is_keyframe) for p in c.demux(s) if p.pts is not None]
    pts = sorted(p for p, _ in pk)
    rank = {p: i for i, p in enumerate(pts)}
    keys = sorted(rank[p] for p, k in pk if k)
    return pts, keys


def _decode_chunk(args):
    video, key_pts, want, pts_list, transform = args
    rank = {p: i for i, p in enumerate(pts_list)}
    want_set = set(want); last = want[-1]; out = {}
    with av.open(video) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        c.seek(key_pts, stream=s, backward=True, any_frame=False)
        for fr in c.decode(s):
            i = rank.get(fr.pts)
            if i is None:
                continue
            if i in want_set:
                rgb = fr.to_ndarray(format="rgb24")
                out[i] = transform(rgb) if transform is not None else rgb
            if i >= last:
                break
    return [(i, out[i]) for i in want if i in out]


def decode_frames(video, wanted, transform=None, workers=None, prefetch=None):
    """Yield (frame_index, transform(rgb24)) for the sorted unique `wanted` indices, in order.

    `transform` must be a picklable top-level function (or functools.partial of one)."""
    wanted = sorted({int(w) for w in wanted})
    if not wanted:
        return
    workers = workers or max(1, min(8, (os.cpu_count() or 4) - 2))
    pts, keys = frame_layout(video)
    chunks, k = [], 0
    for ki, kf in enumerate(keys):
        end = keys[ki + 1] if ki + 1 < len(keys) else len(pts)
        w = [i for i in wanted[k:] if i < end]
        if not w:
            continue
        k += len(w)
        chunks.append((video, pts[kf], w, pts, transform))
    prefetch = prefetch or workers * 2
    global _POOL
    if _POOL is None or _POOL._max_workers != workers:
        _POOL = ProcessPoolExecutor(workers)
    ex = _POOL
    if True:
        futs = [ex.submit(_decode_chunk, ch) for ch in chunks[:prefetch]]
        nxt = len(futs)
        for j in range(len(chunks)):
            res = futs[j].result(); futs[j] = None
            if nxt < len(chunks):
                futs.append(ex.submit(_decode_chunk, chunks[nxt])); nxt += 1
            got = {i for i, _ in res}
            missing = [i for i in chunks[j][2] if i not in got]
            if missing:
                raise RuntimeError(f"{video}: 第 {missing[:5]} 帧没解出来（关键帧切分失败）")
            yield from res
