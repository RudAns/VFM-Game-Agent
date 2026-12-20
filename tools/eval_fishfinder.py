"""Evaluate fish finders on the hand-labelled set data/fish_eval_set.json (per distance bin).

    python tools/eval_fishfinder.py [--new models/fish_head_hr.pt]
"""
import argparse, json, os, sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agent.vision_nav import DinoBackbone, extract_fish_roi, load_fish_head, FISH_W, FISH_H  # noqa
S = os.path.join('data', 'fish_eval_cache')   # decoded exam frames (rebuilt from the recordings if missing)
OLD_ROI = (0.04, 0.12, 0.98, 0.72)


def peaks(hm, box, th=0.1):
    """local maxima of a [H, W] heatmap -> [(conf, x, y)] in full-frame coords"""
    t = torch.as_tensor(hm)[None, None]
    m = (t == F.max_pool2d(t, 3, 1, 1)) & (t >= th)
    ys, xs = torch.nonzero(m[0, 0], as_tuple=True)
    H, W = hm.shape; x1, y1, x2, y2 = box
    return [(float(hm[y, x]), x1 + (x + 0.5) / W * (x2 - x1), y1 + (y + 0.5) / H * (y2 - y1)) for y, x in zip(ys.tolist(), xs.tolist())]


def score(ev, dets, th, r=0.06):
    bins = {'near': [0, 0], 'mid': [0, 0], 'far': [0, 0]}; fp = 0; fp_frames = 0
    for e, d in zip(ev, dets):
        d = [p for p in d if p[0] >= th]
        used = set()
        for fx, fy in e['fish']:
            b = 'near' if fy >= 0.45 else ('mid' if fy >= 0.30 else 'far')
            bins[b][1] += 1
            hit = [i for i, p in enumerate(d) if np.hypot(p[1] - fx, p[2] - fy) < r]
            if hit: bins[b][0] += 1; used.update(hit)
        extra = [p for i, p in enumerate(d) if i not in used and not any(np.hypot(p[1] - ix, p[2] - iy) < r for ix, iy in e['ignore'])
                 and not any(np.hypot(p[1] - fx, p[2] - fy) < r for fx, fy in e['fish'])]
        fp += len(extra); fp_frames += bool(extra)
    return bins, fp, fp_frames


def ensure_frames(ev):
    """decode the exam frames (recording name + video frame index) from video.mp4 into S once"""
    import av, glob
    os.makedirs(S, exist_ok=True)
    for rec in sorted(set(e['rec'] for e in ev)):
        want = sorted({e['frame'] for e in ev if e['rec'] == rec and not os.path.exists(f"{S}/{rec}_{e['frame']}.npy")})
        if not want:
            continue
        vid = glob.glob(os.path.join('data', 'recordings', '*', rec, 'video.mp4'))[0]
        with av.open(vid) as c:
            c.streams.video[0].thread_type = 'AUTO'
            for i, fr in enumerate(c.decode(video=0)):
                if i in want:
                    np.save(f"{S}/{rec}_{i}.npy", fr.to_ndarray(format='rgb24'))
                if i >= want[-1]:
                    break
        print(f"考卷图片：从 {vid} 解出 {len(want)} 帧")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--new', action='append', default=[], help='高清找鱼头权重，可多次给出（如 v1、v2、v3 一起比）')
    ap.add_argument('--th', type=float, nargs='+', default=[0.3, 0.45, 0.65])
    a = ap.parse_args()
    ev = json.load(open('data/fish_eval_set.json'))
    for e in ev:
        e.setdefault('cond', 'day' if e['rec'] == '20261217_180556' else 'dusk')
    dino = DinoBackbone(cache_dir='models')
    fh, _ = load_fish_head('models/fish_head_dino.pt', dino.device)
    ensure_frames(ev)
    imgs = [np.load(f"{S}/{e['rec']}_{e['frame']}.npy") for e in ev]
    old = []
    with torch.no_grad():
        for im in imgs:
            hm = torch.sigmoid(fh(dino.patch_grid(extract_fish_roi(im, OLD_ROI, (FISH_W, FISH_H))[None])))[0, 0]
            hm[int(hm.shape[0] * 0.78):, int(hm.shape[1] * 0.42):int(hm.shape[1] * 0.58)] = 0
            old.append(peaks(hm.cpu().numpy(), OLD_ROI))
    models = [('旧找鱼头', old)]
    if a.new:
        from agent.fish_hr import load_fish_hr, fish_hr_heat, HR_ROI
        for path in a.new:
            nh, _ = load_fish_hr(path, dino.device)
            with torch.no_grad():
                models.append((os.path.basename(path), [peaks(fish_hr_heat(nh, dino, im), HR_ROI) for im in imgs]))
    conds = [c for c in ('day', 'dusk', 'night', 'snow_night') if any(e['cond'] == c for e in ev)]
    for th in a.th:
        print(f"\n== 阈值 {th}（每格：命中/鱼数 近·中·远；误报处数）")
        print(f"{'':24s}" + ''.join(f"{c:>26s}" for c in conds + ['合计']))
        for name, dets in models:
            row = []
            for c in conds + [None]:
                idx = [i for i, e in enumerate(ev) if c is None or e['cond'] == c]
                bins, fp, _ = score([ev[i] for i in idx], [dets[i] for i in idx], th)
                h = sum(v[0] for v in bins.values()); n = sum(v[1] for v in bins.values())
                row.append(f"{h}/{n} ({bins['near'][0]}/{bins['near'][1]}·{bins['mid'][0]}/{bins['mid'][1]}·{bins['far'][0]}/{bins['far'][1]}) fp{fp}")
            print(f"{name:24s}" + ''.join(f"{r:>26s}" for r in row))


if __name__ == '__main__':
    main()
