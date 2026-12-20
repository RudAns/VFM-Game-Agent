import sys, glob, numpy as np, cv2, torch, torch.nn.functional as F
sys.path.insert(0, '.')
from agent.vision_nav import DinoBackbone
from agent.dialog_head import DialogHead, box_sprite, composite, to_patrol
rng = np.random.default_rng(0)
dino = DinoBackbone(cache_dir='models')
crop, mask, geo = box_sprite()
TR = ['autobase/20261217_222505', 'autobase/20261217_182218', 'autobase/20261217_174529', 'autobase/20261217_173012',
      'coast/20261217_175820', 'fishing/20261216_234401'] + [p.replace('\\', '/').split('recordings/')[1].split('/processed')[0]
      for p in glob.glob('data/recordings/autobase/20261218_*/processed_5hz_256/frames.npy')]
bgs = []
for d in TR:
    fr = np.load(f'data/recordings/{d}/processed_5hz_256/frames.npy', mmap_mode='r')
    for i in rng.choice(len(fr), min(len(fr), 300), replace=False):
        bgs.append(cv2.resize(np.ascontiguousarray(fr[i]), (448, 280), interpolation=cv2.INTER_AREA))
print('backgrounds', len(bgs))
def enc(ims):
    out = []
    for s in range(0, len(ims), 64):
        out.append(dino.patch_grid(np.stack(ims[s:s + 64])).float().cpu())
    return torch.cat(out)
neg = [to_patrol(b) for b in bgs]
pos = [to_patrol(composite(bgs[j], crop, mask, geo, rng)) for j in rng.integers(0, len(bgs), len(bgs))]
X = torch.cat([enc(neg), enc(pos)]); Y = torch.cat([torch.zeros(len(neg)), torch.ones(len(pos))])
X, Y = X.cuda(), Y.cuda()
m = DialogHead(dim=X.shape[1]).cuda(); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2)
for ep in range(15):
    perm = torch.randperm(len(X), device='cuda')
    for s in range(0, len(X), 128):
        i = perm[s:s + 128]; loss = F.binary_cross_entropy_with_logits(m(X[i]), Y[i])
        opt.zero_grad(); loss.backward(); opt.step()
    print(ep, round(loss.item(), 4))
torch.save({'arch': dict(dim=X.shape[1]), 'state': {k: v.cpu() for k, v in m.state_dict().items()}}, sys.argv[1])
# ---- exam ----
m.eval()
def score(ims):
    with torch.no_grad(): return torch.sigmoid(m(enc(ims).cuda())).cpu().numpy()
fr = np.load('data/recordings/fishing/20261216_225724/processed_5hz_256/frames.npy', mmap_mode='r')
real = [to_patrol(cv2.resize(np.ascontiguousarray(fr[i]), (448, 280), interpolation=cv2.INTER_AREA)) for i in range(148, 166)]
print('real dialog frames 148..165:', ' '.join(f'{p:.2f}' for p in score(real)))
ss = cv2.imread('data/dialog/newfish_screenshot.png')[:, :, ::-1]
print('owner screenshot (box source):', score([to_patrol(ss)]))
for d, skip in [('autobase/20261219_002545', ()), ('fishing/20261216_225724', range(140, 175))]:
    fr = np.load(f'data/recordings/{d}/processed_5hz_256/frames.npy', mmap_mode='r')
    idx = [i for i in range(len(fr)) if i not in skip]
    p = np.concatenate([score([to_patrol(cv2.resize(np.ascontiguousarray(fr[i]), (448, 280), interpolation=cv2.INTER_AREA)) for i in idx[s:s + 256]]) for s in range(0, len(idx), 256)])
    print(f'FP exam {d}: {len(idx)} frames, p>=0.5: {(p >= 0.5).sum()}, max {p.max():.2f} at {idx[int(p.argmax())]}')
