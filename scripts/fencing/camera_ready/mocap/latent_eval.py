"""Compare methods with PULSE-tracked human fencing in PULSE latent space (the 32-d latent the shared decoder receives:
tracker = encoder mean; policies = prior mean + action). Windows of W control steps (30 Hz). Reference = tracked mocap
fencer clips up to 1 s before the tracker lost them. Reports, over R resamples where the reference is a random half of
the human sessions: Frechet distance (FID-style), k-NN precision/recall, and a classifier AUC.
  python scripts/fencing/camera_ready/mocap/latent_eval.py output/camera_ready/mocap/dumps/*.pt
"""
import os, sys, joblib, numpy as np, torch, torch.nn as nn, scipy.linalg
from sklearn.metrics import roc_auc_score
W = int(os.environ.get('LAT_W', 10)); STRIDE = 3; R = 10
T = torch.load('output/camera_ready/mocap/tracked/tracked_fencing.pt')
d = joblib.load('sample_data/fencing_all.pkl')
sys.path.insert(0, 'poselib')
from poselib.skeleton.skeleton3d import SkeletonTree, SkeletonState
tree = SkeletonTree.from_mjcf('phc/data/assets/mjcf/smpl_humanoid.xml'); J = {n: i for i, n in enumerate(tree.node_names)}
def stance(v):
    st = SkeletonState.from_rotation_and_root_translation(tree, torch.as_tensor(np.asarray(v['pose_quat_global']), dtype=torch.float32),
                                                          torch.as_tensor(np.asarray(v['root_trans_offset']), dtype=torch.float32), is_local=False)
    p = st.global_translation.numpy(); return np.median(np.linalg.norm(p[:, J['L_Ankle'], :2] - p[:, J['R_Ankle'], :2], axis=1))
fen = {k for k, v in d.items() if stance(v) > 0.45}

def win(z):
    return np.stack([z[i:i + W].reshape(-1) for i in range(0, len(z) - W + 1, STRIDE)]) if len(z) >= W else None
hum, hum_g, bys = [], [], []
for i, k in enumerate(T['keys']):
    t = np.flatnonzero(T['term'][i].numpy()); n = int(T['num_steps'][i]); end = (int(t[0]) - 30) if len(t) else n
    if end < W + 30: continue
    w = win(T['z'][i, :end].numpy())
    if k in fen: hum.append(w); hum_g.append(np.full(len(w), int(k.split('fencing-')[1][:3])))
    else: bys.append(w)
hum, hum_g, bys = np.concatenate(hum), np.concatenate(hum_g), np.concatenate(bys)
meth = {}
for f in sys.argv[1:]:
    D = torch.load(f); s = f.split('/')[-1]
    for a in (0, 1):
        who = 'strategy' if a == D['side'] else 'flat'
        z, done = D[f'z{a}'].numpy(), D['done'].numpy(); ws = []
        for e in range(z.shape[0]):
            for seg in np.split(np.arange(z.shape[1]), np.flatnonzero(done[e]) + 1):
                seg = seg[seg >= 2]
                if len(seg) >= W: ws.append(win(z[e, seg]))
        meth[f'{who}_s{s[1]}'] = np.concatenate(ws)
for fam in ('strategy', 'flat'):
    meth[fam + ' (pooled)'] = np.concatenate([v for k, v in meth.items() if k.startswith(fam + '_')])
print(f'W={W}: human windows {len(hum)} ({len(np.unique(hum_g))} sessions), bystander {len(bys)}; ' +
      ', '.join(f'{k} {len(v)}' for k, v in meth.items()))

def frechet(a, b):
    m1, m2 = a.mean(0), b.mean(0); c1, c2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cs = scipy.linalg.sqrtm(c1 @ c2).real
    return float(((m1 - m2) ** 2).sum() + np.trace(c1 + c2 - 2 * cs))
def pr(real, fake, k=5):
    r = torch.tensor(real).cuda(); f = torch.tensor(fake).cuda()
    rad_r = torch.cdist(r, r).kthvalue(k + 1, 1).values; rad_f = torch.cdist(f, f).kthvalue(k + 1, 1).values
    fr = torch.cdist(f, r)
    return (fr <= rad_r[None]).any(1).float().mean().item(), (fr.T <= rad_f[None]).any(1).float().mean().item()
def auc(pos, neg):
    n = min(len(pos), len(neg)); idx_p = np.random.permutation(len(pos))[:n]; idx_n = np.random.permutation(len(neg))[:n]
    P, N_ = pos[idx_p], neg[idx_n]; h = n // 2
    X = torch.tensor(np.r_[P[:h], N_[:h]]).float().cuda(); Y = torch.tensor(np.r_[np.ones(h), np.zeros(h)]).float().cuda()
    net = nn.Sequential(nn.Linear(X.shape[1], 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1)).cuda()
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    for _ in range(30):
        for b in torch.randperm(len(X)).cuda().split(256):
            l = nn.functional.binary_cross_entropy_with_logits(net(X[b]).squeeze(-1), Y[b]); opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad():
        s = torch.sigmoid(net(torch.tensor(np.r_[P[h:], N_[h:]]).float().cuda())).squeeze(-1).cpu().numpy()
    return roc_auc_score(np.r_[np.ones(n - h), np.zeros(n - h)], s)

res = {k: [] for k in ['human (other half)', 'bystander'] + list(meth)}
g = np.unique(hum_g)
for rep in range(R):
    rng = np.random.RandomState(rep); rng.shuffle(g); A = np.isin(hum_g, g[:len(g) // 2])
    ref = hum[A]; n = len(ref); rs = np.random.RandomState(1000 + rep)
    sub = lambda x: x[rs.choice(len(x), min(n, len(x)), False)]
    sets = {'human (other half)': hum[~A], 'bystander': bys, **meth}
    for k, x in sets.items():
        x = sub(x); res[k].append((frechet(ref, x),) + pr(ref, x) + (auc(ref, x) if rep < 3 else np.nan,))
print(f"\n{'':20s} {'Frechet':>14s} {'precision':>14s} {'recall':>14s} {'AUC':>14s}   (mean+-sd over {R} resamples; AUC over 3)")
for k, v in res.items():
    v = np.array(v); print(f"{k:20s} " + " ".join(f"{np.nanmean(v[:, j]):7.3f}+-{np.nanstd(v[:, j]):.3f}" for j in range(4)))
sv, fv = np.array(res['strategy (pooled)']), np.array(res['flat (pooled)'])
print('strategy closer (Frechet) in', int((sv[:, 0] < fv[:, 0]).sum()), f'/{R}; higher recall in', int((sv[:, 2] > fv[:, 2]).sum()), f'/{R}')
