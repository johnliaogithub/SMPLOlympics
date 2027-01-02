"""Mocap-discriminator evaluation ("AMP score"): can a classifier tell a method's motion from human fencing mocap?
Per method: train a fresh MLP on mocap windows (label 1) vs the method's windows (label 0), test on held-out
sessions/bouts, report ROC AUC (0.5 = indistinguishable from mocap, 1.0 = trivially separable).
Also k-NN precision/recall (Kynkaanniemi et al. 2019): precision = share of the method's windows that fall inside
the mocap distribution (realism), recall = share of mocap windows the method covers (diversity).
Features (identical pipeline for mocap and sim: global body rotations -> FK on the same SMPL skeleton -> 20 fps):
per frame, joint positions relative to the pelvis in the heading frame, pelvis height above the lowest foot joint,
their frame-to-frame velocities, pelvis planar velocity and turn rate; windows of W frames. Every window is also
added mirrored (left/right), in both datasets, so handedness is not a cue.
  python scripts/fencing/camera_ready/mocap/amp_eval.py output/camera_ready/mocap/dumps/*.pt
"""
import sys, glob, json, joblib, numpy as np, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
sys.path.insert(0, 'poselib')
from poselib.skeleton.skeleton3d import SkeletonTree, SkeletonState
torch.manual_seed(0); np.random.seed(0)
import os
W, STRIDE, FPS = int(os.environ.get('AMP_W', 10)), 2, 20
FEAT = os.environ.get('AMP_FEAT', 'all')   # all | pose (joint positions + pelvis height) | vel (velocities only)
tree = SkeletonTree.from_mjcf('phc/data/assets/mjcf/smpl_humanoid.xml')
NAMES = tree.node_names; J = {n: i for i, n in enumerate(NAMES)}
MIRROR = [J[n.replace('L_', 'X_').replace('R_', 'L_').replace('X_', 'R_')] for n in NAMES]
FEET = [J[n] for n in ('L_Ankle', 'R_Ankle', 'L_Toe', 'R_Toe')]

def fk(rot, root):
    st = SkeletonState.from_rotation_and_root_translation(tree, torch.as_tensor(rot, dtype=torch.float32),
                                                          torch.as_tensor(root, dtype=torch.float32), is_local=False)
    return st.global_translation.numpy()                         # (T,24,3)

def resample(p, fps_in):
    if fps_in == FPS: return p
    t_out = np.arange(0, (len(p) - 1) / fps_in, 1 / FPS)
    x = t_out * fps_in; i = np.floor(x).astype(int); f = (x - i)[:, None, None]
    return p[i] * (1 - f) + p[np.minimum(i + 1, len(p) - 1)] * f

def frame_feats(p, mirror=False):
    """p (T,24,3) at 20 fps -> (T-1, F)"""
    hip = p[:, J['L_Hip'], :2] - p[:, J['R_Hip'], :2]
    fwd = np.stack([-hip[:, 1], hip[:, 0]], 1); fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
    yaw = np.arctan2(fwd[:, 1], fwd[:, 0]); c, s = np.cos(-yaw), np.sin(-yaw)
    rel = p - p[:, :1]
    x = rel[..., 0] * c[:, None] - rel[..., 1] * s[:, None]; y = rel[..., 0] * s[:, None] + rel[..., 1] * c[:, None]
    loc = np.stack([x, y, rel[..., 2]], -1)                      # heading frame, pelvis origin
    h = p[:, 0, 2] - p[:, FEET, 2].min(1)                        # pelvis height above lowest foot joint
    v = np.diff(p[:, 0, :2], axis=0) * FPS
    vloc = np.stack([v[:, 0] * c[:-1] - v[:, 1] * s[:-1], v[:, 0] * s[:-1] + v[:, 1] * c[:-1]], 1)
    turn = np.angle(np.exp(1j * np.diff(yaw))) * FPS
    if mirror:
        loc = loc[:, MIRROR] * np.array([1, -1, 1]); vloc = vloc * np.array([1, -1]); turn = -turn
    dloc = np.diff(loc, axis=0) * FPS
    pose = [loc[1:, 1:].reshape(len(dloc), -1), h[1:, None]]
    vel = [dloc[:, 1:].reshape(len(dloc), -1), vloc, turn[:, None]]
    parts = pose + vel if FEAT == 'all' else (pose if FEAT == 'pose' else vel)
    return np.concatenate(parts, 1).astype(np.float32)

def windows(p):
    out = []
    for m in (False, True):
        f = frame_feats(p, m)
        idx = range(0, len(f) - W + 1, STRIDE)
        if len(f) >= W: out.append(np.stack([f[i:i + W].reshape(-1) for i in idx]))
    return np.concatenate(out) if out else np.zeros((0, W * frame_feats(p[:3]).shape[1]), np.float32)

# ---------- mocap ----------
d = joblib.load('sample_data/fencing_all.pkl')
def is_fencer(v):
    p = fk(np.asarray(v['pose_quat_global']), np.asarray(v['root_trans_offset']))
    st = np.median(np.linalg.norm(p[:, J['L_Ankle'], :2] - p[:, J['R_Ankle'], :2], axis=1))
    return st > 0.45, p
moc, moc_grp, bys, bys_grp = [], [], [], []
for k, v in d.items():
    fen, p = is_fencer(v)
    wnd = windows(resample(p, v['fps']))
    sess = int(k.split('fencing-')[1][:3])
    (moc if fen else bys).append(wnd); (moc_grp if fen else bys_grp).append(np.full(len(wnd), sess))
moc, moc_grp = np.concatenate(moc), np.concatenate(moc_grp)
bys, bys_grp = np.concatenate(bys), np.concatenate(bys_grp)
raw_moc, raw_moc_grp = moc, moc_grp
# AMP_REF=tracked: the human reference is the mocap as reproduced in our simulator by PULSE (same body, sword, physics),
# using each clip up to 1 s before the tracker lost it (PHC criterion: mean joint error > 0.5 m).
REF = os.environ.get('AMP_REF', 'raw')
if REF == 'tracked':
    T = torch.load(os.environ.get('AMP_TRACKED', 'output/camera_ready/mocap/tracked/tracked_fencing.pt'))
    fen_keys = {k for k, v in d.items() if is_fencer(v)[0]}
    moc, moc_grp, bys, bys_grp = [], [], [], []
    rot_t, root_t, term_t = T['rot'].float().numpy(), T['root'].numpy(), T['term'].numpy()
    for i, k in enumerate(T['keys']):
        n = int(T['num_steps'][i]); t = np.flatnonzero(term_t[i]); end = (int(t[0]) - 30) if len(t) else n
        if end < 60: continue
        p = resample(fk(rot_t[i, :end], root_t[i, :end]), round(1 / float(T['dt'])))
        w = windows(p); sess = int(k.split('fencing-')[1][:3])
        (moc if k in fen_keys else bys).append(w); (moc_grp if k in fen_keys else bys_grp).append(np.full(len(w), sess))
    moc, moc_grp = np.concatenate(moc), np.concatenate(moc_grp)
    bys, bys_grp = np.concatenate(bys), np.concatenate(bys_grp)
    print(f'TRACKED reference: fencer windows {len(moc)} ({len(np.unique(moc_grp))} sessions), bystander windows {len(bys)}')
print(f'mocap fencer windows {len(moc)} ({len(np.unique(moc_grp))} sessions), bystander windows {len(bys)}')

# ---------- sim dumps ----------
def sim_windows(path):
    D = torch.load(path); dt = float(D['dt']); side = D['side']
    res = {}
    for a in (0, 1):
        who = 'strategy' if (a == side or side == 2) else 'flat'
        rot = D[f'rot{a}'].float().numpy(); root = D[f'root{a}'].numpy(); done = D['done'].numpy()   # (N,T,..)
        ws, gs = [], []
        for e in range(rot.shape[0]):
            cuts = np.flatnonzero(done[e]) + 1
            for seg in np.split(np.arange(rot.shape[1]), cuts):
                seg = seg[seg >= 2]
                if len(seg) < 30: continue                      # < 1 s of bout
                p = resample(fk(rot[e, seg], root[e, seg]), round(1 / dt))
                w = windows(p)
                if len(w): ws.append(w); gs.append(np.full(len(w), e))
        res[who] = (np.concatenate(ws), np.concatenate(gs))
    return res

methods = {}
for f in sys.argv[1:]:
    tag = f.split('/')[-1].replace('.pt', '')
    for who, (w, g) in sim_windows(f).items():
        name = f'{who}_s{tag[1]}' if who == 'strategy' else f'flat_s{tag.split("flatoc")[1]}'
        methods[name] = (w, g)
        print(f'{name}: {len(w)} windows from {f}')

# ---------- classifier ----------
mu, sd = moc.mean(0), moc.std(0) + 1e-3
def z(x): return (x - mu) / sd
def auc_split(pos, pos_g, neg, neg_g, folds=5, epochs=15):
    """Group k-fold: mocap grouped by session, the other set by bout env / session."""
    ug_p, ug_n = np.unique(pos_g), np.unique(neg_g)
    np.random.shuffle(ug_p); np.random.shuffle(ug_n)
    aucs = []
    for k in range(folds):
        tp = np.isin(pos_g, ug_p[k::folds]); tn = np.isin(neg_g, ug_n[k::folds])
        Xp, Xn = z(pos[~tp]), z(neg[~tn])
        m = min(len(Xp), len(Xn)); Xp = Xp[np.random.choice(len(Xp), m, False)]; Xn = Xn[np.random.choice(len(Xn), m, False)]
        X = torch.tensor(np.concatenate([Xp, Xn])); Y = torch.tensor(np.r_[np.ones(m), np.zeros(m)], dtype=torch.float32)
        net = nn.Sequential(nn.Linear(X.shape[1], 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 256), nn.ReLU(),
                            nn.Dropout(0.2), nn.Linear(256, 1)).cuda()
        opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2); X, Y = X.cuda(), Y.cuda()
        for _ in range(epochs):
            net.train()
            for b in torch.randperm(len(X)).cuda().split(512):
                loss = nn.functional.binary_cross_entropy_with_logits(net(X[b]).squeeze(-1), Y[b])
                opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            Xt = torch.tensor(np.concatenate([z(pos[tp]), z(neg[tn])])).cuda()
            s = torch.sigmoid(net(Xt)).squeeze(-1).cpu().numpy()
        aucs.append(roc_auc_score(np.r_[np.ones(tp.sum()), np.zeros(tn.sum())], s))
    return float(np.mean(aucs)), float(np.std(aucs))

def prec_recall(real, fake, k=5, n=4000, dims=50):
    r = z(real[np.random.choice(len(real), min(n, len(real)), False)]); f = z(fake[np.random.choice(len(fake), min(n, len(fake)), False)])
    U = np.linalg.svd(r - r.mean(0), full_matrices=False)[2][:dims].T
    c0 = r.mean(0)
    r, f = torch.tensor((r - c0) @ U).cuda(), torch.tensor((f - c0) @ U).cuda()
    rr = torch.cdist(r, r); rad_r = rr.kthvalue(k + 1, dim=1).values
    ff = torch.cdist(f, f); rad_f = ff.kthvalue(k + 1, dim=1).values
    fr = torch.cdist(f, r)
    prec = (fr <= rad_r[None]).any(1).float().mean().item()
    rec = (fr.T <= rad_f[None]).any(1).float().mean().item()
    return prec, rec

results = {}
# controls
half = np.isin(moc_grp, np.unique(moc_grp)[::2])
results['control: mocap vs mocap (other sessions)'] = auc_split(moc[half], moc_grp[half], moc[~half], moc_grp[~half]) + (None, None)
results['control: mocap fencers vs mocap bystanders'] = auc_split(moc, moc_grp, bys, bys_grp) + prec_recall(moc, bys)
if REF == 'tracked':
    results['control: tracked fencers vs RAW mocap fencers'] = auc_split(moc, moc_grp, raw_moc, raw_moc_grp + 100) + prec_recall(moc, raw_moc)
for name in sorted(methods):
    w, g = methods[name]
    results[name] = auc_split(moc, moc_grp, w, g) + prec_recall(moc, w)
for fam in ('strategy', 'flat'):
    ks = [n for n in methods if n.startswith(fam)]
    if ks:
        w = np.concatenate([methods[n][0] for n in ks]); g = np.concatenate([methods[n][1] + 1000 * i for i, n in enumerate(ks)])
        results[f'{fam} (3 seeds pooled)'] = auc_split(moc, moc_grp, w, g) + prec_recall(moc, w)
print(f"\n{'':45s} {'AUC':>12s} {'precision':>10s} {'recall':>8s}")
for k, (a, s, p, r) in results.items():
    print(f"{k:45s} {a:6.3f}+-{s:.3f} {p if p is not None else float('nan'):10.3f} {r if r is not None else float('nan'):8.3f}")
json.dump(results, open(f'output/camera_ready/mocap/amp_eval_{REF}_{FEAT}_W{W}.json', 'w'), indent=1)
