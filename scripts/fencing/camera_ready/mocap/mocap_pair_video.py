"""Stick-figure video of one mocap session: fencer aria01 (orange), aria02 (green), bystander aria03 (grey).
  python scripts/fencing/camera_ready/mocap/mocap_pair_video.py 03_fencing-006 [seconds]"""
import sys, os, joblib, numpy as np, torch
sys.path.insert(0, 'poselib')
from poselib.skeleton.skeleton3d import SkeletonTree, SkeletonState
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, imageio
s = sys.argv[1]; secs = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9
tree = SkeletonTree.from_mjcf('phc/data/assets/mjcf/smpl_humanoid.xml'); par = tree.parent_indices.numpy()
d = joblib.load('sample_data/fencing_all.pkl')
def fk(v):
    q = torch.as_tensor(np.asarray(v['pose_quat_global']), dtype=torch.float32)
    t = torch.as_tensor(np.asarray(v['root_trans_offset']), dtype=torch.float32)
    return SkeletonState.from_rotation_and_root_translation(tree, q, t, is_local=False).global_translation.numpy()
P = {i: fk(d[f'{s}_fencing-aria0{i}']) for i in (1, 2, 3) if f'{s}_fencing-aria0{i}' in d}
fps = d[f'{s}_fencing-aria01']['fps']; T = min(min(len(p) for p in P.values()), int(secs * fps))
zmin = min(p[:T, :, 2].min() for p in P.values())
for i in P: P[i] = P[i] - np.array([0, 0, zmin])
ctr = (P[1][:T, 0, :2].mean(0) + P[2][:T, 0, :2].mean(0)) / 2
pts = np.concatenate([P[1][:T, 0, :2], P[2][:T, 0, :2]]); R = np.abs(pts - ctr).max() + 0.8
col = {1: 'tab:orange', 2: 'tab:green', 3: '0.6'}
os.makedirs('output/camera_ready/mocap', exist_ok=True); out = f'output/camera_ready/mocap/{s}_pair.mp4'
w = imageio.get_writer(out, fps=fps, macro_block_size=None)
fig = plt.figure(figsize=(8, 7), dpi=100); fig.subplots_adjust(0, 0, 1, 0.95); ax = fig.add_subplot(projection='3d')
for t in range(T):
    m = (P[1][t, 0, :2] + P[2][t, 0, :2]) / 2; R = 1.6    # camera follows the two fencers
    ax.cla(); ax.set_xlim(m[0] - R, m[0] + R); ax.set_ylim(m[1] - R, m[1] + R); ax.set_zlim(0, 2.0)
    ax.set_box_aspect((2 * R, 2 * R, 2.0)); ax.view_init(elev=12, azim=-60); ax.set_axis_off()
    gap = np.linalg.norm(P[1][t, 0, :2] - P[2][t, 0, :2])
    ax.set_title(f'{s} mocap  t = {t / fps:4.1f} s   fencer gap {gap:.2f} m  (orange aria01, green aria02, grey aria03)', fontsize=8)
    for i, p in P.items():
        if i == 3 and np.abs(p[t, 0, :2] - m).max() > R: continue
        for j in range(1, len(par)):
            ax.plot(*zip(p[t, j], p[t, par[j]]), color=col[i], lw=2.5 if i < 3 else 1)
    fig.canvas.draw(); w.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
w.close(); print(out, T / fps, 's')
