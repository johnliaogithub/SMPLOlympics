"""Look at sample_data/fencing_all.pkl: per-clip motion stats + stick-figure videos.
  python scripts/fencing/camera_ready/mocap/mocap_check.py [--video clip1,clip2] """
import sys, os, argparse, joblib, numpy as np, torch
sys.path.insert(0, 'poselib')
from poselib.skeleton.skeleton3d import SkeletonTree, SkeletonState

ap = argparse.ArgumentParser()
ap.add_argument('--video', default='')
ap.add_argument('--out', default='output/camera_ready/mocap')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
tree = SkeletonTree.from_mjcf('phc/data/assets/mjcf/smpl_humanoid.xml')
names = tree.node_names
J = {n: i for i, n in enumerate(names)}
d = joblib.load('sample_data/fencing_all.pkl')

def fk(v):
    q = torch.as_tensor(np.asarray(v['pose_quat_global']), dtype=torch.float32)
    t = torch.as_tensor(np.asarray(v['root_trans_offset']), dtype=torch.float32)
    st = SkeletonState.from_rotation_and_root_translation(tree, q, t, is_local=False)
    return st.global_translation.numpy()          # (T,24,3)

rows = []
for k, v in d.items():
    p = fk(v); fps = v['fps']; T = len(p)
    root = p[:, J['Pelvis'], :2]
    # main axis of the root path (PCA) and extent along it
    c = root - root.mean(0); u = np.linalg.svd(c, full_matrices=False)[2][0]
    along = c @ u; across = c @ np.array([-u[1], u[0]])
    vel = np.gradient(along) * fps
    stance = np.linalg.norm(p[:, J['L_Ankle'], :2] - p[:, J['R_Ankle'], :2], axis=1)
    def ext(side):
        sh, hd = p[:, J[f'{side}_Shoulder']], p[:, J[f'{side}_Hand']]
        return np.linalg.norm(hd - sh, axis=1)
    er, el = ext('R'), ext('L')
    lunges = int(np.sum((np.abs(vel[1:]) > 1.0) & (np.abs(vel[:-1]) <= 1.0)))
    rows.append(dict(clip=k, sec=T / fps, path_m=float(np.abs(np.diff(along)).sum()),
                     extent_along=float(np.ptp(along)), extent_across=float(np.ptp(across)),
                     speed_p95=float(np.percentile(np.abs(vel), 95)), bursts_gt1ms=lunges,
                     stance_med=float(np.median(stance)), r_arm_ext_p95=float(np.percentile(er, 95)),
                     l_arm_ext_p95=float(np.percentile(el, 95)), head_h=float(np.median(p[:, J['Head'], 2]))))
import pandas as pd
df = pd.DataFrame(rows); pd.set_option('display.width', 250)
print(df.round(2).to_string(index=False)); df.to_csv(f'{a.out}/mocap_clip_stats.csv', index=False)

if a.video:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, imageio
    par = tree.parent_indices.numpy()
    for k in a.video.split(','):
        p = fk(d[k]); fps = d[k]['fps']
        lo, hi = p.reshape(-1, 3).min(0), p.reshape(-1, 3).max(0); mid = (lo + hi) / 2; R = (hi - lo)[:2].max() / 2 + 0.3
        w = imageio.get_writer(f'{a.out}/{k}.mp4', fps=fps, macro_block_size=None)
        fig = plt.figure(figsize=(6, 6), dpi=80); ax = fig.add_subplot(projection='3d')
        for t in range(len(p)):
            ax.cla(); ax.set_xlim(mid[0] - R, mid[0] + R); ax.set_ylim(mid[1] - R, mid[1] + R); ax.set_zlim(0, 2 * R)
            ax.set_title(f'{k}  t={t / fps:.1f}s', fontsize=8)
            for j in range(1, len(par)):
                col = 'r' if names[j].startswith('R_') else ('b' if names[j].startswith('L_') else 'k')
                ax.plot(*zip(p[t, j], p[t, par[j]]), color=col, lw=2)
            tr = p[max(0, t - 60):t + 1, 0]; ax.plot(tr[:, 0], tr[:, 1], 0 * tr[:, 2], 'g-', lw=1)
            fig.canvas.draw(); w.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
        w.close(); plt.close(fig); print('video', f'{a.out}/{k}.mp4')
