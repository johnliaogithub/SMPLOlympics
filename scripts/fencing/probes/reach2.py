import os, sys, collections
sys.path.insert(0, os.path.join(os.getcwd(), 'phc/paper'))
from common import make_task
import torch, numpy as np, hydra
import torch.nn.functional as F
from phc.train_fencing_strategy import FrozenLowLevelPolicy
from phc.env.tasks.humanoid_fencing_drills import NUM_DRILLS, D_STAND
# Is the 2.3 m reach a real lunge or a fall forward? Lunger = agent 0 (v33), target = agent 1 fed STAND.
# Per lunge: gap at start, hit, and for the lunger: head height at start / at hit / min over the lunge + 30 steps after,
# fell (head < 0.5 m, the env's fall rule), root travel toward the target at the hit, front foot landed before the hit.
WIN = 30
@hydra.main(version_base=None, config_path="/pub0/johnliao/SMPLOlympics/phc/data/cfg", config_name="config")
def main(c):
    cfg, task = make_task(c, test=False, seed=0)
    N = task.num_envs; dev = task.device; H = task._head_id[0]
    low = FrozenLowLevelPolicy(cfg.env.low_level_checkpoint, NUM_DRILLS, device=dev)
    task.step_counter = task.warmup_time + 10; task.reset()
    z = lambda: torch.zeros(N, device=dev)
    on = torch.zeros(N, dtype=torch.bool, device=dev)   # tracking a lunge (started, < WIN steps after it ends)
    hit = torch.zeros(N, dtype=torch.bool, device=dev); ended = torch.zeros(N, dtype=torch.bool, device=dev)
    gap0, h0, hmin, hhit, trav, landed_at_hit, post = z(), z(), z(), z(), z(), torch.zeros(N, dtype=torch.bool, device=dev), torch.zeros(N, dtype=torch.long, device=dev)
    p0 = torch.zeros(N, 2, device=dev); u = torch.zeros(N, 2, device=dev)
    rows = []
    with torch.no_grad():
        for t in range(1500):
            obs = task.obs_buf
            task.step(torch.cat([low(obs[:N], task.drill_ids), low(obs[N:2*N], torch.full_like(task.opp_drill_ids, D_STAND))], 0))
            rs = task.reset_buf.bool(); fell = task._terminate_buf.bool() & rs
            r0 = task._humanoid_root_states_list[0][:, :2]; r1 = task._humanoid_root_states_list[1][:, :2]
            head = task._rigid_body_pos_list[0][:, H, 2]
            new = task._exch_active & ~on & ~rs
            gap0[new] = (r1 - r0)[new].norm(dim=-1); p0[new] = r0[new]; u[new] = F.normalize(r1 - r0, dim=-1)[new]
            h0[new] = head[new]; hmin[new] = head[new]; hit[new] = False; ended[new] = False; post[new] = 0; on |= new
            hmin = torch.where(on, torch.minimum(hmin, head), hmin)
            nh = on & ~hit & task.sword_hit_list[0].squeeze(-1).bool()
            hhit[nh] = head[nh]; trav[nh] = ((r0 - p0) * u).sum(-1)[nh]; landed_at_hit[nh] = (task._lunge_land_t[:, 0] >= 0)[nh]
            hit |= nh
            ended |= on & ~task._exch_active; post += (on & ended).long()
            fin = on & (rs | (post >= WIN))
            for j in fin.nonzero().flatten().tolist():
                f = bool(rs[j]) and float(hmin[j]) < 0.5
                rows.append((float(gap0[j]), float(hit[j]), float(h0[j]), float(hhit[j]) if hit[j] else np.nan, float(hmin[j]), float(f),
                             float(trav[j]) if hit[j] else np.nan, float(landed_at_hit[j]) if hit[j] else np.nan))
            on &= ~fin
            ids = rs.nonzero().flatten()
            if len(ids): task.reset(ids); on[ids] = False
    a = np.array(rows)
    print("RESULT n=%d lunges. Per gap bucket: hit%% | lunger head height start / at hit / min (lunge+%d steps) | fell%% | root travel at hit | foot landed before hit%%" % (len(a), WIN))
    for lo in np.arange(1.5, 2.6, 0.1):
        m = (a[:, 0] >= lo) & (a[:, 0] < lo + 0.1); hm = m & (a[:, 1] > 0)
        if m.sum() < 10: continue
        print("RESULT   %.1f-%.1f n=%4d hit %5.1f%% | head %.2f / %s / %.2f (p10 %.2f) | fell %4.1f%% | travel %s | landed %s" % (lo, lo + .1, m.sum(), 100 * a[m, 1].mean(),
              np.median(a[m, 2]), "%.2f" % np.median(a[hm, 3]) if hm.sum() else " -- ", np.median(a[m, 4]), np.percentile(a[m, 4], 10), 100 * a[m, 5].mean(),
              "%.2f" % np.median(a[hm, 6]) if hm.sum() else " -- ", "%3.0f%%" % (100 * a[hm, 7].mean()) if hm.sum() else " -- "))
main()
